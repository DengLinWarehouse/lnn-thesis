"""
Trainer for CIFAR-100 on Life Neural Network (LNN).

Responsibilities:
- Build dataloaders, model (backbone + LifeMLP head), optimizer, scheduler
- Training loop with online step_life and periodic surgery (compact + regrow)
- Log step time, memory, metrics
"""
from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR
import os
from pathlib import Path
import json # Import json

from common.config import get_device # Import get_device
from common.metrics import classification_topk
from common.profiler import step_timer
from life_NN.data.cifar import make_cifar100_loaders
from life_NN.models.backbones import CnnSmall
from life_NN.models.life_layers import LifeSequential, LifeLinear
from life_NN.utils.surgery_utils import surgery_step # Import surgery_step


def build_model(num_classes: int = 100) -> nn.Module:
    backbone = CnnSmall()
    # Directly build the dynamic part of the model using LifeSequential
    # The last LifeLinear maps to num_classes and has kill_fraction_max=0.0 to protect its output dimension.
    dynamic_body = LifeSequential([
        LifeLinear(512, 512),
        nn.ReLU(),
        LifeLinear(512, 256),
        nn.ReLU(),
        LifeLinear(256, 128),
        nn.ReLU(),
        LifeLinear(128, num_classes, kill_fraction_max=0.0)
    ])
    model = nn.Sequential(backbone, dynamic_body)
    return model


def train(cfg: Dict) -> None:
    device = get_device() # Use the centralized device selection
    _prev_x_shape = None # Initialize variable to store previous shape
    checkpoint_dir = Path(cfg["output_dir"]) / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_val_top1 = 0.0
    start_epoch = 0

    # For logging intermediate data
    log_dir = Path(cfg["output_dir"]) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"training_data_{cfg['seed_list'][0]}.json"
    log_data = []
    log_interval_steps = cfg["train"].get("log_interval_steps", 10)

    # Load data
    dl_train, dl_val, dl_test = make_cifar100_loaders(
        cfg["dataset"]["path"], cfg["train"]["batch_size"], download=True
    )

    # Build model, optimizer and scheduler
    model = build_model(cfg["dataset"]["num_classes"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["optimizer"]["lr"], weight_decay=cfg["train"]["optimizer"]["weight_decay"])
    sched = CosineAnnealingLR(opt, T_max=cfg["train"]["epochs"]) if cfg["train"].get("scheduler", {}).get("name") == "cosine" else None

    # Load checkpoint based on training mode
    training_mode = cfg.get("training_mode", "resume_training")
    latest_checkpoint_path = checkpoint_dir / "latest.pth"
    
    if training_mode == "train_from_scratch":
        print("=== TRAINING FROM SCRATCH MODE ===")
        print("Ignoring any existing checkpoints and starting fresh training.")
        # Optionally backup existing checkpoints
        if latest_checkpoint_path.exists():
            backup_dir = checkpoint_dir / f"backup_{int(torch.randn(1).item() * 1000000)}"
            backup_dir.mkdir(exist_ok=True)
            import shutil
            for ckpt_file in checkpoint_dir.glob("*.pth"):
                if ckpt_file.name != "backup":
                    shutil.move(str(ckpt_file), str(backup_dir / ckpt_file.name))
            print(f"Existing checkpoints backed up to: {backup_dir}")
        start_epoch = 0
        best_val_top1 = 0.0
        
    elif training_mode == "resume_training":
        print("=== RESUME TRAINING MODE ===")
        if latest_checkpoint_path.exists():
            try:
                checkpoint = torch.load(latest_checkpoint_path, map_location=device, weights_only=False)
                model.load_state_dict(checkpoint["model_state_dict"], strict=False)
                try:
                    opt.load_state_dict(checkpoint["optimizer_state_dict"])
                except Exception as e:
                    print(f"Warning: Could not load optimizer state: {e}")
                    print("Optimizer will be reinitialized.")
                
                if sched and checkpoint.get("scheduler_state_dict"):
                    try:
                        sched.load_state_dict(checkpoint["scheduler_state_dict"])
                    except Exception as e:
                        print(f"Warning: Could not load scheduler state: {e}")
                        
                start_epoch = checkpoint["epoch"] + 1
                best_val_top1 = checkpoint.get("best_val_top1", 0.0)
                print(f"Successfully resumed from epoch {checkpoint['epoch']}, best_val_top1: {best_val_top1:.2f}%")
            except Exception as e:
                print(f"Error loading checkpoint: {e}")
                print("Starting training from scratch...")
                start_epoch = 0
                best_val_top1 = 0.0
        else:
            print("No checkpoint found. Starting training from scratch...")
            start_epoch = 0
            best_val_top1 = 0.0

    scaler = torch.cuda.amp.GradScaler(enabled=bool(cfg["train"].get("amp", True)))

    steps_per_epoch = len(dl_train)
    interval = int(cfg["lnn"]["surgery_interval_steps"]) if "lnn" in cfg else 999999

    for epoch in range(start_epoch, cfg["train"]["epochs"]):
        model.train()
        for it, (x, y) in enumerate(dl_train):
            x, y = x.to(device), y.to(device)
            # Only print if shape changes
            current_x_shape = x.shape
            if current_x_shape != _prev_x_shape:
                print(f"Input x shape before model: {current_x_shape}")
                _prev_x_shape = current_x_shape
            with step_timer() as stats, torch.cuda.amp.autocast(enabled=scaler.is_enabled()):
                logits = model(x)
                expected_c = int(cfg["dataset"]["num_classes"])
                if logits.dim() != 2 or logits.size(1) != expected_c:
                    raise RuntimeError(f"Logits shape mismatch: got {tuple(logits.shape)}, expected (N,{expected_c})")
                loss = F.cross_entropy(logits, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)

            # Online life update for the LifeSequential body of the model (model[1])
            # model[1] is our LifeSequential instance (dynamic_body)
            if isinstance(model[1], LifeSequential):
                model[1].step_life()

            # Periodic surgery window for the LifeSequential body
            global_step = epoch * steps_per_epoch + it + 1
            if global_step % interval == 0:
                if isinstance(model[1], LifeSequential):
                    # Perform surgery step, which includes compact, regrow, and optimizer state migration
                    # Replace the separate compact, regrow, and optimizer rebuild with a single surgery_step call
                    new_opt = surgery_step(
                        net=model[1], 
                        old_opt=opt,
                        per_layer_fraction=float(cfg["lnn"]["regrow"]["per_layer_fraction"]),
                        min_new=int(cfg["lnn"]["regrow"]["min_new"]),
                        max_new_total=int(cfg["lnn"]["regrow"]["max_new_total"]),
                        strategy=str(cfg["lnn"]["regrow"]["strategy"]),
                        input_bias_gamma=float(cfg["lnn"]["regrow"]["input_bias_gamma"]),
                        init_scale=float(cfg["lnn"]["regrow"]["init_scale"]),
                        birth_life=None if str(cfg["lnn"]["regrow"]["birth_life"]).lower() == "auto" else float(cfg["lnn"]["regrow"]["birth_life"]),
                        migrate_adam_state=True # Crucial for stability
                    )
                    if new_opt is not None: # surgery_step returns None if old_opt is None and migrate_adam_state is False
                        opt = new_opt
                # The old optimizer rebuild is removed as surgery_step handles it

            # Log intermediate data
            if global_step % log_interval_steps == 0:
                log_entry = {
                    "epoch": epoch,
                    "global_step": global_step,
                    "loss": loss.item(),
                    "val_top1": -1.0, # Placeholder, updated at epoch end
                    "metrics": {},
                    "lnn_stats": {},
                }
                # Collect LNN specific stats
                if isinstance(model[1], LifeSequential):
                    lnn_stats = {}
                    for idx, layer in enumerate(model[1].layers):
                        if isinstance(layer, LifeLinear):
                            lnn_stats[f"fc{idx//2 + 1}_out_features"] = layer.out_features
                            lnn_stats[f"fc{idx//2 + 1}_life_mean"] = layer.life.mean().item()
                            lnn_stats[f"fc{idx//2 + 1}_life_std"] = layer.life.std().item()
                    log_entry["lnn_stats"] = lnn_stats
                log_data.append(log_entry)

        if sched is not None:
            sched.step()

        # Validation
        model.eval()
        correct1 = 0.0
        total = 0
        with torch.no_grad():
            for x, y in dl_val:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                acc = classification_topk(logits, y, ks=(1,))
                correct1 += acc[1] * x.size(0) / 100.0
                total += x.size(0)
        top1 = correct1 / max(1, total)
        print(f"epoch={epoch+1} val_top1={top1*100:.2f}%")

        # Update val_top1 for all log entries of this epoch
        for entry in log_data:
            if entry["epoch"] == epoch:
                entry["val_top1"] = top1
        with open(log_path, "w", encoding="utf-8") as f:
            json.dump(log_data, f, indent=4)

        # Checkpoint logic
        checkpoint_interval = cfg["train"].get("checkpoint_interval_epochs", 1) # Default to 1 if not specified
        if (epoch + 1) % checkpoint_interval == 0:
            checkpoint_path = checkpoint_dir / f"epoch_{epoch+1:03d}.pth"
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": opt.state_dict(),
                "scheduler_state_dict": sched.state_dict() if sched else None,
                "val_top1": top1,
                "best_val_top1": best_val_top1,
            }, checkpoint_path)
            (checkpoint_dir / "latest.pth").unlink(missing_ok=True)
            os.link(checkpoint_path, checkpoint_dir / "latest.pth")

        if top1 > best_val_top1:
            best_val_top1 = top1
            best_model_path = checkpoint_dir / "best_model.pth"
            torch.save(model.state_dict(), best_model_path)
            print(f"New best model saved with val_top1: {best_val_top1*100:.2f}%")


