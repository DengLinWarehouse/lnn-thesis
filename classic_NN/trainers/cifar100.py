"""
Trainer for CIFAR-100 Baseline (fixed architecture).
"""
from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR
import os # Import os
from pathlib import Path # Import Path
import json # Import json

from common.config import get_device
from common.metrics import classification_topk
from common.profiler import step_timer
from classic_NN.data.cifar import make_cifar100_loaders
from classic_NN.models.backbones import CnnSmall
from classic_NN.models.heads import MLP


def _validate_model(model: nn.Module, dl_val: torch.utils.data.DataLoader, device: torch.device) -> float:
    """
    Performs validation on the model and returns the top-1 accuracy.
    Args:
        model: The neural network model to validate.
        dl_val: DataLoader for the validation set.
        device: The device (CPU or CUDA) to run the validation on.
    Returns:
        The top-1 accuracy on the validation set.
    """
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
    return top1


def build_model(num_classes: int = 100) -> nn.Module:
    """
    Builds the complete CIFAR-100 classification model.
    Combines CnnSmall backbone with an MLP head.
    Args:
        num_classes: The number of output classes for the classification head.
    Returns:
        A nn.Module representing the complete model.
    """
    backbone = CnnSmall()
    head = MLP([512, 256, num_classes])
    model = nn.Sequential(backbone, head)
    return model


def train(cfg: Dict) -> None:
    """
    Trains the CIFAR-100 classification model.
    Args:
        cfg: Configuration dictionary containing training and dataset parameters.
    """
    device = get_device()
    dl_train, dl_val, dl_test = make_cifar100_loaders(cfg["dataset"]["path"], cfg["train"]["batch_size"])

    model = build_model(cfg["dataset"]["num_classes"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["optimizer"]["lr"], weight_decay=cfg["train"]["optimizer"]["weight_decay"])
    sched = CosineAnnealingLR(opt, T_max=cfg["train"]["epochs"]) if cfg["train"].get("scheduler", {}).get("name") == "cosine" else None

    scaler = torch.cuda.amp.GradScaler(enabled=bool(cfg["train"].get("amp", True)))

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
                model.load_state_dict(checkpoint["model_state_dict"])
                opt.load_state_dict(checkpoint["optimizer_state_dict"])
                if sched and checkpoint.get("scheduler_state_dict"):
                    sched.load_state_dict(checkpoint["scheduler_state_dict"])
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

    steps_per_epoch = len(dl_train) # Add steps_per_epoch for global_step calculation

    for epoch in range(start_epoch, cfg["train"]["epochs"]):
        model.train()
        for it, (x, y) in enumerate(dl_train):
            x, y = x.to(device), y.to(device)
            with step_timer() as stats, torch.cuda.amp.autocast(enabled=scaler.is_enabled()):
                logits = model(x)
                loss = F.cross_entropy(logits, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)

            # Log intermediate data
            global_step = epoch * steps_per_epoch + it + 1
            if global_step % log_interval_steps == 0:
                log_entry = {
                    "epoch": epoch,
                    "global_step": global_step,
                    "loss": loss.item(),
                    "val_top1": -1.0, # Placeholder, updated at epoch end
                    "metrics": {},
                }
                log_data.append(log_entry)

        if sched is not None:
            sched.step()

        # Validation
        top1 = _validate_model(model, dl_val, device)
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


