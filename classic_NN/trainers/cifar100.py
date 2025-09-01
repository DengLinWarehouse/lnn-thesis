"""
Trainer for CIFAR-100 Baseline (fixed architecture).
"""
from __future__ import annotations

from typing import Dict, List
import time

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


def build_model(num_classes: int = 100, head_layers: List[int] | None = None) -> nn.Module:
    """
    Builds the complete CIFAR-100 classification model.
    Combines CnnSmall backbone with an MLP head.
    Args:
        num_classes: The number of output classes for the classification head.
    Returns:
        A nn.Module representing the complete model.
    """
    backbone = CnnSmall()
    layers = head_layers or [512, 256, num_classes]
    # 保证输入维度与 backbone 输出一致
    if layers[0] != 512:
        layers[0] = 512
    if layers[-1] != num_classes:
        layers[-1] = num_classes
    head = MLP(layers)
    model = nn.Sequential(backbone, head)
    return model


def train(cfg: Dict) -> None:
    """
    Trains the CIFAR-100 classification model.
    Args:
        cfg: Configuration dictionary containing training and dataset parameters.
    """
    device = get_device()
    dl_train, dl_val, dl_test = make_cifar100_loaders(
        cfg["dataset"]["path"],
        cfg["train"]["batch_size"],
        num_workers=int(cfg["train"].get("num_workers", 4)),
        download=True,
        normalization=str(cfg["dataset"].get("normalization", "imagenet")),
        seed=int(cfg.get("current_seed", cfg.get("seed_list", [0])[0])),
    )

    head_layers = [int(x) for x in cfg.get("model", {}).get("head", {}).get("layers", [512, 256, cfg["dataset"]["num_classes"]])]
    model = build_model(cfg["dataset"]["num_classes"], head_layers=head_layers).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["train"]["optimizer"]["lr"]), weight_decay=float(cfg["train"]["optimizer"].get("weight_decay", 0.0)))
    sched = None
    if str(cfg["train"].get("scheduler", {}).get("name", "none")).lower() == "cosine":
        total_epochs = int(cfg["train"]["epochs"])
        warmup_epochs = int(cfg["train"].get("scheduler", {}).get("warmup_epochs", 0))
        base = CosineAnnealingLR(opt, T_max=max(1, total_epochs - warmup_epochs))

        if warmup_epochs > 0:
            class _WarmupThenScheduler(torch.optim.lr_scheduler._LRScheduler):
                def __init__(self, optimizer, warmup_epochs, base):
                    self._warmup_epochs = int(warmup_epochs)
                    self._base = base
                    super().__init__(optimizer)
                def get_lr(self):
                    if self.last_epoch < self._warmup_epochs:
                        scale = float(self.last_epoch + 1) / float(self._warmup_epochs)
                        return [lr * scale for lr in self.base_lrs]
                    self._base.last_epoch = self.last_epoch - self._warmup_epochs
                    return self._base.get_last_lr()
                def step(self, epoch=None):
                    super().step(epoch)
                    if self.last_epoch >= self._warmup_epochs:
                        self._base.step(epoch=None)
            sched = _WarmupThenScheduler(opt, warmup_epochs=warmup_epochs, base=base)
        else:
            sched = base

    scaler = torch.cuda.amp.GradScaler(enabled=bool(cfg["train"].get("amp", True)))

    checkpoint_dir = Path(cfg["output_dir"]) / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_val_top1 = 0.0
    start_epoch = 0

    # For logging intermediate data
    log_dir = Path(cfg["output_dir"]) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"training_data_{cfg.get('current_seed', cfg.get('seed_list', [0])[0])}.json"
    log_data = []
    log_interval_steps = cfg["train"].get("log_interval_steps", 10)

    # Load checkpoint based on training mode
    training_mode = cfg.get("training_mode", "resume_training")
    latest_checkpoint_path = checkpoint_dir / "latest.pth"
    # 支持 YAML/命令行指定 resume_from 与策略（resume=继续；finetune=仅载入权重并从 epoch 0 开始）
    explicit_resume_path = cfg.get("train", {}).get("resume_from", None)
    resume_policy = str(cfg.get("train", {}).get("resume_policy", "resume")).lower()
    from pathlib import Path as _P
    if explicit_resume_path:
        explicit_resume_path = _P(explicit_resume_path)
        if not explicit_resume_path.is_absolute():
            explicit_resume_path = _P(os.path.dirname(os.path.dirname(__file__))) / explicit_resume_path
    
    if training_mode == "train_from_scratch":
        print("=== TRAINING FROM SCRATCH MODE ===")
        print("Ignoring any existing checkpoints and starting fresh training.")
        
        # Backup existing checkpoints
        if latest_checkpoint_path.exists():
            backup_dir = checkpoint_dir / f"backup_{int(torch.randn(1).item() * 1000000)}"
            backup_dir.mkdir(exist_ok=True)
            import shutil
            for ckpt_file in checkpoint_dir.glob("*.pth"):
                if ckpt_file.name != "backup":
                    shutil.move(str(ckpt_file), str(backup_dir / ckpt_file.name))
            print(f"Existing checkpoints backed up to: {backup_dir}")
        
        # Backup existing training logs (same style as checkpoints)
        if log_dir.exists():
            log_files = []
            for pattern in ["*.json", "*.csv", "*.log", "*.txt"]:
                for file_path in log_dir.glob(pattern):
                    if not file_path.name.startswith("backup"):
                        log_files.append(file_path)
            if log_files:
                backup_dir = log_dir / f"backup_{int(torch.randn(1).item() * 1000000)}"
                backup_dir.mkdir(exist_ok=True)
                for log_file in log_files:
                    shutil.move(str(log_file), str(backup_dir / log_file.name))
                print(f"Existing logs backed up to: {backup_dir}")
        
        start_epoch = 0
        best_val_top1 = 0.0
        
    elif training_mode == "resume_training":
        print("=== RESUME TRAINING MODE ===")
        resume_path = explicit_resume_path if explicit_resume_path else latest_checkpoint_path
        if resume_path and resume_path.exists():
            try:
                print(f"[Resume] loading from: {resume_path}")
                checkpoint = torch.load(resume_path, map_location=device, weights_only=False)
                # 支持两种策略：
                if resume_policy == "finetune":
                    # 仅载入权重；从 epoch 0 开始重新训练，优化器/调度器重置
                    msd = checkpoint if isinstance(checkpoint, dict) and "model_state_dict" not in checkpoint else checkpoint.get("model_state_dict", {})
                    model.load_state_dict(msd, strict=False)
                    start_epoch = 0
                    best_val_top1 = 0.0
                    print("Finetune mode: loaded weights only; starting from epoch 0")
                else:
                    # resume：载入所有状态并从原 epoch+1 继续
                    model.load_state_dict(checkpoint["model_state_dict"], strict=False)
                    try:
                        opt.load_state_dict(checkpoint["optimizer_state_dict"])
                    except Exception as e:
                        print(f"Warning: Could not load optimizer state: {e}")
                    if sched and checkpoint.get("scheduler_state_dict"):
                        try:
                            sched.load_state_dict(checkpoint["scheduler_state_dict"])
                        except Exception as e:
                            print(f"Warning: Could not load scheduler state: {e}")
                    start_epoch = checkpoint.get("epoch", -1) + 1
                    best_val_top1 = checkpoint.get("best_val_top1", 0.0)
                    print(f"Successfully resumed from epoch {checkpoint.get('epoch', -1)}, best_val_top1: {best_val_top1:.2f}%")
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

    # 固定时间上限（分钟）支持
    max_minutes = None
    try:
        if "fairness" in cfg and cfg["fairness"].get("align") and "fixed_time" in cfg["fairness"].get("align", []):
            max_minutes = float(cfg["fairness"]["fixed_time"].get("minutes", None))
    except Exception:
        max_minutes = None
    t0 = time.perf_counter()

    stop_training = False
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
                    "metrics": {
                        "step_time_ms": stats.ms,
                        "throughput_per_s": (x.size(0) / (stats.ms / 1000.0 + 1e-12)),
                        "max_cuda_mem_bytes": int(stats.max_cuda_mem),
                    },
                }
                log_data.append(log_entry)

            # 固定时间上限检查
            if max_minutes is not None and (time.perf_counter() - t0) >= max_minutes * 60.0:
                stop_training = True
                break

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
            try:
                os.link(checkpoint_path, checkpoint_dir / "latest.pth")
            except Exception:
                import shutil
                shutil.copy2(checkpoint_path, checkpoint_dir / "latest.pth")

        if top1 > best_val_top1:
            best_val_top1 = top1
            best_model_path = checkpoint_dir / "best_model.pth"
            torch.save(model.state_dict(), best_model_path)
            print(f"New best model saved with val_top1: {best_val_top1*100:.2f}%")

        if stop_training:
            print(f"Reached fixed time budget ({max_minutes} min). Stopping training early.")
            break


