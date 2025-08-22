"""
Trainer for CIFAR-100 Baseline (fixed architecture).
"""
from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR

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
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dl_train, dl_val, dl_test = make_cifar100_loaders(cfg["dataset"]["path"], cfg["train"]["batch_size"])

    model = build_model(cfg["dataset"]["num_classes"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["optimizer"]["lr"], weight_decay=cfg["train"]["optimizer"]["weight_decay"])
    sched = CosineAnnealingLR(opt, T_max=cfg["train"]["epochs"]) if cfg["train"].get("scheduler", {}).get("name") == "cosine" else None

    scaler = torch.cuda.amp.GradScaler(enabled=bool(cfg["train"].get("amp", True)))

    for epoch in range(cfg["train"]["epochs"]):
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

        if sched is not None:
            sched.step()

        # Validation
        top1 = _validate_model(model, dl_val, device)
        print(f"epoch={epoch+1} val_top1={top1*100:.2f}%")


