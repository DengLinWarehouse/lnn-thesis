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

from common.config import get_device # Import get_device
from common.metrics import classification_topk
from common.profiler import step_timer
from life_NN.data.cifar import make_cifar100_loaders
from life_NN.models.backbones import CnnSmall
from life_NN.models.life_layers import LifeSequential, LifeLinear


def build_model(num_classes: int = 100) -> nn.Module:
    backbone = CnnSmall()
    # Directly build the dynamic part of the model using LifeSequential
    # The last LifeLinear maps to num_classes and has kill_fraction_max=0.0 to protect its output dimension.
    dynamic_body = LifeSequential([
        LifeLinear(512, 256), # Input from CnnSmall, output 256
        nn.ReLU(),
        LifeLinear(256, num_classes, kill_fraction_max=0.0) # Final layer, maps to num_classes
    ])
    model = nn.Sequential(backbone, dynamic_body)
    return model


def train(cfg: Dict) -> None:
    device = get_device() # Use the centralized device selection
    _prev_x_shape = None # Initialize variable to store previous shape
    dl_train, dl_val, dl_test = make_cifar100_loaders(
        cfg["dataset"]["path"], cfg["train"]["batch_size"], download=True
    )

    model = build_model(cfg["dataset"]["num_classes"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["optimizer"]["lr"], weight_decay=cfg["train"]["optimizer"]["weight_decay"])
    sched = CosineAnnealingLR(opt, T_max=cfg["train"]["epochs"]) if cfg["train"].get("scheduler", {}).get("name") == "cosine" else None

    scaler = torch.cuda.amp.GradScaler(enabled=bool(cfg["train"].get("amp", True)))

    steps_per_epoch = len(dl_train)
    interval = int(cfg["lnn"]["surgery_interval_steps"]) if "lnn" in cfg else 999999

    for epoch in range(cfg["train"]["epochs"]):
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
                    # Perform compact and regrow on the LifeSequential instance
                    model[1].compact()
                    if cfg["lnn"].get("regrow", {}).get("enabled", True):
                        model[1].regrow(
                            per_layer_fraction=float(cfg["lnn"]["regrow"]["per_layer_fraction"]),
                            min_new=int(cfg["lnn"]["regrow"]["min_new"]),
                            max_new_total=int(cfg["lnn"]["regrow"]["max_new_total"]),
                            strategy=str(cfg["lnn"]["regrow"]["strategy"]),
                            input_bias_gamma=float(cfg["lnn"]["regrow"]["input_bias_gamma"]),
                            init_scale=float(cfg["lnn"]["regrow"]["init_scale"]),
                            birth_life=None if str(cfg["lnn"]["regrow"]["birth_life"]).lower() == "auto" else float(cfg["lnn"]["regrow"]["birth_life"]),
                        )
                # Rebuild optimizer after structural surgery
                opt = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["optimizer"]["lr"], weight_decay=cfg["train"]["optimizer"]["weight_decay"])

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


