"""
Trainer for CreditCardFraud (tabular) on Life Neural Network (LNN).
"""
from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from life_NN.models.backbones import TabMLPBackbone
from life_NN.models.heads import LifeMLP
from life_NN.models.life_layers import LifeSequential, LifeLinear
from common.metrics import binary_cls_metrics
from common.config import get_device # Import get_device


def build_model(in_features: int) -> nn.Module:
    backbone = TabMLPBackbone(in_features)
    head = LifeMLP([64, 32, 1], last_layer_static=True)
    return nn.Sequential(backbone, head)


def train(cfg: Dict, feature_dim: int) -> None:
    device = get_device() # Use the centralized device selection
    model = build_model(feature_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["optimizer"]["lr"], weight_decay=cfg["train"]["optimizer"]["weight_decay"])
    scaler = torch.cuda.amp.GradScaler(enabled=bool(cfg["train"].get("amp", True)))

    # Data pipeline is assumed to be provided externally. The trainer focuses on LNN surgery integration.
    # for x, y in dl_train:
    #     x, y = x.to(device), y.to(device)
    #     with torch.cuda.amp.autocast(enabled=scaler.is_enabled()):
    #         logits = model(x)
    #         loss = F.binary_cross_entropy_with_logits(logits.view(-1), y.float().view(-1))
    #     scaler.scale(loss).backward()
    #     scaler.step(opt)
    #     scaler.update()
    #     opt.zero_grad(set_to_none=True)
    pass


