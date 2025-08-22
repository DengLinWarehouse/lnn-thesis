"""
Trainer skeleton for CreditCardFraud Baseline (tabular).
"""
from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from classic_NN.models.backbones import TabMLPBackbone
from classic_NN.models.heads import MLP
from common.config import get_device # Import get_device


def build_model(in_features: int) -> nn.Module:
    backbone = TabMLPBackbone(in_features)
    head = MLP([64, 32, 1])
    return nn.Sequential(backbone, head)


def train(cfg: Dict, feature_dim: int) -> None:
    device = get_device() # Use the centralized device selection
    model = build_model(feature_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["optimizer"]["lr"], weight_decay=cfg["train"]["optimizer"]["weight_decay"])
    scaler = torch.cuda.amp.GradScaler(enabled=bool(cfg["train"].get("amp", True)))

    # Placeholder: integrate with your dataloader and evaluation code.
    for epoch in range(cfg["train"]["epochs"]):
        model.train()
        pass


