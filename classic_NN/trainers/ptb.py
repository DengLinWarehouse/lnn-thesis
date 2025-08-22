"""
Trainer skeleton for PTB Baseline (language modeling).
"""
from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from classic_NN.models.backbones import LstmSmall
from common.config import get_device # Import get_device


class LMHead(nn.Module):
    def __init__(self, hidden: int, vocab_size: int) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


def build_model(vocab_size: int) -> nn.Module:
    core = LstmSmall(vocab_size)
    head = LMHead(core.hidden, vocab_size)
    return nn.Sequential(core, head)


def train(cfg: Dict) -> None:
    device = get_device() # Use the centralized device selection
    vocab_size = int(cfg["dataset"]["vocab_size"])  # Provided by data pipeline
    model = build_model(vocab_size).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["optimizer"]["lr"], weight_decay=cfg["train"]["optimizer"].get("weight_decay", 0.0))
    scaler = torch.cuda.amp.GradScaler(enabled=bool(cfg["train"].get("amp", True)))

    # Placeholder training loop; integrate with real PTB loader in your runner
    for epoch in range(cfg["train"]["epochs"]):
        model.train()
        pass


