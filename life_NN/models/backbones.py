"""
Lightweight backbones for CIFAR and tabular tasks, plus a small LSTM block.
These are intentionally simple to keep files concise and focused.
"""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn


class CnnSmall(nn.Module):
    """A small CNN for CIFAR (feature dim ~512)."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),  # 16x16
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),  # 8x8
            nn.Conv2d(128, 256, 3, padding=1), nn.ReLU(),
            nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(),
        )
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1)) # Output is (batch_size, 256, 1, 1)
        self.proj = nn.Linear(256, 512) # Projects from 256 to 512

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x) # (batch_size, 256, 8, 8) after the convs
        x = self.global_pool(x) # (batch_size, 256, 1, 1)
        x = x.flatten(1) # (batch_size, 256)
        x = self.proj(x) # (batch_size, 512)
        return x


class TabMLPBackbone(nn.Module):
    """Simple MLP backbone for tabular data; outputs hidden features."""

    def __init__(self, in_features: int, hidden: Tuple[int, int] = (128, 64)) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden[0]), nn.ReLU(),
            nn.Linear(hidden[0], hidden[1]), nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class LstmSmall(nn.Module):
    """Tiny LSTM language model core (exposes hidden for head)."""

    def __init__(self, vocab_size: int, emb: int = 256, hidden: int = 650, num_layers: int = 2) -> None:
        super().__init__()
        self.encoder = nn.Embedding(vocab_size, emb)
        self.lstm = nn.LSTM(emb, hidden, num_layers=num_layers, batch_first=True)
        self.hidden = hidden

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch, seq]
        emb = self.encoder(x)
        out, _ = self.lstm(emb)
        return out[:, -1, :]  # use last step hidden as features


