"""
Lightweight backbones for baseline experiments (CNN, Tabular MLP, LSTM core).
"""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn


class CnnSmall(nn.Module):
    """A small CNN backbone for CIFAR-100 classification.
    Input: (batch_size, 3, 32, 32) image.
    Output: (batch_size, 512) feature vector.
    """
    def __init__(self) -> None:
        """Initializes the CnnSmall model with convolutional and linear layers."""
        super().__init__()
        self.features = nn.Sequential(
            # Input: (batch_size, 3, 32, 32)
            nn.Conv2d(3, 64, 3, padding=1), nn.ReLU(), # Output: (batch_size, 64, 32, 32)
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), # Output: (batch_size, 64, 32, 32)
            nn.MaxPool2d(2),  # Output: (batch_size, 64, 16, 16)
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), # Output: (batch_size, 128, 16, 16)
            nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(), # Output: (batch_size, 128, 16, 16)
            nn.MaxPool2d(2),  # Output: (batch_size, 128, 8, 8)
            nn.Conv2d(128, 256, 3, padding=1), nn.ReLU(), # Output: (batch_size, 256, 8, 8)
            nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(), # Output: (batch_size, 256, 8, 8)
        )
        # After features, shape is (batch_size, 256, 8, 8)
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1)) # Output: (batch_size, 256, 1, 1)
        # After global_pool, flatten to (batch_size, 256)
        self.proj = nn.Linear(256, 512) # Projects from 256 features to 512 features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Performs the forward pass through the CnnSmall backbone.
 
        Args:
            x: Input tensor of shape (batch_size, 3, 32, 32).
 
        Returns:
            Output feature vector of shape (batch_size, 512).
        """
        x = self.features(x)
        x = self.global_pool(x)
        x = x.flatten(1) # Flatten to (batch_size, 256)
        x = self.proj(x)
        return x


class TabMLPBackbone(nn.Module):
    def __init__(self, in_features: int, hidden_dims: list[int] = None, dropout: float = 0.1) -> None:
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [128, 64]
        
        layers = []
        prev_dim = in_features
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim
        
        # 移除最后一个dropout层
        if layers:
            layers = layers[:-1]
        
        self.net = nn.Sequential(*layers)
        self.out_features = hidden_dims[-1] if hidden_dims else in_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class LstmSmall(nn.Module):
    def __init__(self, vocab_size: int, emb: int = 256, hidden: int = 650, num_layers: int = 2) -> None:
        super().__init__()
        self.encoder = nn.Embedding(vocab_size, emb)
        self.lstm = nn.LSTM(emb, hidden, num_layers=num_layers, batch_first=True)
        self.hidden = hidden

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (batch_size, seq_len)
        emb = self.encoder(x)  # (batch_size, seq_len, emb_dim)
        out, _ = self.lstm(emb)  # (batch_size, seq_len, hidden_dim)
        # 对于语言模型，返回所有时间步的输出
        return out  # (batch_size, seq_len, hidden_dim)
