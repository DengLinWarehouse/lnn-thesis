"""
Trainer for PTB language modeling on Life Neural Network (LNN).
"""
from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from life_NN.models.backbones import LstmSmall
from life_NN.models.life_layers import LifeLinear
from common.config import get_device # Import get_device


class LMHead(nn.Module):
    def __init__(self, hidden: int, vocab_size: int) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


def build_model(vocab_size: int) -> nn.Module:
    core = LstmSmall(vocab_size)
    # 中间可插入 LifeLinear 以示例（此处使用线性映射保持简洁）
    head = LMHead(core.hidden, vocab_size)
    model = nn.Sequential(core, head)
    return model


def train(cfg: Dict) -> None:
    # 简化：此处只给出训练骨架，数据加载与 BPTT 迭代留给真实 runner 实现
    device = get_device() # Use the centralized device selection
    vocab_size = int(cfg["dataset"]["vocab_size"])  # 需由实际数据管线提供
    model = build_model(vocab_size).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["optimizer"]["lr"], weight_decay=cfg["train"]["optimizer"].get("weight_decay", 0.0))
    scaler = torch.cuda.amp.GradScaler(enabled=bool(cfg["train"].get("amp", True)))

    # 伪迭代（占位）：
    for epoch in range(cfg["train"]["epochs"]):
        model.train()
        # 假设已经有 DataLoader 产生 (x, y) 的 token 序列对
        # for x, y in dl_train:
        #     x, y = x.to(device), y.to(device)
        #     with torch.cuda.amp.autocast(enabled=scaler.is_enabled()):
        #         logits = model(x)
        #         loss = F.cross_entropy(logits.view(-1, vocab_size), y.view(-1))
        #     scaler.scale(loss).backward()
        #     scaler.step(opt)
        #     scaler.update()
        #     opt.zero_grad(set_to_none=True)
        pass


