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
    
    # 设置日志目录并备份现有日志（如果是从头训练）
    from pathlib import Path
    log_dir = Path(cfg["output_dir"]) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    
    training_mode = cfg.get("training_mode", "resume_training")
    if training_mode == "train_from_scratch":
        print("=== TRAINING FROM SCRATCH MODE ===")
        if log_dir.exists():
            log_files = []
            for pattern in ["*.json", "*.csv", "*.log", "*.txt"]:
                for file_path in log_dir.glob(pattern):
                    if not file_path.name.startswith("backup"):
                        log_files.append(file_path)
            if log_files:
                import shutil
                backup_dir = log_dir / f"backup_{int(torch.randn(1).item() * 1000000)}"
                backup_dir.mkdir(exist_ok=True)
                for log_file in log_files:
                    shutil.move(str(log_file), str(backup_dir / log_file.name))
                print(f"Existing logs backed up to: {backup_dir}")
    
    model = build_model(feature_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["optimizer"]["lr"], weight_decay=cfg["train"]["optimizer"]["weight_decay"])
    scaler = torch.cuda.amp.GradScaler(enabled=bool(cfg["train"].get("amp", True)))

    # Placeholder: integrate with your dataloader and evaluation code.
    for epoch in range(cfg["train"]["epochs"]):
        model.train()
        pass


