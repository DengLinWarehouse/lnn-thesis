"""
Entry point to run Life Neural Network experiments from YAML configs.
"""
from __future__ import annotations

import argparse
from typing import Dict

import os
import sys

# Ensure project root is on sys.path
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from common.config import load_config, set_global_seed, ensure_dir, validate_config


def main() -> None:
    ap = argparse.ArgumentParser(description="Life Neural Network Experiment Runner")
    ap.add_argument("--config", type=str, required=True, help="Path to YAML configuration file")
    ap.add_argument("--mode", type=str, choices=["train_from_scratch", "resume_training"], 
                    default=None, help="Training mode: train_from_scratch or resume_training (overrides YAML train.run_mode)")
    ap.add_argument("--resume_from", type=str, default=None, help="Optional explicit checkpoint path to resume from (overrides latest.pth)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    validate_config(cfg)
    # 训练模式优先级：命令行 --mode > YAML train.run_mode > 默认 resume_training
    run_mode_yaml = str(cfg.get("train", {}).get("run_mode", "resume_training"))
    cfg["training_mode"] = args.mode if args.mode else run_mode_yaml
    if args.resume_from:
        # 命令行优先级高于 YAML；写入 cfg.train.resume_from，训练器会优先使用该路径
        cfg.setdefault("train", {})["resume_from"] = args.resume_from
    ensure_dir(cfg["output_dir"])
    for seed in cfg.get("seed_list", [0]):
        # 为当前运行记录并设置随机种子，便于数据划分等过程可复现
        seed_int = int(seed)
        set_global_seed(seed_int)
        cfg["current_seed"] = seed_int
        task = cfg["dataset"]["name"].lower()
        if task == "cifar100":
            from life_NN.trainers.cifar100 import train as train_cifar

            train_cifar(cfg)
        elif task == "ptb":
            from life_NN.trainers.ptb import train as train_ptb

            train_ptb(cfg)
        elif task == "creditcardfraud":
            from life_NN.trainers.credit import train as train_credit

            # In real use, detect feature_dim from dataset
            train_credit(cfg, feature_dim=30)
        else:
            raise ValueError(f"Unknown dataset: {task}")


if __name__ == "__main__":
    main()


