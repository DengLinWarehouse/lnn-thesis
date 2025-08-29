"""
Entry point to run Baseline experiments from YAML configs.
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
    ap = argparse.ArgumentParser(description="Classic Neural Network Experiment Runner")
    ap.add_argument("--config", type=str, required=True, help="Path to YAML configuration file")
    ap.add_argument("--mode", type=str, choices=["train_from_scratch", "resume_training"], 
                    default=None, help="Training mode: train_from_scratch or resume_training (overrides YAML train.run_mode)")
    ap.add_argument("--resume_from", type=str, default=None, help="Optional explicit checkpoint or state-dict path to load weights from")
    ap.add_argument("--resume_policy", type=str, choices=["resume", "finetune"], default=None, help="resume: load optimizer/scheduler/epoch; finetune: load weights only and start from epoch 0")
    args = ap.parse_args()
    cfg = load_config(args.config)
    validate_config(cfg)
    # 训练模式优先级：命令行 --mode > YAML train.run_mode > 默认 resume_training
    run_mode_yaml = str(cfg.get("train", {}).get("run_mode", "resume_training"))
    cfg["training_mode"] = args.mode if args.mode else run_mode_yaml
    if args.resume_from:
        cfg.setdefault("train", {})["resume_from"] = args.resume_from
    if args.resume_policy:
        cfg.setdefault("train", {})["resume_policy"] = args.resume_policy
    ensure_dir(cfg["output_dir"])
    for seed in cfg.get("seed_list", [0]):
        seed_int = int(seed)
        set_global_seed(seed_int)
        cfg["current_seed"] = seed_int
        task = cfg["dataset"]["name"].lower()
        if task == "cifar100":
            from classic_NN.trainers.cifar100 import train as train_cifar

            train_cifar(cfg)
        elif task == "ptb":
            from classic_NN.trainers.ptb import train as train_ptb

            train_ptb(cfg)
        elif task == "creditcardfraud":
            from classic_NN.trainers.credit import train as train_credit

            train_credit(cfg, feature_dim=30)
        else:
            raise ValueError(f"Unknown dataset: {task}")


if __name__ == "__main__":
    main()


