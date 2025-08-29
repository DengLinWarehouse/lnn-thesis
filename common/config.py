"""
Config utilities: YAML loader and seed management.

This module intentionally keeps a very small surface area so that other
components can depend on it without causing import cycles.
"""
from __future__ import annotations

import os
import random
from typing import Any, Dict

import yaml
import numpy as np


def load_config(path: str) -> Dict[str, Any]:
    """Load a YAML configuration file into a dictionary.

    Args:
        path: Path to a YAML file.

    Returns:
        A dictionary with configuration values.
    """
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Invalid config at {path}: expected dict, got {type(cfg)}")
    return cfg


def validate_config(cfg: Dict[str, Any]) -> None:
    """Lightweight schema validation to reduce config drift.

    This checks the presence and basic types of commonly used keys.
    It is intentionally minimal (no external deps) and non-invasive.
    Raises ValueError on critical issues.
    """
    # Required top-level keys
    for key in ("experiment", "output_dir", "dataset", "train"):
        if key not in cfg:
            raise ValueError(f"Missing required config key: {key}")

    # Dataset
    ds = cfg.get("dataset", {})
    if not isinstance(ds, dict):
        raise ValueError("dataset must be a mapping")
    if "name" not in ds or not isinstance(ds["name"], str):
        raise ValueError("dataset.name must be a string")
    if "path" not in ds or not isinstance(ds["path"], str):
        raise ValueError("dataset.path must be a string")

    # Train
    tr = cfg.get("train", {})
    if not isinstance(tr, dict):
        raise ValueError("train must be a mapping")
    if "epochs" not in tr or not isinstance(tr["epochs"], int):
        raise ValueError("train.epochs must be an int")
    if "batch_size" not in tr or not isinstance(tr["batch_size"], int):
        raise ValueError("train.batch_size must be an int")
    opt = tr.get("optimizer", {})
    if not isinstance(opt, dict) or "lr" not in opt:
        raise ValueError("train.optimizer.lr must be provided")

    # Fairness (optional)
    fr = cfg.get("fairness", None)
    if fr is not None:
        if not isinstance(fr, dict):
            raise ValueError("fairness must be a mapping when provided")
        if "align" in fr and not isinstance(fr["align"], list):
            raise ValueError("fairness.align must be a list when provided")

    # Model (optional, but when present must be mapping)
    md = cfg.get("model", None)
    if md is not None and not isinstance(md, dict):
        raise ValueError("model must be a mapping when provided")


def set_global_seed(seed: int) -> None:
    """Set seeds for Python, NumPy, and (if available) PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch  # Local import to avoid hard dependency at import time

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        # PyTorch not installed or not available; seed Python/NumPy only.
        pass


def get_device() -> torch.device:
    """Return the appropriate device (CUDA if available, else CPU)."""
    import torch # Local import
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def ensure_dir(path: str) -> None:
    """Create a directory if it does not exist."""
    os.makedirs(path, exist_ok=True)


