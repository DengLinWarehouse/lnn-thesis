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


