"""
LNN Core Module
===============

Low-level operations for dynamic tensor manipulation and optimizer state management.

This module contains the foundational building blocks that enable physical
sparsity operations without breaking optimizer state consistency.
"""

from lnn.core.optimizer_patch import OptimizerPatcher

__all__ = [
    "OptimizerPatcher",
]
