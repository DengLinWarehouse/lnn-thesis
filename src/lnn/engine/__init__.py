"""
LNN Engine
==========

Sparsity scheduling and evolution control components.

The engine module contains the high-level logic for controlling when
and how much to prune/grow during training.

Available Components:
    - AdaptiveEvolutionScheduler: Three-phase evolution with entropy gating
    - CheckpointManager: Multi-objective checkpoint management
"""

from lnn.engine.evolution_scheduler import AdaptiveEvolutionScheduler
from lnn.engine.checkpoint_manager import CheckpointManager

__all__ = [
    "AdaptiveEvolutionScheduler",
    "CheckpointManager",
]
