"""
LNN - Life Neural Network
=========================

Dynamic Physical Sparsity Framework for PyTorch.

This framework implements true structural sparsity through physical tensor
manipulation, achieving real memory savings and computational speedups
during training.

Key Features:
    - Physical pruning: Actually removes neurons/channels from weight matrices
    - Automatic optimizer state migration: Maintains training momentum
    - Fisher information-based importance scoring
    - Mitosis: Neuron regrowth with symmetric perturbation
    - Multi-layer cascade synchronization
    - ResNet support with mandatory adapter pattern

Quick Start:
    >>> from lnn import LifeLinear, LifeConv2d, EvolutionaryOptimizer
    >>> 
    >>> # Create a sparse-capable layer
    >>> layer = LifeLinear(784, 256)
    >>> 
    >>> # Wrap your optimizer for automatic state migration
    >>> optimizer = torch.optim.Adam(model.parameters())
    >>> evo_optimizer = EvolutionaryOptimizer(optimizer, model)
    >>> 
    >>> # Perform surgery (pruning/growth) during training
    >>> evo_optimizer.prune_global(prune_ratio=0.1)

For detailed documentation, visit: https://lnn.readthedocs.io
"""

__version__ = "2.5.0"
__author__ = "LNN Authors"

# Core modules
from lnn.modules.life_linear import LifeLinear
from lnn.modules.life_conv import LifeConv2d
from lnn.modules.life_batchnorm import LifeBatchNorm2d

# Models
from lnn.models.life_resnet import LifeResNet, resnet18, resnet34
from lnn.models.life_resnet_block import LifeAdapter, LifeResNetBlock

# Training utilities
from lnn.training.optimizer_wrapper import EvolutionaryOptimizer

# Engine
from lnn.engine.evolution_scheduler import AdaptiveEvolutionScheduler
from lnn.engine.checkpoint_manager import CheckpointManager

# Monitoring
from lnn.monitoring.topology_metrics import TopologyHealthMonitor, TopologyMetricsCalculator
from lnn.monitoring.gradient_flow import GradientFlowMonitor
from lnn.monitoring.mitosis_tracker import MitosisTracker
from lnn.monitoring.rcc_analyzer import LayerCouplingAnalyzer

# Utils
from lnn.utils.fisher import FisherImportanceEvaluator
from lnn.utils.visualization import LNNVisualizer
from lnn.utils.experiment_logger import ExperimentLogger, create_logger

__all__ = [
    # Version
    "__version__",
    # Modules
    "LifeLinear",
    "LifeConv2d", 
    "LifeBatchNorm2d",
    # Models
    "LifeResNet",
    "LifeResNetBlock",
    "LifeAdapter",
    "resnet18",
    "resnet34",
    # Training
    "EvolutionaryOptimizer",
    # Engine
    "AdaptiveEvolutionScheduler",
    "CheckpointManager",
    # Monitoring
    "TopologyHealthMonitor",
    "TopologyMetricsCalculator",
    "GradientFlowMonitor",
    "MitosisTracker",
    "LayerCouplingAnalyzer",
    # Utils
    "FisherImportanceEvaluator",
    "LNNVisualizer",
    "ExperimentLogger",
    "create_logger",
]
