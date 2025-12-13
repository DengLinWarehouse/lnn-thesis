# API Reference

Complete API documentation for LNN (Life Neural Network).

---

## Quick Import Reference

```python
# Core modules
from lnn import LifeLinear, LifeConv2d, LifeBatchNorm2d

# Models
from lnn import LifeResNet, LifeResNetBlock, LifeAdapter
from lnn import resnet18, resnet34

# Training
from lnn import EvolutionaryOptimizer

# Engine
from lnn import AdaptiveEvolutionScheduler, CheckpointManager

# Monitoring
from lnn import (
    TopologyHealthMonitor,
    TopologyMetricsCalculator,
    GradientFlowMonitor,
    MitosisTracker,
    LayerCouplingAnalyzer,
)

# Utils
from lnn import FisherImportanceEvaluator, LNNVisualizer
```

---

## API Sections

### [Modules](modules.md)

Core neural network layers with dynamic sparsity support.

- `LifeLinear` - Physically resizable linear layer
- `LifeConv2d` - Physically resizable convolution
- `LifeBatchNorm2d` - Dynamic channel batch normalization
- `LifeAdapter` - Residual connection adapter
- `LifeResNetBlock` - Complete residual block
- `LifeResNet` - ResNet-18/34 implementation

### [Training](training.md)

Training utilities for dynamic sparse networks.

- `EvolutionaryOptimizer` - Central evolution controller
- `FisherImportanceEvaluator` - Importance scoring
- `OptimizerPatcher` - State migration utility

### [Engine](engine.md)

Evolution scheduling and checkpoint management.

- `AdaptiveEvolutionScheduler` - Three-phase scheduler
- `CheckpointManager` - Multi-objective checkpointing

### [Monitoring](monitoring.md)

Training health monitoring and analysis.

- `TopologyMetricsCalculator` - Fisher entropy, THS
- `GradientFlowMonitor` - Gradient flow analysis
- `MitosisTracker` - Differentiation health tracking
- `LayerCouplingAnalyzer` - Layer coupling analysis

---

## Version

Current API version: **2.5.0**

See [CHANGELOG](../../CHANGELOG.md) for version history.
