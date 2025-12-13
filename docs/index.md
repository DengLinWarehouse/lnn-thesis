# LNN Documentation

Welcome to the Life Neural Network documentation!

---

## Quick Links

### Getting Started
- [Installation Guide](getting_started/installation.md) - Setup and requirements
- [Quick Start](getting_started/quickstart.md) - 5-minute introduction
- [Integration Guide](getting_started/integration_guide.md) - The Three Laws of LNN

### Core Concepts
- [Architecture Overview](concepts/overview.md) - System architecture
- [Mathematical Foundations](concepts/mathematical_foundations.md) - Theory and formulas
- [Advanced Optimization](concepts/advanced_optimization.md) - Optimizer strategies
- [Glossary](concepts/glossary.md) - Terminology reference

### Tutorials
- [ResNet Training](tutorials/resnet_training.md) - Complete ResNet example
- [Experiments Guide](tutorials/experiments_guide.md) - Running experiments

### API Reference
- [API Index](api_reference/index.md) - Complete API documentation
- [Modules](api_reference/modules.md) - Layer definitions
- [Training](api_reference/training.md) - EvolutionaryOptimizer
- [Engine](api_reference/engine.md) - Schedulers and checkpoints
- [Monitoring](api_reference/monitoring.md) - Health metrics

---

## What is LNN?

LNN is a PyTorch framework for **dynamic physical sparsity**. Unlike traditional pruning methods that use masks, LNN physically removes neurons by reshaping weight tensors, achieving real memory savings.

```
Traditional Pruning:  Weight[100, 100] + Mask → Still uses memory for 10,000 weights
LNN Physical Pruning: Weight[100, 100] → Weight[70, 80] → Only 5,600 weights in memory!
```

## Key Features

| Feature | Description |
|---------|-------------|
| **Physical Pruning** | Actually removes neurons by reshaping tensors |
| **State Migration** | Seamlessly handles optimizer momentum/variance |
| **Fisher Scoring** | Intelligent importance-based pruning |
| **Mitosis** | Neuron regrowth with symmetric perturbation |
| **Cascade Sync** | Multi-layer dependency handling |
| **ResNet Support** | ResNet-18/34 with mandatory adapter |
| **Health Monitoring** | THS, DHI, gradient flow analysis |

## Quick Start

```python
from lnn import LifeLinear, LifeResNet, EvolutionaryOptimizer

# Create model with dynamic sparse layers
model = LifeResNet(num_classes=10, depth=18)

# Wrap optimizer for automatic state migration
optimizer = torch.optim.Adam(model.parameters())
evo = EvolutionaryOptimizer(optimizer, model)

# Build dependency chain (required for ResNet)
model.build_chain(evo)

# Training with periodic surgery
evo.attach_hooks()
for epoch in range(100):
    train_epoch(...)
    evo.prune_global(prune_ratio=0.1)  # Physical pruning
```

## Documentation Structure

```
docs/
├── getting_started/
│   ├── installation.md           # Setup guide
│   ├── quickstart.md             # 5-minute intro
│   └── integration_guide.md      # Three Laws of LNN
├── concepts/
│   ├── overview.md               # Architecture
│   ├── mathematical_foundations.md # Theory
│   ├── advanced_optimization.md  # Strategies
│   └── glossary.md               # Terminology
├── tutorials/
│   ├── resnet_training.md        # ResNet guide
│   └── experiments_guide.md      # Experiment guide
├── api_reference/
│   ├── index.md                  # API overview
│   ├── modules.md                # Layer APIs
│   ├── training.md               # Training APIs
│   ├── engine.md                 # Engine APIs
│   └── monitoring.md             # Monitoring APIs
└── research/                     # Research notes
```

---

## Version

**Current version: 2.5.0**

See [CHANGELOG](../CHANGELOG.md) for version history.
