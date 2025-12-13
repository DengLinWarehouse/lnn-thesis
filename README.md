# LNN - Life Neural Network

<div align="center">

**Dynamic Physical Sparsity Framework for PyTorch**

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 1.9+](https://img.shields.io/badge/pytorch-1.9+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

[English](#overview) | [中文](#概述)

</div>

---

## Overview

LNN (Life Neural Network) is a PyTorch framework that implements **true structural sparsity** through physical tensor manipulation. Unlike mask-based pruning methods that merely zero out weights while keeping memory allocated, LNN actually removes neurons and reshapes weight matrices, achieving **real memory savings** and **computational speedups**.

### Key Innovation

```
Traditional Pruning:  Weight[100, 100] + Mask[100, 100] → Still uses memory for 10,000 weights
LNN Physical Pruning: Weight[100, 100] → Weight[70, 80]  → Only 5,600 weights in memory!
```

### Features

- 🔥 **Physical Sparsity**: Actually removes neurons by reshaping tensors
- 🔄 **Automatic State Migration**: Seamlessly handles optimizer momentum/variance
- 📊 **Fisher Information Scoring**: Intelligent importance-based pruning
- 🧬 **Mitosis**: Neuron regrowth with symmetric perturbation
- 🔗 **Cascade Synchronization**: Multi-layer dependency handling
- 📈 **Adaptive Scheduling**: Three-phase evolution strategy
- 🏗️ **ResNet Support**: Full ResNet-18/34 with LifeAdapter pattern
- 📉 **Health Monitoring**: THS, DHI/EDHI, gradient flow analysis
- 📊 **Visualization**: Comprehensive training visualization toolkit

---

## 概述

LNN（生命神经网络）是一个 PyTorch 框架，通过**物理张量操作**实现**真正的结构化稀疏**。与仅仅将权重置零但保留内存分配的掩码剪枝方法不同，LNN 实际删除神经元并重塑权重矩阵，实现**真正的显存节省**和**计算加速**。

### 核心创新

传统剪枝方法使用掩码，权重矩阵形状不变，内存占用不变。LNN 直接改变权重矩阵的物理形状，从而实现真实的内存节省。

---

## Installation

### From Source (Recommended)

```bash
git clone https://github.com/yourusername/lnn.git
cd lnn
pip install -e .
```

### Dependencies

- Python >= 3.8
- PyTorch >= 1.9.0
- NumPy >= 1.19.0

For running examples:
```bash
pip install -e ".[examples]"
```

---

## Quick Start

### 5-Minute Tutorial

```python
import torch
import torch.nn as nn
from lnn import LifeLinear, EvolutionaryOptimizer

# 1. Create a model with LifeLinear layers
class SparseMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1 = LifeLinear(784, 256)
        self.relu = nn.ReLU()
        self.layer2 = LifeLinear(256, 10)
    
    def forward(self, x):
        return self.layer2(self.relu(self.layer1(x)))

model = SparseMLP()

# 2. Wrap optimizer for automatic state migration
optimizer = torch.optim.Adam(model.parameters())
evo_optimizer = EvolutionaryOptimizer(optimizer, model)

# 3. Set up layer dependencies (critical!)
evo_optimizer.chain_layers(model.layer1, model.layer2)

# 4. Training loop with periodic pruning
for epoch in range(100):
    # Normal training
    for x, y in dataloader:
        evo_optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        evo_optimizer.step()
    
    # Periodic surgery (e.g., every 5 epochs)
    if epoch % 5 == 0 and epoch > 10:
        evo_optimizer.attach_hooks()
        # ... train one epoch to collect Fisher scores ...
        stats = evo_optimizer.prune_global(prune_ratio=0.1)
        print(f"Pruned {stats['total_pruned']} neurons")
        evo_optimizer.detach_hooks()
```

---

## Core Concepts

### Physical Sparsity

LNN's key innovation is **physical** tensor manipulation:

```python
layer = LifeLinear(784, 256)  # Weight shape: [256, 784]

# After pruning 50 neurons
keep_indices = torch.tensor([0, 1, 3, 5, ...])  # 206 indices
layer.prune_out_dim(optimizer, keep_indices)

# Weight shape is now [206, 784] - actual memory reduction!
print(layer.weight.shape)  # torch.Size([206, 784])
```

### Optimizer State Migration

When layer shapes change, optimizer states (momentum, variance) must be synchronized:

```python
# LNN handles this automatically
layer.prune_out_dim(optimizer, keep_indices)
# Optimizer's exp_avg, exp_avg_sq are automatically sliced to match

layer.grow_out_dim(optimizer, n_new=10)
# Optimizer states are extended with proper initialization
```

### Fisher Information Scoring

Neurons are ranked by their importance using Fisher information:

```
Importance_i ≈ (activation_i × gradient_i)²
```

This approximates how sensitive the loss is to each neuron.

### Mitosis (Neuron Growth)

New neurons can be created by "splitting" existing high-importance neurons:

```python
# Select top-k important neurons as parents
parents = torch.topk(fisher_scores, k=10).indices

# Child = Parent + orthogonal_noise
# Parent = Parent - orthogonal_noise (symmetric perturbation)
layer.grow_out_dim(optimizer, n_new=10, strategy='mitosis', parent_indices=parents)
```

---

## 🎓 Learning Roadmap

```
🌱 Beginner (1-2 hours)
│
├── Read this README
├── Run examples/mnist_basic.py
└── Understand LifeLinear basics
│
🌿 Intermediate (3-5 hours)
│
├── Study docs/concepts/
├── Customize pruning ratios
└── Try your own model
│
🌳 Advanced (1-2 days)
│
├── Implement custom pruning criteria
├── Extend to new architectures
└── Contribute to the project
│
🔬 Research
│
├── Read the theory documentation
├── Reproduce paper experiments
└── Propose improvements
```

---

## Project Structure

```
LNN/
├── src/lnn/                    # Core package
│   ├── modules/                # LifeLinear, LifeConv2d, LifeBatchNorm2d
│   ├── models/                 # LifeResNet, LifeAdapter, LifeResNetBlock
│   ├── core/                   # OptimizerPatcher, low-level ops
│   ├── engine/                 # Evolution scheduler, CheckpointManager
│   ├── training/               # EvolutionaryOptimizer
│   ├── monitoring/             # THS, DHI, GradientFlow, RCC
│   └── utils/                  # Fisher evaluator, LNNVisualizer
├── examples/                   # Usage examples
│   ├── mnist_basic.py          # Basic MNIST example
│   ├── mnist_with_growth.py    # MNIST with mitosis
│   ├── scheduler_demo.py       # Scheduler usage
│   └── cifar_resnet.py         # LifeResNet on CIFAR-10
├── tests/                      # Test suite
├── docs/                       # Documentation
│   ├── getting_started/        # Installation & integration guide
│   ├── concepts/               # Theory & math foundations
│   ├── tutorials/              # Experiment guides
│   └── api_reference/          # Complete API docs
└── notebooks/                  # Jupyter tutorials
```

---

## API Reference

### Core Modules

| Class | Description |
|-------|-------------|
| `LifeLinear` | Sparse-capable fully connected layer |
| `LifeConv2d` | Sparse-capable 2D convolution |
| `LifeBatchNorm2d` | BatchNorm that syncs with sparse layers |

### Models

| Class | Description |
|-------|-------------|
| `LifeResNet` | Dynamic sparse ResNet-18/34 |
| `LifeResNetBlock` | Residual block with mandatory adapter |
| `LifeAdapter` | Skip connection dimension adapter |
| `resnet18()`, `resnet34()` | Factory functions |

### Training

| Class | Description |
|-------|-------------|
| `EvolutionaryOptimizer` | Coordinates pruning/growth across layers |
| `AdaptiveEvolutionScheduler` | Three-phase training schedule |
| `CheckpointManager` | Multi-objective checkpoint management |

### Monitoring

| Class | Description |
|-------|-------------|
| `TopologyMetricsCalculator` | Fisher entropy, THS computation |
| `GradientFlowMonitor` | Gradient flow health analysis |
| `MitosisTracker` | DHI/EDHI differentiation tracking |
| `LayerCouplingAnalyzer` | FSR/BSR/IO-Corr analysis |

### Utilities

| Class | Description |
|-------|-------------|
| `FisherImportanceEvaluator` | Neuron importance scoring |
| `LNNVisualizer` | Training visualization toolkit |
| `OptimizerPatcher` | Optimizer state migration |

Full API documentation: [docs/api_reference/](docs/api_reference/)

---

## Benchmarks

| Dataset | Model | Dense Acc | Sparse Acc | Compression | Memory Saved |
|---------|-------|-----------|------------|-------------|--------------|
| MNIST | LifeMLP | 98.2% | 97.9% | 3.5× | ~70% |
| CIFAR-10 | LifeResNet-18 | 93.5% | 92.8% | 2× | ~50% |

*Results may vary based on hyperparameters and hardware.*

Key advantage: **Real memory reduction** (not just masked weights)

---

## Contributing

We welcome contributions! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

### Development Setup

```bash
git clone https://github.com/yourusername/lnn.git
cd lnn
pip install -e ".[dev]"
pytest  # Run tests
```

---

## Citation

If you use LNN in your research, please cite:

```bibtex
@software{lnn2025,
  title={Life Neural Network: Dynamic Physical Sparsity with Optimizer State Migration},
  author={LNN Authors},
  year={2025},
  version={2.5.0},
  url={https://github.com/yourusername/lnn}
}
```

---

## License

MIT License - see [LICENSE](LICENSE) for details.

---

## Acknowledgments

This project draws inspiration from:
- Lottery Ticket Hypothesis
- Neural Architecture Search
- Biological neural plasticity

---

<div align="center">

**Built with ❤️ for the deep learning community**

</div>
