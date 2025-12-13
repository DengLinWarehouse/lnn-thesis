# Quick Start Guide

Get up and running with LNN in 5 minutes!

## Installation

```bash
pip install torch  # if not already installed
pip install -e .   # install LNN from source
```

## Your First Sparse Model

### Step 1: Import LNN

```python
import torch
import torch.nn as nn
from lnn import LifeLinear, EvolutionaryOptimizer
```

### Step 2: Create a Model

Replace `nn.Linear` with `LifeLinear`:

```python
class SparseMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1 = LifeLinear(784, 256)
        self.relu = nn.ReLU()
        self.layer2 = LifeLinear(256, 10)
    
    def forward(self, x):
        x = x.flatten(1)
        x = self.relu(self.layer1(x))
        return self.layer2(x)

model = SparseMLP()
```

### Step 3: Set Up Optimizer

Wrap your optimizer with `EvolutionaryOptimizer`:

```python
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
evo = EvolutionaryOptimizer(optimizer, model)

# IMPORTANT: Define layer dependencies
evo.chain_layers(model.layer1, model.layer2)
```

### Step 4: Train with Pruning

```python
for epoch in range(100):
    # Normal training loop
    for x, y in dataloader:
        evo.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        evo.step()
    
    # Prune every 10 epochs
    if epoch % 10 == 0 and epoch > 20:
        evo.attach_hooks()
        # Run one more epoch to collect Fisher scores
        # ...
        stats = evo.prune_global(prune_ratio=0.1)
        print(f"Pruned {stats['total_pruned']} neurons")
        evo.detach_hooks()
```

## What's Next?

- [Core Concepts](../concepts/overview.md) - Understand how LNN works
- [API Reference](../api_reference/modules.md) - Detailed API documentation
- [Examples](../../examples/) - More complete examples
