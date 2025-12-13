# Training ResNet with Dynamic Sparsity

This tutorial demonstrates how to train a ResNet model on CIFAR-10 using LNN's dynamic physical sparsity features.

---

## Prerequisites

```bash
pip install lnn torch torchvision tqdm
```

---

## 1. Understanding LifeResNet Architecture

### 1.1 Key Components

```python
from lnn.models import LifeResNet, LifeResNetBlock, LifeAdapter
```

| Component | Description |
|-----------|-------------|
| `LifeConv2d` | Dynamic sparse convolution |
| `LifeBatchNorm2d` | BatchNorm that syncs with conv pruning |
| `LifeAdapter` | Mandatory 1x1 projection for skip connections |
| `LifeResNetBlock` | Complete residual block with adapter |
| `LifeResNet` | Full ResNet-18/34 implementation |

### 1.2 Mandatory Adapter Pattern

Unlike standard ResNet where shortcut projections are optional, LNN always uses an adapter:

```
Input -> [Conv1-BN-ReLU] -> [Conv2-BN] -> (+) -> ReLU -> Output
          |                               ^
          |__________[Adapter]____________|
```

This ensures the skip connection can adapt when the main branch changes dimensions.

---

## 2. Basic Training Setup

### 2.1 Create Model

```python
from lnn import LifeResNet, EvolutionaryOptimizer
import torch
import torch.nn as nn
import torch.optim as optim

# Create LifeResNet-18 for CIFAR-10
model = LifeResNet(
    num_classes=10,
    depth=18,
    in_channels=3,
    base_channels=64
).cuda()

print(model.get_architecture_summary())
```

### 2.2 Setup Optimizer

```python
# Standard SGD with momentum
optimizer = optim.SGD(
    model.parameters(),
    lr=0.1,
    momentum=0.9,
    weight_decay=5e-4
)

# Learning rate scheduler
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=200)

# Loss function
criterion = nn.CrossEntropyLoss()
```

### 2.3 Create Evolutionary Wrapper

```python
evo = EvolutionaryOptimizer(optimizer, model)

# CRITICAL: Build dependency chain for cascade sync
model.build_chain(evo)

# Attach Fisher importance hooks
evo.attach_hooks()
```

---

## 3. Training Loop with Surgery

### 3.1 Configuration

```python
CONFIG = {
    'epochs': 200,
    'warmup_epochs': 5,      # No surgery
    'cooldown_epochs': 20,   # No surgery
    'surgery_interval': 200, # Steps between surgeries
    'prune_rate': 0.1,       # 10% pruning
    'grow_rate': 0.05,       # 5% growth
    'max_neurons': 512,      # Cap per layer
}
```

### 3.2 Training Step

```python
def train_epoch(epoch, model, evo, loader, criterion, optimizer, config):
    model.train()
    
    is_warmup = epoch < config['warmup_epochs']
    is_cooldown = epoch >= (config['epochs'] - config['cooldown_epochs'])
    
    for i, (inputs, targets) in enumerate(loader):
        inputs, targets = inputs.cuda(), targets.cuda()
        
        # Forward & backward
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        
        # Surgery decision
        is_surgery_time = (
            not is_warmup and
            not is_cooldown and
            i > 0 and
            i % config['surgery_interval'] == 0
        )
        
        if is_surgery_time:
            # Prune low-importance neurons
            prune_stats = evo.prune_global(prune_ratio=config['prune_rate'])
            
            # Grow high-importance neurons (with cap)
            grow_stats = evo.grow_global(
                grow_ratio=config['grow_rate'],
                max_neurons=config['max_neurons']
            )
            
            print(f"[Surgery] Pruned {prune_stats['total_pruned']}, "
                  f"Grown {grow_stats['total_grown']}")
```

---

## 4. Dependency Chain Explained

### 4.1 Why It's Needed

When `Conv2` prunes output channels:
1. `Conv2` output dimension changes
2. `BN2` must sync (fewer channels)
3. `Adapter` must sync (same output channels as Conv2)
4. Next block's `Conv1` must sync input channels

### 4.2 How build_chain Works

```python
# Simplified view of what build_chain registers:

# Initial layer
evo.register_bn(model.conv1, model.bn1)

# For each block:
for block in model.layer1:
    # Input sync: previous layer -> block.conv1
    evo.chain_layers(prev_master, block.conv1)
    evo.chain_layers(prev_master, block.adapter.projection)
    
    # Internal sync
    evo.register_bn(block.conv1, block.bn1)
    evo.chain_layers(block.conv1, block.conv2)
    evo.register_bn(block.conv2, block.bn2)
    
    # Output sync: conv2 -> adapter (master-slave)
    evo.register_adapter(block.conv2, block.adapter)
    
    prev_master = block.conv2

# Final transition
evo.chain_layers(prev_master, model.fc)
```

---

## 5. Monitoring Training Health

### 5.1 Topology Health Score

```python
from lnn import TopologyMetricsCalculator, GradientFlowMonitor

# Setup monitors
life_layers = model.get_life_layers()
metrics = TopologyMetricsCalculator(life_layers, enable_multiscale=True)
grad_monitor = GradientFlowMonitor(model)

# During training
grad_monitor.compute_gradient_flow()
metrics.update_multiscale_fisher()

# Compute THS
min_grad_flow = grad_monitor.get_min_gradient_flow()
ths = metrics.compute_topology_health_score(min_grad_flow)
print(f"THS: {ths:.4f}")
```

### 5.2 Parameter Evolution

```python
def log_epoch_stats(epoch, model, initial_params):
    current_params = sum(p.numel() for p in model.parameters())
    compression = initial_params / current_params
    
    print(f"Epoch {epoch}: "
          f"Params = {current_params:,} "
          f"(Compression: {compression:.2f}x)")
```

---

## 6. Checkpoint Management

```python
from lnn import CheckpointManager

manager = CheckpointManager(
    save_dir='checkpoints/',
    checkpoint_interval=10,
    max_checkpoints=10,
    metrics_weights={
        'val_acc': 0.6,
        'param_efficiency': 0.2,
        'ths': 0.2
    }
)

# Save during training
metrics = {
    'val_acc': val_accuracy,
    'total_params': count_params(model),
    'ths': ths
}
manager.save(model, optimizer, epoch, metrics)

# After training: select best
best = manager.select_best_checkpoint('composite')
manager.export_best_model('best_model.pt')
```

---

## 7. Full Training Script

See `examples/cifar_resnet.py` for a complete, runnable training script.

```bash
cd LNN
python examples/cifar_resnet.py
```

---

## 8. Expected Results

### 8.1 CIFAR-10 with ResNet-18

| Metric | Standard ResNet | LifeResNet (after evolution) |
|--------|-----------------|------------------------------|
| Parameters | 11.2M | 4-6M |
| Test Accuracy | 95.2% | 94.5-95.5% |
| Training Time | 1x | 1.1-1.3x |

### 8.2 Parameter Evolution Curve

Typical training shows:
1. **Warmup**: Parameters stable
2. **Exploration**: Rapid pruning/growth, parameters decrease
3. **Convergence**: Gradual stabilization
4. **Fine-tuning**: Parameters fixed

---

## Tips and Troubleshooting

### Common Issues

| Issue | Cause | Solution |
|-------|-------|----------|
| NaN loss after surgery | Zero variance init | Check OptimizerPatcher |
| Dimension mismatch | Missing chain registration | Call `model.build_chain(evo)` |
| Very slow training | Too frequent surgery | Increase surgery_interval |
| Accuracy drops | Over-pruning | Lower prune_rate or add entropy gate |

### Best Practices

1. **Always use warmup**: 3-5 epochs without surgery
2. **Always use cooldown**: 10-20% of training for fine-tuning
3. **Monitor THS**: Should stay above 0.4
4. **Balance prune/grow**: Prune rate > grow rate prevents explosion
5. **Use max_neurons cap**: Prevents unbounded growth

---

## Next Steps

- [Mathematical Foundations](./mathematical_foundations.md)
- [Advanced Optimization](./advanced_optimization.md)
- [API Reference](../api_reference/)
