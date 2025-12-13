# Integration Guide: The Three Laws of LNN

This guide explains how to integrate LNN into your custom models. Following these **Three Laws** is essential for successful dynamic sparse training.

> **Quick Summary:**
> 1. **Atomic Replacement**: Replace standard layers with Life layers
> 2. **Dependency Registration**: Register all layer dependencies
> 3. **Healing Phase Control**: Allow recovery time after surgery

---

## Overview

Converting a standard PyTorch model to LNN requires three steps:

```python
# Step 1: Replace layers (nn.Linear → LifeLinear)
# Step 2: Wrap optimizer and register dependencies
# Step 3: Add surgery logic with healing phase control
```

**Violating any of these laws will cause training failure!**

---

## Law 1: Atomic Replacement

Replace all trainable layers with their Life counterparts.

| PyTorch | LNN | Notes |
|---------|-----|-------|
| `nn.Linear` | `LifeLinear` | Fully compatible |
| `nn.Conv2d` | `LifeConv2d` | Fully compatible |
| `nn.BatchNorm2d` | `LifeBatchNorm2d` | **Must replace** for channel sync |

### Example: VGG Block

```python
# Before
class VGGBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.bn = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU()

# After
from lnn import LifeConv2d, LifeBatchNorm2d

class LifeVGGBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = LifeConv2d(in_ch, out_ch, 3, padding=1)  # Replaced
        self.bn = LifeBatchNorm2d(out_ch)                     # Replaced
        self.relu = nn.ReLU()
```

---

## Law 2: Dependency Registration

LNN does **not** automatically infer layer relationships. You must manually register dependencies to ensure cascade synchronization during surgery.

### 2.1 Simple Chain (A → B)

When Layer A's output feeds directly into Layer B:

```python
wrapper.chain_layers(layer_A, layer_B)
```

**Effect**: When Layer A prunes output neurons, Layer B automatically prunes corresponding input weights.

### 2.2 BatchNorm Dependency

BatchNorm channels must match the preceding convolution:

```python
wrapper.register_bn(conv_layer, bn_layer)
```

### 2.3 Residual Connections (Critical!)

For `y = x + F(x)` structures, if F(x) changes dimensions, how do we maintain compatibility with x?

**Solution: Mandatory Adapter Pattern**

```python
from lnn import LifeAdapter

class LifeResNetBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = LifeConv2d(in_ch, out_ch, 3, stride=stride, padding=1)
        self.bn1 = LifeBatchNorm2d(out_ch)
        self.conv2 = LifeConv2d(out_ch, out_ch, 3, padding=1)
        self.bn2 = LifeBatchNorm2d(out_ch)
        
        # Mandatory adapter for skip connection
        self.adapter = LifeAdapter(in_ch, out_ch, stride=stride)
    
    def forward(self, x):
        identity = self.adapter(x)  # Adapts dimensions
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = F.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        
        return F.relu(identity + out)
```

Register the adapter dependency:

```python
# Conv2 is MASTER, Adapter is SLAVE
wrapper.register_adapter(block.conv2, block.adapter)
```

### 2.4 Complete Example: ResNet Chain

```python
def build_chain(model, wrapper):
    """Build complete dependency chain for ResNet."""
    
    # 1. Initial conv → BN
    wrapper.register_bn(model.conv1, model.bn1)
    
    current_master = model.conv1
    
    # 2. Process each stage
    for stage in [model.layer1, model.layer2, model.layer3, model.layer4]:
        for block in stage:
            # Link previous layer → block.conv1
            wrapper.chain_layers(current_master, block.conv1)
            
            # Link previous layer → adapter input
            wrapper.chain_layers(current_master, block.adapter.projection)
            
            # Block internal dependencies
            wrapper.register_bn(block.conv1, block.bn1)
            wrapper.chain_layers(block.conv1, block.conv2)
            wrapper.register_bn(block.conv2, block.bn2)
            
            # Adapter sync (conv2 is master)
            wrapper.register_adapter(block.conv2, block.adapter)
            
            current_master = block.conv2
    
    # 3. Final classifier
    wrapper.chain_layers(current_master, model.fc)
```

---

## Law 3: Healing Phase Control

**Never perform surgery immediately after the previous surgery!**

The optimizer needs time to adapt to the new parameter space.

### Recommended Configuration

| Parameter | Recommended Value | Description |
|-----------|-------------------|-------------|
| `HEALING_STEPS` | 100-500 | Steps before next surgery |
| LR during healing | 50% of normal | Optional: gradual warmup |
| EDHI evaluation | Suspended | Allow free exploration |

### Implementation

```python
steps_since_surgery = 0
HEALING_STEPS = 200

for epoch in range(total_epochs):
    for batch_idx, (inputs, targets) in enumerate(dataloader):
        # ... Forward / Backward / Step ...
        steps_since_surgery += 1
        
        # Surgery conditions
        is_epoch_end = (batch_idx == len(dataloader) - 1)
        is_healed = (steps_since_surgery >= HEALING_STEPS)
        is_not_warmup = (epoch >= WARMUP_EPOCHS)
        is_not_cooldown = (epoch < total_epochs - COOLDOWN_EPOCHS)
        
        if is_epoch_end and is_healed and is_not_warmup and is_not_cooldown:
            stats = wrapper.prune_global(prune_ratio=0.1)
            
            if stats['total_pruned'] > 0:
                steps_since_surgery = 0  # Reset counter
                print(f"Surgery done. Entering {HEALING_STEPS}-step healing phase.")
```

---

## Complete Integration Checklist

Before training, verify:

- [ ] All `nn.Linear` → `LifeLinear`
- [ ] All `nn.Conv2d` → `LifeConv2d`
- [ ] All `nn.BatchNorm2d` → `LifeBatchNorm2d`
- [ ] Created `EvolutionaryOptimizer` wrapper
- [ ] Called `chain_layers()` for all sequential dependencies
- [ ] Called `register_bn()` for all Conv-BN pairs
- [ ] Created `LifeAdapter` for residual connections
- [ ] Called `register_adapter()` for all adapter dependencies
- [ ] Implemented `HEALING_STEPS` control in training loop
- [ ] (Optional) Integrated `MitosisTracker`
- [ ] (Optional) Integrated `AdaptiveEvolutionScheduler`

---

## Quick Debugging

| Symptom | Cause | Solution |
|---------|-------|----------|
| `RuntimeError: size mismatch` | Missing dependency | Check `chain_layers` / `register_bn` |
| Loss = NaN | Adam variance = 0 | Verify OptimizerPatcher version |
| Accuracy drops sharply | Over-aggressive surgery | Reduce `prune_rate`, increase `HEALING_STEPS` |
| No pruning happening | In warmup/cooldown | Check scheduler phase |

---

## Next Steps

- [ResNet Training Tutorial](../tutorials/resnet_training.md) - Complete training example
- [Advanced Optimization](../concepts/advanced_optimization.md) - Optimizer strategies
- [API Reference](../api_reference/modules.md) - Detailed API documentation
