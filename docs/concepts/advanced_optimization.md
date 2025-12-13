# Advanced Optimization Strategies

This document covers advanced optimization strategies for training dynamic sparse networks with LNN, including optimizer state migration, healing phases, and multi-scale Fisher tracking.

---

## 1. Optimizer State Migration Policy

### 1.1 Why State Migration Matters

In dynamic networks, changing parameter shapes without proper optimizer state handling leads to:

- **RuntimeError**: Shape mismatch between parameters and optimizer states
- **Training instability**: Sudden loss spikes or NaN values
- **Gradient explosion**: Especially with Adam when variance is improperly initialized

### 1.2 Momentum (exp_avg) Migration

| Operation | Strategy | Rationale |
|-----------|----------|-----------|
| **Pruning** | Slice to keep indices | Preserve accumulated gradient history |
| **Growth** | Initialize to 0 | New neurons have no gradient history |

```python
# Pruning momentum
momentum_new = momentum_old[keep_indices]

# Growth momentum
momentum_child = torch.zeros(n_new)
```

### 1.3 Variance (exp_avg_sq) Migration [CRITICAL]

| Operation | Strategy | Rationale |
|-----------|----------|-----------|
| **Pruning** | Slice to keep indices | Preserve learning rate calibration |
| **Growth** | Initialize to layer mean | Prevent gradient explosion |

**WARNING**: Never initialize variance to zero!

```python
# Pruning variance
variance_new = variance_old[keep_indices]

# Growth variance - CRITICAL
layer_mean_variance = variance_old.mean()
variance_child = torch.full((n_new,), layer_mean_variance)
```

**Mathematical Justification**:
- Adam step size ≈ η / √V
- If V ≈ 0, step size → ∞
- Mean variance gives "reasonable" initial learning rate

---

## 2. Healing Phase Strategy

### 2.1 Purpose

After each structural change (surgery), the loss landscape changes. A healing phase allows the optimizer to adapt to the new parameter space.

### 2.2 Configuration

| Parameter | Recommended Value | Description |
|-----------|-------------------|-------------|
| Duration | 100-500 steps | Depends on surgery magnitude |
| Learning Rate | 50% of current LR | Gradual recovery |
| Surgery | **Prohibited** | No pruning or growth |
| EDHI Evaluation | **Suspended** | Allow free exploration |

### 2.3 Implementation

```python
class HealingPhaseController:
    def __init__(self, duration=200):
        self.duration = duration
        self.healing_until = 0
    
    def trigger_healing(self, current_step):
        self.healing_until = current_step + self.duration
    
    def is_healing(self, current_step):
        return current_step < self.healing_until
    
    def get_lr_multiplier(self, current_step):
        if not self.is_healing(current_step):
            return 1.0
        # Linear warmup from 0.5 to 1.0
        progress = (current_step - (self.healing_until - self.duration)) / self.duration
        return 0.5 + 0.5 * progress
```

---

## 3. Multi-Scale Fisher Tracking

### 3.1 Motivation

Single-scale Fisher scores are noisy. Multi-scale tracking provides:
- **Short-term**: Recent importance trends (β = 0.9)
- **Long-term**: Stable importance estimates (β = 0.999)
- **Variance**: Stability indicator for pruning decisions

### 3.2 Update Formulas

```python
# Short-term EMA (reactive)
F_short = β_short * F_short + (1 - β_short) * F_current

# Long-term EMA (stable)
F_long = β_long * F_long + (1 - β_long) * F_current

# Second moment for variance
M2 += (F_current - F_long) ** 2
```

### 3.3 Dual-Gated Pruning

Only prune neurons that are consistently unimportant:

```python
def should_prune(neuron_idx, threshold_short=0.01, threshold_long=0.01):
    # Both short-term AND long-term must be low
    return (
        F_short[neuron_idx] < threshold_short and
        F_long[neuron_idx] < threshold_long
    )
```

This prevents pruning neurons that are:
- Temporarily inactive (burst activation patterns)
- Recently pruned neighbors (cascading effects)

---

## 4. Differentiation Failure Blacklist

### 4.1 Detection Criteria

A neuron pair is marked as "failed differentiation" if:
1. Tracking duration exceeded (200+ steps after mitosis)
2. Average EDHI < threshold (default: 0.4)
3. Not in warmup protection period

### 4.2 Blacklist Management

```python
class DifferentiationBlacklist:
    def __init__(self):
        self.blacklisted = set()  # (layer_idx, neuron_idx)
    
    def add_failed_pair(self, layer_idx, parent_idx, child_idx):
        # Both parent and child are blacklisted
        self.blacklisted.add((layer_idx, parent_idx))
        self.blacklisted.add((layer_idx, child_idx))
    
    def get_pruning_priority_boost(self, layer_idx, neuron_idx):
        # Blacklisted neurons get priority in pruning
        return 10.0 if (layer_idx, neuron_idx) in self.blacklisted else 1.0
```

### 4.3 Rationale

Failed differentiations indicate:
- The feature space at that location is saturated
- More capacity there is wasteful
- Both neurons should be pruned (not just one)

---

## 5. Entropy-Based Surgery Gating

### 5.1 Fisher Entropy Gate

Prevent over-pruning by monitoring importance distribution:

```python
def entropy_gate(fisher_entropy, max_entropy, threshold=0.3):
    """
    Block surgery if network is already very sparse
    (low entropy = few important neurons)
    """
    normalized_entropy = fisher_entropy / max_entropy
    return normalized_entropy > threshold
```

### 5.2 Layer Entropy Balance

Ensure all layers contribute meaningfully:

```python
def layer_entropy_gate(layer_entropy, num_layers, threshold=0.5):
    """
    Block surgery if layer importance is imbalanced
    """
    max_layer_entropy = np.log(num_layers)
    normalized = layer_entropy / max_layer_entropy
    return normalized > threshold
```

---

## 6. Adaptive Rate Scheduling

### 6.1 Cosine Annealing

```python
def cosine_rate(epoch, total_epochs, base_rate, min_rate=0.0):
    """Cosine decay from base_rate to min_rate"""
    progress = epoch / total_epochs
    return min_rate + 0.5 * (base_rate - min_rate) * (1 + np.cos(np.pi * progress))
```

### 6.2 Phase-Aware Rates

| Phase | Prune Rate | Grow Rate | Frequency |
|-------|------------|-----------|-----------|
| Exploration | 15% | 10% | Every 100 steps |
| Convergence | 10% → 3% | 5% → 1% | Every 200 steps |
| Fine-tuning | 0% | 0% | None |

### 6.3 Entropy-Adjusted Rates

```python
def adjusted_prune_rate(base_rate, entropy_ratio):
    """
    Higher entropy = more headroom for pruning
    Lower entropy = be more conservative
    """
    # Scale rate by entropy ratio (0 to 1)
    return base_rate * entropy_ratio
```

---

## 7. Best Practices Summary

### 7.1 Do's

✅ Always migrate optimizer states during surgery  
✅ Use mean variance for growth, never zero  
✅ Enforce healing phase after surgery  
✅ Use multi-scale Fisher for stable pruning  
✅ Monitor THS throughout training  
✅ Start with warmup phase (no surgery)

### 7.2 Don'ts

❌ Initialize new variance to zero (gradient explosion)  
❌ Inherit parent momentum for children (ghost gradients)  
❌ Prune during healing phase  
❌ Ignore differentiation failures  
❌ Apply surgery in final fine-tuning phase

---

## References

- LNN Core Algorithm Specification v2.5
- LNN Architecture Whitepaper
- PyTorch Adam Implementation
