# API Reference: Training

Training utilities for dynamic sparse network evolution.

---

## EvolutionaryOptimizer

Central controller for dynamic sparse training.

```python
class EvolutionaryOptimizer:
    """
    Evolutionary optimizer wrapper for coordinating pruning/growth.
    
    Manages:
        - Global pruning decisions based on Fisher importance
        - Global growth via mitosis (neuron splitting)
        - Layer dependency chains for cascade synchronization
        - Optimizer state migration during surgery
    
    Args:
        optimizer: PyTorch optimizer (Adam, SGD, etc.)
        model: Model containing Life layers
        fisher_beta: EMA decay for Fisher scores (default: 0.99)
    
    Example:
        >>> optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        >>> evo = EvolutionaryOptimizer(optimizer, model)
        >>> 
        >>> # Register dependencies
        >>> evo.chain_layers(model.layer1, model.layer2)
        >>> evo.attach_hooks()
        >>> 
        >>> # Training loop
        >>> for epoch in range(100):
        ...     for batch in dataloader:
        ...         evo.zero_grad()
        ...         output = model(batch)
        ...         loss.backward()
        ...         evo.step()
        ...     
        ...     # End-of-epoch surgery
        ...     evo.prune_global(prune_ratio=0.1)
    """
```

### Methods

#### `chain_layers(prev_layer, next_layer)`

Register sequential dependency between layers.

```python
evo.chain_layers(model.conv1, model.conv2)
```

**Effect**: When prev_layer prunes outputs, next_layer automatically prunes corresponding inputs.

#### `register_bn(layer, bn)`

Register BatchNorm dependency.

```python
evo.register_bn(model.conv1, model.bn1)
```

#### `register_adapter(layer, adapter)`

Register adapter for residual connections.

```python
evo.register_adapter(block.conv2, block.adapter)
```

**Note**: The layer (conv2) is MASTER, adapter is SLAVE.

#### `attach_hooks()`

Attach Fisher importance hooks to all Life layers.

```python
evo.attach_hooks()
# Now Fisher scores will be accumulated during backward passes
```

#### `detach_hooks()`

Remove Fisher importance hooks.

```python
evo.detach_hooks()
```

#### `prune_global(prune_ratio)`

Globally prune neurons based on Fisher importance.

| Parameter | Type | Description |
|-----------|------|-------------|
| `prune_ratio` | `float` | Fraction of neurons to prune (0.0-1.0) |

**Returns**: `dict` with keys:
- `total_pruned`: Total neurons pruned
- `per_layer`: Dict mapping layer names to pruned counts

```python
stats = evo.prune_global(prune_ratio=0.1)
print(f"Pruned {stats['total_pruned']} neurons")
```

#### `grow_global(grow_ratio, max_neurons=None)`

Globally grow neurons via mitosis.

| Parameter | Type | Description |
|-----------|------|-------------|
| `grow_ratio` | `float` | Fraction of neurons to grow |
| `max_neurons` | `int` | Maximum neurons per layer (optional) |

**Returns**: `dict` with keys:
- `total_grown`: Total neurons grown
- `per_layer`: Dict mapping layer names to grown counts

```python
stats = evo.grow_global(grow_ratio=0.05, max_neurons=512)
print(f"Grew {stats['total_grown']} neurons")
```

#### `set_mitosis_tracker(tracker)`

Bind a MitosisTracker for differentiation monitoring.

```python
from lnn import MitosisTracker
tracker = MitosisTracker()
evo.set_mitosis_tracker(tracker)
```

#### `zero_grad()`

Zero gradients (delegates to wrapped optimizer).

#### `step()`

Perform optimization step (delegates to wrapped optimizer).

### Properties

- `optimizer`: The wrapped PyTorch optimizer
- `life_layers`: List of registered Life layers
- `evaluators`: Dict mapping layers to FisherImportanceEvaluators

---

## FisherImportanceEvaluator

Computes neuron importance scores using Fisher Information.

```python
class FisherImportanceEvaluator:
    """
    Fisher Information-based importance scoring.
    
    Computes importance as: I_i ≈ E[(g_i * z_i)²]
    where g_i is the gradient and z_i is the activation.
    
    Args:
        beta: EMA decay factor (default: 0.99)
    
    Example:
        >>> evaluator = FisherImportanceEvaluator(beta=0.99)
        >>> evaluator.attach(layer)
        >>> 
        >>> # After backward pass
        >>> scores = evaluator.get_score()
        >>> print(f"Importance scores: {scores.shape}")
    """
```

### Methods

#### `attach(layer)`

Attach hooks to a layer.

#### `detach()`

Remove hooks from the layer.

#### `get_score()`

Get current Fisher importance scores.

**Returns**: `torch.Tensor` of shape (out_features,)

#### `reset()`

Reset accumulated scores.

---

## OptimizerPatcher

Low-level utility for optimizer state migration.

```python
class OptimizerPatcher:
    """
    Handles optimizer state migration during parameter resizing.
    
    Critical for Adam optimizer:
        - Momentum (exp_avg): Reset to 0 for new neurons
        - Variance (exp_avg_sq): Inherit layer mean (NEVER zero!)
    
    Example:
        >>> # During pruning
        >>> OptimizerPatcher.patch_optimizer(
        ...     optimizer, old_param, new_param,
        ...     dim=0, keep_indices=keep_indices
        ... )
        >>> 
        >>> # During growth
        >>> OptimizerPatcher.patch_optimizer_growth(
        ...     optimizer, old_param, new_param,
        ...     dim=0, n_new=10
        ... )
    """
```

### Static Methods

#### `patch_optimizer(optimizer, old_param, new_param, dim, keep_indices)`

Migrate optimizer state after pruning.

#### `patch_optimizer_growth(optimizer, old_param, new_param, dim, n_new)`

Migrate optimizer state after growth.

**Warning**: For Adam, new variance is set to layer mean, NOT zero!

---

## See Also

- [Modules API](modules.md) - Layer definitions
- [Engine API](engine.md) - Schedulers
- [Integration Guide](../getting_started/integration_guide.md) - Usage patterns
