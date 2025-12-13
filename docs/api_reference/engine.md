# API Reference: Engine

Evolution scheduling and checkpoint management.

---

## AdaptiveEvolutionScheduler

Three-phase adaptive scheduler for dynamic sparse training.

```python
class AdaptiveEvolutionScheduler:
    """
    Adaptive scheduler with three training phases:
    
    1. **Exploration** (0-30%): High rates, aggressive topology search
    2. **Convergence** (30-80%): Cosine annealing, gradual stabilization
    3. **Fine-tuning** (80-100%): Entropy-gated minimal adjustments
    
    Args:
        total_epochs: Total training epochs
        base_prune_rate: Initial pruning rate (default: 0.1)
        base_grow_rate: Initial growth rate (default: 0.05)
        min_rate: Minimum rate after annealing (default: 0.01)
        warmup_epochs: No surgery period at start (default: 5)
        cooldown_epochs: No surgery period at end (default: 10)
        exploration_fraction: Fraction for exploration phase (default: 0.3)
        convergence_fraction: Fraction for convergence phase (default: 0.5)
        entropy_threshold: Entropy gate threshold (default: 0.5)
    
    Example:
        >>> scheduler = AdaptiveEvolutionScheduler(
        ...     total_epochs=100,
        ...     base_prune_rate=0.05,
        ...     base_grow_rate=0.04
        ... )
        >>> 
        >>> for epoch in range(100):
        ...     config = scheduler.get_rates(epoch, current_entropy)
        ...     if config['should_surgery']:
        ...         evo.prune_global(config['prune_rate'])
        ...         evo.grow_global(config['grow_rate'])
    """
```

### Methods

#### `get_rates(epoch, entropy=None)`

Get recommended rates for current epoch.

| Parameter | Type | Description |
|-----------|------|-------------|
| `epoch` | `int` | Current epoch number |
| `entropy` | `float` | Current Fisher entropy (optional) |

**Returns**: `dict` with keys:
- `prune_rate`: Recommended pruning rate
- `grow_rate`: Recommended growth rate
- `phase`: Current phase ('warmup', 'exploration', 'convergence', 'finetuning', 'cooldown')
- `should_surgery`: Whether surgery is allowed

```python
config = scheduler.get_rates(epoch=50, entropy=0.6)
print(f"Phase: {config['phase']}")
print(f"Prune rate: {config['prune_rate']:.4f}")
print(f"Grow rate: {config['grow_rate']:.4f}")
print(f"Should surgery: {config['should_surgery']}")
```

### Phase Behavior

| Phase | Prune Rate | Grow Rate | Surgery |
|-------|------------|-----------|---------|
| Warmup | 0 | 0 | No |
| Exploration | base_rate | base_rate | Yes |
| Convergence | base → min (cosine) | base → min (cosine) | Yes |
| Fine-tuning | Entropy-gated | Entropy-gated | Conditional |
| Cooldown | 0 | 0 | No |

---

## CheckpointManager

Multi-objective checkpoint management.

```python
class CheckpointManager:
    """
    Manages model checkpoints with multi-objective selection.
    
    Features:
        - Periodic checkpoint saving
        - Multi-dimensional metric tracking
        - Composite scoring for model selection
        - Automatic cleanup of old checkpoints
    
    Args:
        save_dir: Directory for checkpoints
        checkpoint_interval: Save every N epochs (default: 5)
        max_checkpoints: Maximum checkpoints to keep (default: 20)
        metrics_weights: Dict of metric weights for composite score
            Default: {'val_acc': 0.6, 'param_efficiency': 0.2, 'ths': 0.2}
    
    Example:
        >>> manager = CheckpointManager(
        ...     save_dir='checkpoints/',
        ...     checkpoint_interval=5
        ... )
        >>> 
        >>> # During training
        >>> metrics = {
        ...     'val_acc': 0.95,
        ...     'total_params': 5000000,
        ...     'ths': 0.65
        ... }
        >>> manager.save(model, optimizer, epoch, metrics)
        >>> 
        >>> # After training
        >>> best = manager.select_best_checkpoint('composite')
        >>> manager.export_best_model('best_model.pt')
    """
```

### Methods

#### `save(model, optimizer, epoch, metrics, life_layers=None)`

Save checkpoint if interval is met.

**Returns**: Filepath if saved, None otherwise

#### `save_checkpoint(epoch, model, optimizer, metrics, extra_state=None)`

Force save a checkpoint.

**Returns**: Filepath string

#### `select_best_checkpoint(criterion='composite', top_k=1)`

Select best checkpoint(s) by criterion.

| Criterion | Description |
|-----------|-------------|
| `'composite'` | Weighted combination of all metrics |
| `'val_acc'` | Highest validation accuracy |
| `'param_efficiency'` | Highest parameter efficiency |
| `'ths'` | Highest topology health score |

**Returns**: List of checkpoint metadata dicts

```python
best_ckpts = manager.select_best_checkpoint('composite', top_k=3)
for ckpt in best_ckpts:
    print(f"Epoch {ckpt['epoch']}: score={ckpt['composite_score']:.4f}")
```

#### `load_checkpoint(checkpoint_path, model, optimizer=None)`

Load a checkpoint.

**Returns**: Checkpoint data dict

#### `export_best_model(output_path, criterion='composite')`

Export best model to separate file.

**Returns**: Output path string

#### `print_report()`

Print checkpoint management summary.

---

## See Also

- [Training API](training.md) - EvolutionaryOptimizer
- [Monitoring API](monitoring.md) - Health metrics
- [Tutorials](../tutorials/) - Usage examples
