# API Reference: Monitoring

Training monitoring and topology health analysis.

---

## TopologyMetricsCalculator

Comprehensive topology health metrics.

```python
class TopologyMetricsCalculator:
    """
    Computes topology health metrics for dynamic sparse networks.
    
    Metrics:
        - Fisher Entropy: Neuron importance distribution balance
        - Layer Entropy: Layer-level contribution balance
        - THS (Topology Health Score): Composite health metric
        - Multi-scale Fisher: Short/long-term importance trends
    
    Args:
        life_layers: List of Life layers to monitor
        enable_multiscale: Enable multi-timescale Fisher (default: False)
        beta_short: Short-term EMA decay (default: 0.9)
        beta_long: Long-term EMA decay (default: 0.999)
    
    Example:
        >>> layers = model.get_life_layers()
        >>> metrics = TopologyMetricsCalculator(layers, enable_multiscale=True)
        >>> 
        >>> # During training
        >>> metrics.update_multiscale_fisher()
        >>> entropy = metrics.compute_fisher_entropy()
        >>> ths = metrics.compute_topology_health_score(min_gradient_flow)
    """
```

### Methods

#### `compute_fisher_entropy()`

Compute neuron-level Fisher entropy.

**Returns**: `float` in [0, log(N)]

```python
entropy = metrics.compute_fisher_entropy()
# High entropy (>0.8): Many redundant neurons
# Low entropy (<0.3): Network too sparse
# Optimal: 0.4-0.7
```

#### `compute_layer_entropy()`

Compute layer-level Fisher entropy.

**Returns**: `float` in [0, log(L)]

#### `compute_topology_health_score(min_gradient_flow, w1=0.5, w2=0.3, w3=0.2)`

Compute THS (Topology Health Score).

| Parameter | Type | Description |
|-----------|------|-------------|
| `min_gradient_flow` | `float` | Minimum gradient flow strength |
| `w1` | `float` | Weight for Fisher entropy |
| `w2` | `float` | Weight for layer entropy |
| `w3` | `float` | Weight for gradient flow |

**Returns**: `float` in [0, 1]

```python
ths = metrics.compute_topology_health_score(
    min_gradient_flow=grad_monitor.get_min_gradient_flow()
)
# THS > 0.5: Healthy
# THS < 0.4: Needs attention
```

#### `update_multiscale_fisher()`

Update multi-timescale Fisher statistics.

#### `should_prune_neuron_multiscale(layer, neuron_idx, threshold_short, threshold_long)`

Dual-gated pruning decision.

**Returns**: `bool` - True if neuron should be pruned

---

## GradientFlowMonitor

Gradient flow analysis and anomaly detection.

```python
class GradientFlowMonitor:
    """
    Monitors gradient flow for training stability.
    
    Features:
        - Per-parameter gradient norm tracking
        - EMA-smoothed statistics
        - Vanishing/exploding gradient detection
        - Visualization support
    
    Args:
        model: Model or list of modules to monitor
        gradient_vanish_threshold: Vanishing threshold (default: 1e-6)
        gradient_explode_threshold: Exploding threshold (default: 100.0)
        ema_beta: EMA decay factor (default: 0.95)
    
    Example:
        >>> monitor = GradientFlowMonitor(model)
        >>> 
        >>> # After backward pass
        >>> loss.backward()
        >>> grad_flow = monitor.compute_gradient_flow()
        >>> 
        >>> # Check health
        >>> summary = monitor.get_summary()
        >>> if summary['vanishing_layers'] > 0:
        ...     print("Warning: Vanishing gradients!")
    """
```

### Methods

#### `compute_gradient_flow()`

Compute current gradient norms.

**Returns**: `dict` mapping parameter names to gradient norms

#### `get_min_gradient_flow(use_ema=True)`

Get minimum gradient flow (for THS calculation).

**Returns**: `float`

#### `get_avg_gradient_flow(use_ema=True)`

Get average gradient flow.

**Returns**: `float`

#### `detect_gradient_anomalies()`

Detect vanishing/exploding gradients.

**Returns**: `dict` with keys:
- `vanishing`: List of parameter names
- `exploding`: List of parameter names

#### `get_summary()`

Get comprehensive summary.

**Returns**: `dict` with health statistics

#### `plot_gradient_flow(figsize, save_path)`

Visualize gradient flow evolution.

#### `print_report()`

Print formatted health report.

---

## MitosisTracker

Neuron differentiation health tracking.

```python
class MitosisTracker:
    """
    Tracks differentiation health of mitosis pairs.
    
    After neuron splitting (mitosis), monitors whether the new pair
    successfully differentiates using DHI/EDHI metrics.
    
    DHI Components:
        - Cosine Similarity: Weight vector similarity
        - CKA: Activation pattern similarity
        - Gradient Divergence: Gradient direction divergence
    
    EDHI = DHI × UtilityGate (importance-weighted)
    
    Args:
        dhi_threshold_fail: Failure threshold (default: 0.4)
        dhi_threshold_success: Success threshold (default: 0.7)
        track_duration: Steps to track each pair (default: 200)
        alpha, beta, gamma: DHI component weights
    
    Example:
        >>> tracker = MitosisTracker()
        >>> tracker.register_hooks(model)
        >>> 
        >>> # After mitosis
        >>> tracker.register_pair(layer_idx=0, parent_idx=10, child_idx=20)
        >>> 
        >>> # Update during training
        >>> tracker.enable_caching()
        >>> output = model(input)
        >>> loss.backward()
        >>> tracker.update(model, life_layers, evaluators)
        >>> tracker.disable_caching()
        >>> 
        >>> # Check blacklist for priority pruning
        >>> blacklist = tracker.get_low_dhi_neurons()
    """
```

### Methods

#### `register_hooks(model)`

Attach activation hooks for CKA computation.

#### `remove_hooks()`

Remove all hooks.

#### `register_pair(layer_idx, parent_idx, child_idx, step=None)`

Register a new mitosis pair for tracking.

#### `enable_caching()` / `disable_caching()`

Enable/disable activation caching for CKA.

#### `compute_dhi(layer, idx1, idx2)`

Compute Differentiation Health Index.

**Returns**: `float` DHI value

#### `compute_edhi(layer, idx1, idx2, fisher_score, warmup_steps)`

Compute Effective DHI with utility gate.

**Returns**: `tuple` (dhi, utility_gate, edhi)

#### `update(model, life_layers, layer_evaluators)`

Update all tracked pairs.

#### `get_low_dhi_neurons()`

Get neurons that failed differentiation.

**Returns**: `set` of (layer_idx, neuron_idx) tuples

#### `is_neuron_blacklisted(layer_idx, neuron_idx)`

Check if neuron is in failure blacklist.

**Returns**: `bool`

#### `get_summary()` / `print_report()`

Get/print tracking summary.

---

## LayerCouplingAnalyzer

Layer coupling and information flow analysis.

```python
class LayerCouplingAnalyzer:
    """
    Analyzes information flow between layers.
    
    Metrics:
        - FSR (Forward Signal Ratio): ||Output|| / ||Input||
        - BSR (Backward Signal Ratio): ||Grad_Input|| / ||Grad_Output||
        - IO-Corr: Cosine similarity of input/output
    
    Diagnosis:
        - FSR < 0.1: Signal attenuation
        - FSR > 10: Signal explosion
        - BSR < 0.1: Gradient blocking
        - IO-Corr > 0.95: Redundant/identity layer
    
    Example:
        >>> analyzer = LayerCouplingAnalyzer(model)
        >>> analyzer.register_hooks()
        >>> 
        >>> # Run forward/backward
        >>> output = model(input)
        >>> loss.backward()
        >>> 
        >>> # Analyze
        >>> analyzer.print_report()
        >>> analyzer.remove_hooks()
    """
```

### Methods

#### `register_hooks(target_types)`

Register forward/backward hooks.

#### `remove_hooks()`

Remove all hooks.

#### `get_analysis_report()`

Get analysis for all layers.

**Returns**: `dict` mapping layer names to metrics

#### `get_problematic_layers()`

Get layers with detected issues.

**Returns**: `dict` with issue type keys

#### `print_report()`

Print formatted analysis report.

---

## See Also

- [Training API](training.md) - EvolutionaryOptimizer
- [Mathematical Foundations](../concepts/mathematical_foundations.md) - Metric formulas
- [Advanced Optimization](../concepts/advanced_optimization.md) - Usage strategies
