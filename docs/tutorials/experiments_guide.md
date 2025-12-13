# Experiment Guide

Step-by-step guide for running LNN experiments and reproducing results.

---

## Experiment Roadmap

| Experiment | Purpose | Time | Difficulty |
|------------|---------|------|------------|
| Phase 1 | Verify monitoring (Fisher, gradients) | 5 min | ⭐ |
| Phase 2 | Verify mitosis and differentiation | 10 min | ⭐⭐ |
| Phase 3 | Full ResNet training + RCC analysis | 30-60 min | ⭐⭐⭐ |
| Baseline | Generate comparison charts | 60+ min | ⭐⭐ |

---

## Phase 1: Basic Monitoring Verification

**Goal**: Verify Fisher information and gradient flow monitoring work correctly.

### Running the Experiment

```bash
cd LNN
conda activate life_nn
python examples/mnist_basic.py
```

### Expected Output

```
Epoch 0 | Loss: 2.3xxx | Acc: 10.xx% | Params: xxx,xxx
[Surgery] Pruned: 20, Grown: 0
Epoch 1 | Loss: 0.5xxx | Acc: 85.xx% | Params: xxx,xxx
...
```

### What to Verify

1. ✅ Fisher scores are non-zero after training
2. ✅ Pruning reduces parameter count
3. ✅ Accuracy remains stable after surgery

### Troubleshooting

| Issue | Solution |
|-------|----------|
| Fisher scores = 0 | Ensure `model.train()` and gradients flow |
| No pruning | Check if in warmup phase |
| Accuracy drops | Reduce `prune_rate` |

---

## Phase 2: Mitosis Verification

**Goal**: Verify neuron splitting (mitosis) and differentiation tracking.

### Setup

```python
from lnn import LifeLinear, EvolutionaryOptimizer, MitosisTracker

model = SimpleModel()
evo = EvolutionaryOptimizer(optimizer, model)

# Setup mitosis tracking
tracker = MitosisTracker(dhi_threshold_fail=0.4, track_duration=200)
tracker.register_hooks(model)
evo.set_mitosis_tracker(tracker)
```

### Running Growth

```python
# Grow neurons via mitosis
grow_stats = evo.grow_global(grow_ratio=0.1, max_neurons=256)
print(f"Grew {grow_stats['total_grown']} neurons")

# Track differentiation over time
for epoch in range(10):
    train_epoch(...)
    
    # Update tracker
    tracker.enable_caching()
    with torch.no_grad():
        model(sample_batch)
    tracker.update(model, evo.life_layers, evo.evaluators)
    tracker.disable_caching()
    
    tracker.print_report()
```

### Expected Results

- Cosine similarity between parent-child pairs should **decrease** over time
- DHI should **increase** (approaching 0.7+ for success)
- Failed pairs are added to blacklist

### Interpreting DHI

| DHI Value | Status | Action |
|-----------|--------|--------|
| > 0.7 | Success | Neurons differentiated |
| 0.4 - 0.7 | In Progress | Continue tracking |
| < 0.4 | Failed | Add to prune blacklist |

---

## Phase 3: Full ResNet Training

**Goal**: Train LifeResNet on CIFAR-10 with complete evolution cycle.

### Running

```bash
python examples/cifar_resnet.py
```

### Configuration

```python
CONFIG = {
    'epochs': 50,
    'batch_size': 128,
    'lr': 0.1,
    
    # Evolution
    'warmup_epochs': 3,
    'cooldown_epochs': 5,
    'surgery_interval_steps': 200,
    'prune_rate': 0.1,
    'grow_rate': 0.05,
    'max_neurons': 512,
}
```

### Expected Results

| Metric | Target |
|--------|--------|
| Final Accuracy | > 90% |
| Parameter Reduction | 30-50% |
| THS (Topology Health) | > 0.5 |

### Monitoring During Training

```python
from lnn import TopologyMetricsCalculator, GradientFlowMonitor, LayerCouplingAnalyzer

# Setup monitors
metrics = TopologyMetricsCalculator(life_layers, enable_multiscale=True)
grad_monitor = GradientFlowMonitor(model)
rcc = LayerCouplingAnalyzer(model)
rcc.register_hooks()

# During training
for epoch in range(epochs):
    train_epoch(...)
    
    # Compute metrics
    entropy = metrics.compute_fisher_entropy()
    min_grad = grad_monitor.get_min_gradient_flow()
    ths = metrics.compute_topology_health_score(min_grad)
    
    print(f"Epoch {epoch}: Entropy={entropy:.4f}, THS={ths:.4f}")
    
    # Periodic RCC report
    if epoch % 10 == 0:
        rcc.print_report()
```

### Healthy Training Indicators

| Metric | Healthy Range | Warning Signs |
|--------|---------------|---------------|
| Fisher Entropy | 0.4 - 0.7 | < 0.3 (too sparse) or > 0.8 (redundant) |
| THS | > 0.5 | < 0.4 indicates structural issues |
| Gradient Flow | > 1e-4 | < 1e-6 indicates vanishing gradients |
| FSR (per layer) | 0.5 - 2.0 | < 0.1 (attenuation) or > 10 (explosion) |

---

## Phase 4: Baseline Comparison

**Goal**: Generate publication-quality comparison charts.

### Experiment Setup

```python
experiments = {
    'Static': {
        'model': StandardResNet,
        'pruning': False,
        'growth': False,
    },
    'Mask Pruning': {
        'model': StandardResNet,
        'pruning': True,  # Mask-based
        'growth': False,
    },
    'LNN': {
        'model': LifeResNet,
        'pruning': True,   # Physical
        'growth': True,    # Mitosis
    },
}
```

### Running Comparisons

```python
from lnn import LNNVisualizer

# After running all experiments
viz = LNNVisualizer()

# Comparison plot
viz.plot_comparison({
    'LNN': 'results/lnn/training_log.csv',
    'Static': 'results/static/training_log.csv',
    'Mask Pruning': 'results/mask/training_log.csv',
}, metric='val_acc', save_path='comparison_accuracy.png')

# Parameter evolution
viz.plot_parameter_evolution('results/lnn/training_log.csv', 
                              save_path='param_evolution.png')

# Topology health dashboard
viz.plot_topology_health_dashboard('results/lnn/training_log.csv',
                                    save_path='topology_dashboard.png')
```

### Expected Comparison Results

| Method | Final Acc | Parameters | Memory |
|--------|-----------|------------|--------|
| Static | 95.2% | 11.2M | 100% |
| Mask Pruning | 94.8% | 11.2M (5.6M active) | 100% |
| **LNN** | 94.5-95.5% | 4-6M | **40-60%** |

Key insight: LNN achieves similar accuracy with **real** memory reduction.

---

## Hyperparameter Tuning Guide

### Recommended Starting Points

| Parameter | MNIST | CIFAR-10 | ImageNet |
|-----------|-------|----------|----------|
| `prune_rate` | 0.1 | 0.05-0.1 | 0.03-0.05 |
| `grow_rate` | 0.05 | 0.03-0.05 | 0.02-0.03 |
| `healing_steps` | 100 | 200 | 500 |
| `fisher_beta` | 0.99 | 0.99 | 0.999 |
| `max_neurons` | 256 | 512 | 1024 |

### Tuning Strategy

1. **Start conservative**: Low rates, long healing
2. **Monitor THS**: Should stay above 0.5
3. **Watch entropy**: Should stay in 0.4-0.7 range
4. **Check accuracy**: Should not drop more than 1-2%

### Common Adjustments

| Observation | Adjustment |
|-------------|------------|
| Accuracy unstable | Increase `healing_steps` |
| Pruning too slow | Increase `prune_rate` |
| Network exploding | Decrease `grow_rate`, add `max_neurons` |
| Fisher entropy too high | More aggressive pruning |
| Fisher entropy too low | More growth or less pruning |

---

## Logging and Visualization

### Training Log Format

```csv
Epoch,Step,Loss,Params,Pruned,Grown,Entropy,THS,val_acc
0,0,2.302,1200000,0,0,0.65,0.55,10.2
0,100,0.523,1180000,20,0,0.62,0.58,85.3
...
```

### Generate Visualizations

```python
from lnn import LNNVisualizer

viz = LNNVisualizer()

# All-in-one dashboard
viz.plot_topology_health_dashboard('training_log.csv', 'dashboard.png')

# Individual plots
viz.plot_triple_metrics('training_log.csv', 'metrics.png')
viz.plot_parameter_evolution('training_log.csv', 'params.png')
viz.plot_dhi_evolution(tracker.dhi_history, 'dhi.png')
```

---

## Next Steps

- [Mathematical Foundations](../concepts/mathematical_foundations.md) - Understand the theory
- [Advanced Optimization](../concepts/advanced_optimization.md) - Fine-tune training
- [API Reference](../api_reference/) - Detailed API documentation
