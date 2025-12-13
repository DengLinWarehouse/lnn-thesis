# Core Concepts

## Physical Sparsity

Traditional pruning methods use **masks** - they zero out weights but keep them in memory:

```
Dense:   Weight[1000, 1000] = 1M parameters in memory
Masked:  Weight[1000, 1000] + Mask[1000, 1000] = still 1M+ in memory
```

LNN uses **physical sparsity** - it actually removes parameters:

```
Initial: Weight[1000, 1000] = 1M parameters
Pruned:  Weight[700, 800]   = 560K parameters (44% reduction!)
```

## Key Components

### LifeLinear / LifeConv2d

Drop-in replacements for `nn.Linear` and `nn.Conv2d` that support:
- Physical output dimension pruning (`prune_out_dim`)
- Physical input dimension pruning (`prune_in_dim`)
- Neuron growth (`grow_out_dim`, `grow_in_dim`)
- Integrated Fisher importance evaluation

### OptimizerPatcher

When you prune a layer, the optimizer's internal states (momentum, variance) must be resized to match. `OptimizerPatcher` handles this automatically.

### EvolutionaryOptimizer

High-level wrapper that coordinates:
- Global pruning across all layers
- Cascade synchronization (when layer1 is pruned, layer2's input is synced)
- Fisher score collection via hooks

### Fisher Information

Neurons are scored by importance:

$$
\text{Importance}_i \approx \mathbb{E}[(z_i \cdot g_i)^2]
$$

Where $z_i$ is the activation and $g_i$ is its gradient.

## Cascade Synchronization

When you prune layer1's output, layer2's input dimension must shrink:

```
Before: layer1[100→50] → layer2[50→10]
Prune layer1 to 30 outputs
After:  layer1[100→30] → layer2[30→10]  ← input synced!
```

Use `evo.chain_layers(layer1, layer2)` to set this up.

## Three-Phase Evolution

1. **Exploration** (0-30%): High prune/grow rates, find good structure
2. **Convergence** (30-80%): Cosine-annealed rates, settle on topology
3. **Fine-tuning** (80-100%): Minimal intervention, polish weights
