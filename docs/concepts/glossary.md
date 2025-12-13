# Glossary

A comprehensive glossary of terms used in the LNN (Life Neural Network) framework.

---

## Core Concepts

### Physical Pruning
Actually removing rows/columns from weight matrices, rather than using masks. Unlike mask-based pruning which keeps all weights in memory, physical pruning achieves real memory reduction.

```
Mask Pruning:    Weight[100, 100] + Mask → Still 10,000 weights in memory
Physical Pruning: Weight[100, 100] → Weight[70, 80] → Only 5,600 weights!
```

### Physical Sparsity
The property of having fewer actual parameters in the weight tensors, as opposed to "logical sparsity" where zeros are stored but not removed.

### Dynamic Lottery Ticket Hypothesis
LNN's extension of the original Lottery Ticket Hypothesis. Rather than starting with a large "prize pool" (big network), we can dynamically search the topology space during training, allowing a small network to "grow" and "migrate" toward the winning ticket configuration.

---

## Evolution Operations

### Mitosis
The process of creating a new neuron by splitting an active parent neuron. The child neuron inherits the parent's weights with small orthogonal perturbation to break symmetry.

$$W_{\text{child}} = W_{\text{parent}} + \epsilon \cdot \text{OrthogonalNoise}$$

### Surgery
A collective term for structural modifications (pruning and/or growth) performed on the network during training.

### Healing Phase
A recovery period after surgery where no structural changes are allowed. This gives the optimizer time to adapt to the new parameter space. Recommended duration: 100-500 steps.

### Cascade Synchronization
The automatic propagation of dimensional changes through connected layers. When layer A's output dimension changes, layer B's input dimension is automatically adjusted.

---

## Importance Metrics

### Fisher Information
A second-order metric measuring a neuron's influence on the loss curvature. Approximated as:

$$I_i \approx (g_i \cdot z_i)^2$$

where $g_i$ is the gradient and $z_i$ is the activation value.

### Fisher Entropy
The entropy of the Fisher score distribution across all neurons. Measures how uniformly importance is distributed.

$$H_{\text{FI}} = -\sum_i p_i \log(p_i), \quad p_i = \frac{I_i}{\sum_j I_j}$$

- **High entropy (> 0.8)**: Many redundant neurons
- **Low entropy (< 0.3)**: Network too sparse
- **Optimal (0.4-0.7)**: Healthy distribution

### Multi-Scale Fisher Tracking
Tracking Fisher scores at multiple timescales (short-term β=0.9, long-term β=0.999) to make more robust pruning decisions.

---

## Health Metrics

### DHI (Differentiation Health Index)
Measures the geometric divergence between parent and child neurons after mitosis.

$$\text{DHI} = \alpha(1 - |\text{CosSim}|) + \beta(1 - \text{CKA}) + \gamma \cdot \text{GradDiv}$$

- **CosSim**: Cosine similarity of weight vectors
- **CKA**: Centered Kernel Alignment of activations
- **GradDiv**: Gradient direction divergence

### EDHI (Effective DHI)
DHI weighted by a utility gate that penalizes low-importance differentiations.

$$\text{EDHI} = \text{DHI} \times \text{UtilityGate}$$

The UtilityGate is a sigmoid function of the child neuron's Fisher score relative to the layer mean.

### Utility Gate
A sigmoid-based gating mechanism that evaluates whether a neuron contributes meaningfully to the loss.

$$\text{UtilityGate} = \text{Sigmoid}\left(\frac{\text{Fisher}_{child} - \text{Baseline}}{\tau}\right)$$

### THS (Topology Health Score)
A composite metric evaluating overall network health.

$$\text{THS} = w_1 \cdot \frac{H_{\text{FI}}}{\log(N)} + w_2 \cdot \frac{H_{\text{layer}}}{\log(L)} + w_3 \cdot \text{GFS}_{\min}$$

- THS > 0.5: Healthy
- THS < 0.4: Structural issues detected

### GFS (Gradient Flow Strength)
Measures the magnitude of gradients flowing through each layer. Low GFS indicates vanishing gradients.

---

## Architecture Components

### Life Layers
Custom PyTorch modules (`LifeLinear`, `LifeConv2d`, `LifeBatchNorm2d`) that support physical resizing during training.

### LifeAdapter
A mandatory 1×1 convolutional projection layer used in residual connections. Ensures dimension compatibility when the main branch changes size.

```python
# In ResNet: y = adapter(x) + F(x)
# Adapter automatically adjusts to match F(x)'s output dimension
```

### EvolutionaryOptimizer (Wrapper)
The central controller that coordinates pruning/growth across all sparse layers, manages layer dependencies, and handles optimizer state migration.

### OptimizerPatcher
A utility that migrates optimizer internal states (momentum, variance) when parameter shapes change.

---

## Training Phases

### Warmup Phase
Initial training period (typically 3-5 epochs) where no surgery is performed. Allows weights to converge and accumulate accurate Fisher statistics.

### Exploration Phase
Early training phase (0-30%) with high pruning/growth rates. The network aggressively searches for good topology.

### Convergence Phase
Middle training phase (30-80%) with moderate rates using cosine annealing. Balances exploration and stability.

### Fine-tuning Phase
Final training phase (80-100%) with very low or zero surgery rates. Focus on weight optimization with fixed topology.

### Cooldown Phase
Final epochs where evolution is completely stopped, allowing pure weight fine-tuning.

---

## Analysis Tools

### RCC (Layer Coupling Analyzer)
Analyzes information flow between layers using:
- **FSR (Forward Signal Ratio)**: Output norm / Input norm
- **BSR (Backward Signal Ratio)**: Gradient input norm / Gradient output norm  
- **IO-Corr**: Cosine similarity between input and output

### Differentiation Blacklist
A list of neurons that failed differentiation after mitosis. These neurons are prioritized for pruning.

---

## Optimizer Concepts

### Momentum Migration (exp_avg)
When pruning: slice to keep indices. When growing: initialize to 0 (new neurons have no gradient history).

### Variance Migration (exp_avg_sq)
When pruning: slice to keep indices. When growing: **never initialize to zero** — use layer mean variance to prevent gradient explosion.

$$V_{\text{child}} = \text{Mean}(V_{\text{existing}})$$

### Adam Variance Trap
If variance ≈ 0, Adam's step size → ∞, causing gradient explosion. This is why new neurons must inherit mean variance.

---

## Quick Reference Table

| Term | Full Name | Description |
|------|-----------|-------------|
| **DHI** | Differentiation Health Index | Geometric divergence after mitosis |
| **EDHI** | Effective DHI | DHI × UtilityGate |
| **THS** | Topology Health Score | Composite network health metric |
| **GFS** | Gradient Flow Strength | Gradient magnitude per layer |
| **FSR** | Forward Signal Ratio | Output/Input magnitude ratio |
| **BSR** | Backward Signal Ratio | Gradient flow ratio |
| **CKA** | Centered Kernel Alignment | Activation pattern similarity |
| **EMA** | Exponential Moving Average | Smoothing technique for scores |

---

## See Also

- [Mathematical Foundations](mathematical_foundations.md) - Detailed formulas
- [Advanced Optimization](advanced_optimization.md) - Optimization strategies
- [API Reference](../api_reference/index.md) - Complete API documentation

