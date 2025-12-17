# Glossary

Terminology reference for LNN (Life Neural Network).

---

## Core Concepts

### Physical Sparsity
**Definition**: Sparsity achieved by physically removing weights from tensors, reducing actual memory usage.

**Contrast**: Traditional "mask sparsity" keeps tensor shapes unchanged but zeros out weights, providing no memory savings.

```
Traditional: Weight[100, 100] + Mask[100, 100] → 10,000 weights in memory
Physical:    Weight[100, 100] → Weight[70, 80]  → 5,600 weights in memory
```

### Dynamic Topology
**Definition**: The ability to change network structure (number of neurons) during training.

Includes:
- **Pruning**: Removing neurons/channels
- **Growth**: Adding neurons/channels (via mitosis)

### Life Layer
**Definition**: A neural network layer that supports physical resizing during training.

Types:
- `LifeLinear`: Fully connected layer
- `LifeConv2d`: 2D convolutional layer
- `LifeBatchNorm2d`: Batch normalization with channel sync

---

## Training Concepts

### Cascade Synchronization
**Definition**: Automatic propagation of structural changes through connected layers.

When Layer A prunes outputs, all downstream layers automatically adjust their input dimensions.

```python
wrapper.chain_layers(layer_A, layer_B)  # A's output → B's input
```

### Healing Phase
**Definition**: A recovery period after surgery where no structural changes are allowed.

**Purpose**: Allows the optimizer to adapt to the new parameter space.

**Typical duration**: 100-500 training steps.

### Surgery
**Definition**: A single pruning or growth operation that changes network structure.

**Components**:
1. Fisher score collection
2. Decision making (which neurons to prune/grow)
3. Physical tensor modification
4. Optimizer state migration
5. Cascade synchronization

### Three-Phase Training
**Definition**: LNN's recommended training schedule:

1. **Exploration** (0-30%): High surgery rates, aggressive topology search
2. **Convergence** (30-80%): Cosine annealing, gradual stabilization
3. **Fine-tuning** (80-100%): Entropy-gated minimal adjustments

---

## Importance Metrics

### Fisher Information
**Definition**: Second-order importance metric measuring how sensitive the loss is to each neuron.

**Formula**:
$$I_i \approx \mathbb{E}[(g_i \cdot z_i)^2]$$

Where:
- $g_i$: Gradient of loss w.r.t. activation
- $z_i$: Activation value

**Interpretation**: High Fisher score → important neuron → keep; Low score → prune candidate.

### Fisher Entropy
**Definition**: Shannon entropy of the normalized Fisher score distribution.

**Formula**:
$$H = -\sum_i p_i \log p_i, \quad p_i = \frac{I_i}{\sum_j I_j}$$

**Interpretation**:
- High entropy (>0.8): Scores are uniform → many redundant neurons
- Low entropy (<0.3): Few neurons dominate → network too sparse
- Optimal: 0.4-0.7

### Multi-scale Fisher
**Definition**: Fisher scores tracked at multiple time scales (short-term and long-term EMA).

**Purpose**: Enables more robust pruning decisions by considering both recent and historical importance.

---

## Mitosis & Growth

### Mitosis
**Definition**: Neuron growth strategy that creates new neurons by "splitting" existing high-importance neurons.

**Process**:
1. Select parent neuron (high Fisher score)
2. Create child with: `child_weight = parent_weight + noise`
3. Update parent: `parent_weight = parent_weight - noise`

**Benefit**: Net2Net-inspired, preserves function while adding capacity.

### Symmetric Orthogonal Perturbation
**Definition**: The noise added during mitosis is symmetric (parent and child are equidistant from original) and orthogonal (maximizes initial differentiation).

### DHI (Differentiation Health Index)
**Definition**: Metric measuring how well a child neuron has differentiated from its parent.

**Components**:
- Cosine similarity of weights
- CKA (Centered Kernel Alignment) of activations
- Gradient divergence

**Formula**:
$$\text{DHI} = \alpha(1 - |\text{CosSim}|) + \beta(1 - \text{CKA}) + \gamma \cdot \text{GradDiv}$$

### EDHI (Effective DHI)
**Definition**: DHI weighted by functional importance.

**Formula**:
$$\text{EDHI} = \text{DHI} \times \text{UtilityGate}$$

Where UtilityGate is based on the child neuron's Fisher score.

**Interpretation**: A neuron must be both different (high DHI) AND useful (high utility) to be considered successfully differentiated.

---

## Health Metrics

### THS (Topology Health Score)
**Definition**: Composite score measuring overall network structural health.

**Components**:
1. Fisher entropy (neuron importance distribution)
2. Layer entropy (layer-level balance)
3. Gradient flow strength

**Range**: 0-1, higher is better. Target: >0.5.

### GFS (Gradient Flow Score)
**Definition**: Per-layer gradient magnitude, tracked to detect vanishing/exploding gradients.

**Thresholds**:
- Vanishing: GFS < 1e-6
- Exploding: GFS > 100

---

## Layer Coupling Analysis (RCC)

### FSR (Forward Signal Ratio)
**Definition**: Ratio of output magnitude to input magnitude for a layer.

**Formula**:
$$\text{FSR} = \frac{\|output\|}{\|input\|}$$

**Interpretation**:
- FSR < 0.1: Signal attenuation (information loss)
- FSR > 10: Signal explosion (instability risk)
- Ideal: 0.5-2.0

### BSR (Backward Signal Ratio)
**Definition**: Ratio of input gradient magnitude to output gradient magnitude.

**Formula**:
$$\text{BSR} = \frac{\|grad_{input}\|}{\|grad_{output}\|}$$

**Interpretation**: Similar to FSR but for gradients.

### IO-Corr (Input-Output Correlation)
**Definition**: Cosine similarity between flattened input and output tensors.

**Interpretation**:
- IO-Corr > 0.95: Layer is essentially an identity function (redundant)
- Low IO-Corr: Layer is performing meaningful transformation

---

## Optimizer Concepts

### State Migration
**Definition**: The process of updating optimizer internal states (momentum, variance) when parameter shapes change.

**Critical for Adam**: New neuron variance must NOT be zero (causes gradient explosion).

**LNN solution**:
```python
# Momentum: Start fresh (zero)
new_momentum = torch.cat([old_momentum, torch.zeros(n_new)])

# Variance: Inherit layer mean (NEVER zero!)
mean_var = old_variance.mean()
new_variance = torch.cat([old_variance, mean_var.expand(n_new)])
```

### Adapter
**Definition**: A 1x1 convolution used in residual connections to maintain dimension compatibility.

**Why mandatory in LNN**: When the main branch changes dimensions, the skip connection must be adjusted to match.

```python
# In residual block
identity = self.adapter(x)  # Projects x to match main branch dimensions
out = self.conv1(x)
out = self.conv2(out)
return identity + out  # Dimensions always match
```

---

## Abbreviations Quick Reference

| Abbreviation | Full Name | Description |
|--------------|-----------|-------------|
| **DHI** | Differentiation Health Index | Geometric difference between parent/child neurons |
| **EDHI** | Effective DHI | DHI × UtilityGate |
| **THS** | Topology Health Score | Overall network structure health |
| **GFS** | Gradient Flow Score | Per-layer gradient magnitude |
| **FSR** | Forward Signal Ratio | Layer output/input magnitude ratio |
| **BSR** | Backward Signal Ratio | Gradient input/output ratio |
| **IO-Corr** | Input-Output Correlation | Layer input/output similarity |
| **RCC** | Redundancy & Coupling Check | Layer coupling analysis system |
| **EMA** | Exponential Moving Average | Smoothing technique for scores |
| **CKA** | Centered Kernel Alignment | Activation similarity metric |

---

## See Also

- [Mathematical Foundations](mathematical_foundations.md) - Detailed formulas
- [Advanced Optimization](advanced_optimization.md) - Training strategies
- [API Reference](../api_reference/) - Implementation details
