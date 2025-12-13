# Mathematical Foundations of LNN

This document provides the theoretical foundations for the LNN (Life Neural Network) framework, covering the mathematical principles behind dynamic physical sparsity.

---

## 1. Dynamic Lottery Ticket Hypothesis

### 1.1 Background

The original **Lottery Ticket Hypothesis** (Frankle & Carbin, 2019) states that large neural networks contain sparse subnetworks ("winning tickets") that, when trained in isolation from initialization, can match the full network's performance.

### 1.2 LNN Extension

LNN proposes a stronger hypothesis:

> **Dynamic Lottery Hypothesis**: We don't need to start with a large "prize pool" (big network). Instead, we can dynamically search the topology space during training, allowing a small network to "grow" and "migrate" toward the winning ticket configuration.

**Key Distinction**: Unlike mask-based Dynamic Sparse Training (DST), LNN pursues **physical removal**:

$$
\text{Memory}_{\text{train}} \propto O(N_{\text{active}})
$$

---

## 2. Fisher Information for Importance Estimation

### 2.1 From First-Order to Second-Order

**Old Method (Deprecated)**: Greedy first-order approximation

$$
S_i = |z_i| \cdot \left|\frac{\partial \mathcal{L}}{\partial z_i}\right|
$$

*Problem*: Ignores parameter co-adaptation. Two mutually canceling neurons may be incorrectly judged as important.

### 2.2 Fisher Information Approximation

The importance $I_i$ of neuron $i$ is defined as the loss change when removing that neuron:

$$
\Delta \mathcal{L} \approx \frac{1}{2} \cdot H_{ii} \cdot z_i^2
$$

Since the Hessian is expensive to compute, we use the Fisher Information Matrix approximation:

$$
I_i \approx (g_i \cdot z_i)^2
$$

where:
- $g_i = \frac{\partial \mathcal{L}}{\partial z_i}$ is the gradient with respect to activation
- $z_i$ is the activation value

This provides a computationally efficient approximation that better captures the true influence on the loss curvature.

### 2.3 EMA Accumulation

To reduce noise, we use exponential moving average:

$$
F_i^{(t)} = \beta \cdot F_i^{(t-1)} + (1-\beta) \cdot I_i^{(t)}
$$

Typical value: $\beta = 0.99$

---

## 3. Optimizer State Migration

### 3.1 The Problem

Changing parameter shapes without handling optimizer states leads to catastrophic failures:

```python
# This will crash!
layer.weight = nn.Parameter(layer.weight[keep_indices])
optimizer.step()  # RuntimeError: shape mismatch
```

### 3.2 Momentum Migration (exp_avg)

**Pruning**: Direct slicing

$$
M_{\text{new}} = M_{\text{old}}[\text{keep\_indices}]
$$

**Growth**: Reset to zero

$$
M_{\text{child}} = 0
$$

*Rationale*: New neurons are initialized with orthogonal perturbation. Their gradient direction differs from the parent's accumulated momentum, potentially opposite. Inheriting momentum causes "ghost gradient" effects.

### 3.3 Variance Migration (exp_avg_sq) [CRITICAL]

**Pruning**: Direct slicing

$$
V_{\text{new}} = V_{\text{old}}[\text{keep\_indices}]
$$

**Growth**: **NEVER initialize to zero!**

$$
V_{\text{child}} = \text{Mean}(V_{\text{existing}})
$$

*Rationale*: Adam's step size is approximately $\eta / \sqrt{V}$. If $V \approx 0$, the step size approaches infinity, causing gradient explosion. Inheriting mean variance gives new neurons a "reasonable" initial learning rate.

---

## 4. Mitosis: Neuron Growth via Splitting

### 4.1 Net2Net Initialization

When growing a neuron by splitting parent neuron $p$:

$$
W_{\text{child}} = W_{\text{parent}}
$$

### 4.2 Symmetry Breaking

Pure copying creates redundant neurons. We add orthogonal noise:

$$
W_{\text{child}} = W_{\text{parent}} + \epsilon \cdot \text{OrthogonalNoise}
$$

where $\epsilon$ is scaled to maintain output norm:

$$
\epsilon = \text{noise\_scale} \cdot \frac{\|W_{\text{parent}}\|}{\|\text{noise}\|}
$$

Typical `noise_scale`: 0.01 - 0.1

### 4.3 Bias Splitting

To preserve function at initialization:

$$
b_{\text{parent,new}} = b_{\text{child}} = \frac{b_{\text{parent,old}}}{2}
$$

---

## 5. Differentiation Health Index (DHI)

### 5.1 Components

After mitosis, we track whether split neurons successfully differentiate:

1. **Cosine Similarity**: Weight vector similarity

$$
\text{CosSim}(w_1, w_2) = \frac{w_1 \cdot w_2}{\|w_1\| \|w_2\|}
$$

2. **CKA**: Centered Kernel Alignment of activations

$$
\text{CKA}(A_1, A_2) = \frac{\text{HSIC}(A_1, A_2)}{\sqrt{\text{HSIC}(A_1, A_1) \cdot \text{HSIC}(A_2, A_2)}}
$$

3. **Gradient Divergence**: Divergence in gradient directions

$$
\text{GradDiv} = 1 - \text{CosSim}(\nabla w_1, \nabla w_2)
$$

### 5.2 DHI Formula

$$
\text{DHI} = \alpha(1 - |\text{CosSim}|) + \beta(1 - \text{CKA}) + \gamma \cdot \text{GradDiv}
$$

Default weights: $\alpha = 0.2, \beta = 0.5, \gamma = 0.3$

### 5.3 Effective DHI (EDHI)

EDHI adds a utility gate to penalize low-importance differentiations:

$$
\text{EDHI} = \text{DHI} \times \text{UtilityGate}
$$

where UtilityGate is a sigmoid function of the child neuron's Fisher score relative to the layer mean.

---

## 6. Topology Health Score (THS)

### 6.1 Fisher Entropy

Measures the balance of neuron importance distribution:

$$
H_{\text{FI}} = -\sum_i p_i \log(p_i)
$$

where $p_i = F_i / \sum_j F_j$

### 6.2 Layer Entropy

Measures the balance across layers:

$$
H_{\text{layer}} = -\sum_l q_l \log(q_l)
$$

where $q_l = \sum_{i \in l} F_i / \sum_j F_j$

### 6.3 THS Formula

$$
\text{THS} = w_1 \cdot \frac{H_{\text{FI}}}{\log(N)} + w_2 \cdot \frac{H_{\text{layer}}}{\log(L)} + w_3 \cdot \text{GFS}_{\min}
$$

where:
- $N$ = total neurons
- $L$ = number of layers
- $\text{GFS}_{\min}$ = minimum gradient flow strength
- Default weights: $w_1 = 0.5, w_2 = 0.3, w_3 = 0.2$

---

## 7. Three-Phase Evolution Strategy

### 7.1 Exploration Phase (0-30% of training)

- High pruning/growth rates
- Aggressive topology search
- Entropy gating to prevent over-pruning

### 7.2 Convergence Phase (30-80% of training)

- Moderate rates with cosine annealing
- Balance between exploration and stability

### 7.3 Fine-tuning Phase (80-100% of training)

- Very low or zero surgery rates
- Focus on weight optimization
- Stabilize final topology

---

## References

1. Frankle, J., & Carbin, M. (2019). The Lottery Ticket Hypothesis. ICLR.
2. Evci, U., et al. (2020). Rigging the Lottery: Making All Tickets Winners. ICML.
3. Mocanu, D.C., et al. (2018). Scalable Training of Artificial Neural Networks with Adaptive Sparse Connectivity. Nature Communications.
4. Ash, J., & Adams, R.P. (2020). On Warm-Starting Neural Network Training. NeurIPS.
