# LNN 数学基础

本文档提供 LNN (Life Neural Network) 框架的理论基础，涵盖动态物理稀疏性背后的数学原理。

---

## 1. 动态彩票假说

### 1.1 背景

原始的**彩票假说** (Frankle & Carlin, 2019) 指出，大型神经网络包含稀疏子网络（"中奖彩票"），当从初始化开始单独训练时，可以匹配完整网络的性能。

### 1.2 LNN 扩展

LNN 提出了一个更强的假说:

> **动态彩票假说**: 我们不需要从大的"奖池"（大网络）开始。相反，我们可以在训练期间动态搜索拓扑空间，允许小网络"生长"和"迁移"到中奖彩票配置。

**关键区别**: 与基于掩码的动态稀疏训练 (DST) 不同，LNN 追求**物理移除**:

$$
\text{Memory}_{\text{train}} \propto O(N_{\text{active}})
$$

---

## 2. Fisher 信息用于重要性估计

### 2.1 从一阶到二阶

**旧方法（已弃用）**: 贪婪一阶近似

$$
S_i = |z_i| \cdot \left|\frac{\partial \mathcal{L}}{\partial z_i}\right|
$$

*问题*: 忽略参数共同适应。两个相互抵消的神经元可能被错误地判断为重要。

### 2.2 Fisher 信息近似

神经元 $i$ 的重要性 $I_i$ 定义为移除该神经元时的损失变化:

$$
\Delta \mathcal{L} \approx \frac{1}{2} \cdot H_{ii} \cdot z_i^2
$$

由于 Hessian 计算代价高昂，我们使用 Fisher 信息矩阵近似:

$$
I_i \approx (g_i \cdot z_i)^2
$$

其中:
- $g_i = \frac{\partial \mathcal{L}}{\partial z_i}$ 是相对于激活的梯度
- $z_i$ 是激活值

这提供了一种计算高效的近似，能更好地捕获对损失曲率的真实影响。

### 2.3 EMA 累积

为减少噪声，我们使用指数移动平均:

$$
F_i^{(t)} = \beta \cdot F_i^{(t-1)} + (1-\beta) \cdot I_i^{(t)}
$$

典型值: $\beta = 0.99$

---

## 3. 优化器状态迁移

### 3.1 问题

在不处理优化器状态的情况下改变参数形状会导致灾难性失败:

```python
# 这会崩溃！
layer.weight = nn.Parameter(layer.weight[keep_indices])
optimizer.step()  # RuntimeError: shape mismatch
```

### 3.2 动量迁移 (exp_avg)

**剪枝**: 直接切片

$$
M_{\text{new}} = M_{\text{old}}[\text{keep\_indices}]
$$

**生长**: 重置为零

$$
M_{\text{child}} = 0
$$

*原因*: 新神经元用正交扰动初始化。它们的梯度方向与父神经元的累积动量不同，可能相反。继承动量会导致"幽灵梯度"效应。

### 3.3 方差迁移 (exp_avg_sq) [关键]

**剪枝**: 直接切片

$$
V_{\text{new}} = V_{\text{old}}[\text{keep\_indices}]
$$

**生长**: **永远不要初始化为零！**

$$
V_{\text{child}} = \text{Mean}(V_{\text{existing}})
$$

*原因*: Adam 的步长约为 $\eta / \sqrt{V}$。如果 $V \approx 0$，步长趋向无穷大，导致梯度爆炸。继承平均方差给新神经元一个"合理"的初始学习率。

---

## 4. 有丝分裂: 通过分裂的神经元生长

### 4.1 Net2Net 初始化

当通过分裂父神经元 $p$ 来生长神经元时:

$$
W_{\text{child}} = W_{\text{parent}}
$$

### 4.2 对称性破坏

纯复制会创建冗余神经元。我们添加正交噪声:

$$
W_{\text{child}} = W_{\text{parent}} + \epsilon \cdot \text{OrthogonalNoise}
$$

其中 $\epsilon$ 被缩放以保持输出范数:

$$
\epsilon = \text{noise\_scale} \cdot \frac{\|W_{\text{parent}}\|}{\|\text{noise}\|}
$$

典型 `noise_scale`: 0.01 - 0.1

### 4.3 偏置分裂

为在初始化时保持函数不变:

$$
b_{\text{parent,new}} = b_{\text{child}} = \frac{b_{\text{parent,old}}}{2}
$$

---

## 5. 分化健康指数 (DHI)

### 5.1 组成部分

有丝分裂后，我们跟踪分裂的神经元是否成功分化:

1. **余弦相似度**: 权重向量相似度

$$
\text{CosSim}(w_1, w_2) = \frac{w_1 \cdot w_2}{\|w_1\| \|w_2\|}
$$

2. **CKA**: 激活的中心核对齐

$$
\text{CKA}(A_1, A_2) = \frac{\text{HSIC}(A_1, A_2)}{\sqrt{\text{HSIC}(A_1, A_1) \cdot \text{HSIC}(A_2, A_2)}}
$$

3. **梯度散度**: 梯度方向的散度

$$
\text{GradDiv} = 1 - \text{CosSim}(\nabla w_1, \nabla w_2)
$$

### 5.2 DHI 公式

$$
\text{DHI} = \alpha(1 - |\text{CosSim}|) + \beta(1 - \text{CKA}) + \gamma \cdot \text{GradDiv}
$$

默认权重: $\alpha = 0.2, \beta = 0.5, \gamma = 0.3$

### 5.3 有效 DHI (EDHI)

EDHI 添加效用门控以惩罚低重要性的分化:

$$
\text{EDHI} = \text{DHI} \times \text{UtilityGate}
$$

其中 UtilityGate 是子神经元 Fisher 分数相对于层平均值的 sigmoid 函数。

---

## 6. 拓扑健康分数 (THS)

### 6.1 Fisher 熵

衡量神经元重要性分布的平衡性:

$$
H_{\text{FI}} = -\sum_i p_i \log(p_i)
$$

其中 $p_i = F_i / \sum_j F_j$

### 6.2 层熵

衡量跨层的平衡性:

$$
H_{\text{layer}} = -\sum_l q_l \log(q_l)
$$

其中 $q_l = \sum_{i \in l} F_i / \sum_j F_j$

### 6.3 THS 公式

$$
\text{THS} = w_1 \cdot \frac{H_{\text{FI}}}{\log(N)} + w_2 \cdot \frac{H_{\text{layer}}}{\log(L)} + w_3 \cdot \text{GFS}_{\min}
$$

其中:
- $N$ = 神经元总数
- $L$ = 层数
- $\text{GFS}_{\min}$ = 最小梯度流强度
- 默认权重: $w_1 = 0.5, w_2 = 0.3, w_3 = 0.2$

---

## 7. 三阶段进化策略

### 7.1 探索阶段 (训练的 0-30%)

- 高剪枝/生长率
- 激进的拓扑搜索
- 熵门控防止过度剪枝

### 7.2 收敛阶段 (训练的 30-80%)

- 使用余弦退火的中等速率
- 在探索和稳定性之间平衡

### 7.3 微调阶段 (训练的 80-100%)

- 非常低或零手术率
- 专注于权重优化
- 稳定最终拓扑

---

## 参考文献

1. Frankle, J., & Carbin, M. (2019). The Lottery Ticket Hypothesis. ICLR.
2. Evci, U., et al. (2020). Rigging the Lottery: Making All Tickets Winners. ICML.
3. Mocanu, D.C., et al. (2018). Scalable Training of Artificial Neural Networks with Adaptive Sparse Connectivity. Nature Communications.
4. Ash, J., & Adams, R.P. (2020). On Warm-Starting Neural Network Training. NeurIPS.

