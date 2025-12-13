# 术语表

LNN (Life Neural Network) 框架中使用的术语综合词汇表。

---

## 核心概念

### 物理剪枝 (Physical Pruning)
真正从权重矩阵中删除行/列，而非使用掩码。与保留所有权重在内存中的掩码剪枝不同，物理剪枝实现真正的内存减少。

```
掩码剪枝:    Weight[100, 100] + Mask → 内存中仍有 10,000 个权重
物理剪枝:   Weight[100, 100] → Weight[70, 80] → 仅 5,600 个权重！
```

### 物理稀疏性 (Physical Sparsity)
权重张量中实际参数更少的特性，与"逻辑稀疏性"（零值被存储但未移除）相对。

### 动态彩票假说 (Dynamic Lottery Ticket Hypothesis)
LNN 对原始彩票假说的扩展。我们不需要从大的"奖池"（大网络）开始，而是可以在训练期间动态搜索拓扑空间，让小网络"生长"和"迁移"到中奖彩票配置。

---

## 进化操作

### 有丝分裂 (Mitosis)
通过分裂活跃的父神经元来创建新神经元的过程。子神经元继承父神经元的权重，并添加小的正交扰动以打破对称性。

$$W_{\text{child}} = W_{\text{parent}} + \epsilon \cdot \text{OrthogonalNoise}$$

### 手术 (Surgery)
在训练期间对网络进行的结构修改（剪枝和/或生长）的统称。

### 愈合期 (Healing Phase)
手术后不允许结构变化的恢复期。这给优化器时间来适应新的参数空间。推荐持续时间：100-500 步。

### 级联同步 (Cascade Synchronization)
维度变化通过连接层自动传播。当层 A 的输出维度改变时，层 B 的输入维度自动调整。

---

## 重要性指标

### Fisher 信息量 (Fisher Information)
衡量神经元对损失曲率影响的二阶指标。近似为：

$$I_i \approx (g_i \cdot z_i)^2$$

其中 $g_i$ 是梯度，$z_i$ 是激活值。

### Fisher 熵 (Fisher Entropy)
所有神经元 Fisher 分数分布的熵。衡量重要性分布的均匀程度。

$$H_{\text{FI}} = -\sum_i p_i \log(p_i), \quad p_i = \frac{I_i}{\sum_j I_j}$$

- **高熵 (> 0.8)**：存在大量冗余神经元
- **低熵 (< 0.3)**：网络过于稀疏
- **最优 (0.4-0.7)**：健康分布

### 多尺度 Fisher 跟踪 (Multi-Scale Fisher Tracking)
在多个时间尺度（短期 β=0.9，长期 β=0.999）跟踪 Fisher 分数，以做出更稳健的剪枝决策。

---

## 健康度指标

### DHI（分化健康指数）
衡量有丝分裂后父神经元和子神经元之间的几何散度。

$$\text{DHI} = \alpha(1 - |\text{CosSim}|) + \beta(1 - \text{CKA}) + \gamma \cdot \text{GradDiv}$$

- **CosSim**：权重向量的余弦相似度
- **CKA**：激活的中心核对齐
- **GradDiv**：梯度方向散度

### EDHI（有效分化健康指数）
DHI 乘以效用门控，惩罚低重要性的分化。

$$\text{EDHI} = \text{DHI} \times \text{UtilityGate}$$

UtilityGate 是子神经元 Fisher 分数相对于层平均值的 sigmoid 函数。

### 效用门控 (Utility Gate)
基于 sigmoid 的门控机制，评估神经元是否对损失有意义地贡献。

$$\text{UtilityGate} = \text{Sigmoid}\left(\frac{\text{Fisher}_{child} - \text{Baseline}}{\tau}\right)$$

### THS（拓扑健康分数）
评估整体网络健康度的综合指标。

$$\text{THS} = w_1 \cdot \frac{H_{\text{FI}}}{\log(N)} + w_2 \cdot \frac{H_{\text{layer}}}{\log(L)} + w_3 \cdot \text{GFS}_{\min}$$

- THS > 0.5：健康
- THS < 0.4：检测到结构问题

### GFS（梯度流强度）
衡量通过每层流动的梯度大小。低 GFS 表示梯度消失。

---

## 架构组件

### Life 层 (Life Layers)
支持训练期间物理调整大小的自定义 PyTorch 模块（`LifeLinear`、`LifeConv2d`、`LifeBatchNorm2d`）。

### LifeAdapter（适配器）
在残差连接中使用的强制 1×1 卷积投影层。确保主分支大小改变时的维度兼容性。

```python
# 在 ResNet 中: y = adapter(x) + F(x)
# Adapter 自动调整以匹配 F(x) 的输出维度
```

### EvolutionaryOptimizer（进化优化器包装器）
协调所有稀疏层的剪枝/生长、管理层依赖关系并处理优化器状态迁移的中央控制器。

### OptimizerPatcher（优化器补丁工具）
当参数形状改变时迁移优化器内部状态（动量、方差）的工具。

---

## 训练阶段

### 预热阶段 (Warmup Phase)
初始训练期（通常 3-5 个 epoch），不进行手术。允许权重收敛并积累准确的 Fisher 统计信息。

### 探索阶段 (Exploration Phase)
早期训练阶段（0-30%），具有高剪枝/生长率。网络积极搜索良好的拓扑结构。

### 收敛阶段 (Convergence Phase)
中期训练阶段（30-80%），使用余弦退火的中等速率。平衡探索和稳定性。

### 微调阶段 (Fine-tuning Phase)
最终训练阶段（80-100%），手术率非常低或为零。专注于固定拓扑下的权重优化。

### 冷却阶段 (Cooldown Phase)
最后几个 epoch，完全停止进化，允许纯粹的权重微调。

---

## 分析工具

### RCC（层间耦合分析器）
使用以下指标分析层之间的信息流：
- **FSR（前向信号比）**：输出范数 / 输入范数
- **BSR（反向信号比）**：梯度输入范数 / 梯度输出范数
- **IO-Corr**：输入和输出之间的余弦相似度

### 分化黑名单 (Differentiation Blacklist)
有丝分裂后分化失败的神经元列表。这些神经元在剪枝时被优先考虑。

---

## 优化器概念

### 动量迁移 (Momentum Migration / exp_avg)
剪枝时：切片保留索引。生长时：初始化为 0（新神经元没有梯度历史）。

### 方差迁移 (Variance Migration / exp_avg_sq)
剪枝时：切片保留索引。生长时：**永远不要初始化为零** — 使用层平均方差以防止梯度爆炸。

$$V_{\text{child}} = \text{Mean}(V_{\text{existing}})$$

### Adam 方差陷阱 (Adam Variance Trap)
如果方差 ≈ 0，Adam 的步长 → ∞，导致梯度爆炸。这就是为什么新神经元必须继承平均方差。

---

## 快速参考表

| 术语 | 全称 | 描述 |
|------|------|------|
| **DHI** | 分化健康指数 | 有丝分裂后的几何散度 |
| **EDHI** | 有效分化健康指数 | DHI × UtilityGate |
| **THS** | 拓扑健康分数 | 综合网络健康度指标 |
| **GFS** | 梯度流强度 | 每层梯度大小 |
| **FSR** | 前向信号比 | 输出/输入大小比率 |
| **BSR** | 反向信号比 | 梯度流比率 |
| **CKA** | 中心核对齐 | 激活模式相似度 |
| **EMA** | 指数移动平均 | 分数平滑技术 |

---

## 另请参阅

- [数学基础](mathematical_foundations-zh.md) - 详细公式
- [高级优化](advanced_optimization-zh.md) - 优化策略
- [API 参考](../api_reference/index-zh.md) - 完整 API 文档

