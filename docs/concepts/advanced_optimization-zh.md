# 高级优化策略

本文档涵盖使用 LNN 训练动态稀疏网络的高级优化策略，包括优化器状态迁移、愈合阶段和多尺度 Fisher 跟踪。

---

## 1. 优化器状态迁移策略

### 1.1 为什么状态迁移很重要

在动态网络中，不正确处理优化器状态而改变参数形状会导致:

- **RuntimeError**: 参数与优化器状态之间的形状不匹配
- **训练不稳定**: 突然的损失尖峰或 NaN 值
- **梯度爆炸**: 特别是当 Adam 的方差初始化不当时

### 1.2 动量 (exp_avg) 迁移

| 操作 | 策略 | 原因 |
|-----------|----------|-----------|
| **剪枝** | 切片保留索引 | 保留累积的梯度历史 |
| **生长** | 初始化为 0 | 新神经元没有梯度历史 |

```python
# 剪枝动量
momentum_new = momentum_old[keep_indices]

# 生长动量
momentum_child = torch.zeros(n_new)
```

### 1.3 方差 (exp_avg_sq) 迁移 [关键]

| 操作 | 策略 | 原因 |
|-----------|----------|-----------|
| **剪枝** | 切片保留索引 | 保留学习率校准 |
| **生长** | 初始化为层平均值 | 防止梯度爆炸 |

**警告**: 永远不要将方差初始化为零！

```python
# 剪枝方差
variance_new = variance_old[keep_indices]

# 生长方差 - 关键
layer_mean_variance = variance_old.mean()
variance_child = torch.full((n_new,), layer_mean_variance)
```

**数学依据**:
- Adam 步长 ≈ η / √V
- 如果 V ≈ 0，步长 → ∞
- 平均方差给出"合理"的初始学习率

---

## 2. 愈合阶段策略

### 2.1 目的

每次结构变化（手术）后，损失景观都会改变。愈合阶段允许优化器适应新的参数空间。

### 2.2 配置

| 参数 | 推荐值 | 描述 |
|-----------|-------------------|-------------|
| 持续时间 | 100-500 步 | 取决于手术规模 |
| 学习率 | 当前 LR 的 50% | 逐步恢复 |
| 手术 | **禁止** | 不进行剪枝或生长 |
| EDHI 评估 | **暂停** | 允许自由探索 |

### 2.3 实现

```python
class HealingPhaseController:
    def __init__(self, duration=200):
        self.duration = duration
        self.healing_until = 0
    
    def trigger_healing(self, current_step):
        self.healing_until = current_step + self.duration
    
    def is_healing(self, current_step):
        return current_step < self.healing_until
    
    def get_lr_multiplier(self, current_step):
        if not self.is_healing(current_step):
            return 1.0
        # 从 0.5 到 1.0 线性预热
        progress = (current_step - (self.healing_until - self.duration)) / self.duration
        return 0.5 + 0.5 * progress
```

---

## 3. 多尺度 Fisher 跟踪

### 3.1 动机

单尺度 Fisher 分数存在噪声。多尺度跟踪提供:
- **短期**: 近期重要性趋势 (β = 0.9)
- **长期**: 稳定的重要性估计 (β = 0.999)
- **方差**: 剪枝决策的稳定性指标

### 3.2 更新公式

```python
# 短期 EMA（响应式）
F_short = β_short * F_short + (1 - β_short) * F_current

# 长期 EMA（稳定）
F_long = β_long * F_long + (1 - β_long) * F_current

# 方差的二阶矩
M2 += (F_current - F_long) ** 2
```

### 3.3 双门控剪枝

只剪枝持续不重要的神经元:

```python
def should_prune(neuron_idx, threshold_short=0.01, threshold_long=0.01):
    # 短期和长期都必须低
    return (
        F_short[neuron_idx] < threshold_short and
        F_long[neuron_idx] < threshold_long
    )
```

这可以防止剪枝以下神经元:
- 临时不活跃的（突发激活模式）
- 最近被剪枝邻居影响的（级联效应）

---

## 4. 分化失败黑名单

### 4.1 检测标准

如果满足以下条件，神经元对被标记为"分化失败":
1. 跟踪持续时间超过（有丝分裂后 200+ 步）
2. 平均 EDHI < 阈值（默认: 0.4）
3. 不在预热保护期

### 4.2 黑名单管理

```python
class DifferentiationBlacklist:
    def __init__(self):
        self.blacklisted = set()  # (layer_idx, neuron_idx)
    
    def add_failed_pair(self, layer_idx, parent_idx, child_idx):
        # 父神经元和子神经元都被列入黑名单
        self.blacklisted.add((layer_idx, parent_idx))
        self.blacklisted.add((layer_idx, child_idx))
    
    def get_pruning_priority_boost(self, layer_idx, neuron_idx):
        # 黑名单神经元在剪枝中获得优先级
        return 10.0 if (layer_idx, neuron_idx) in self.blacklisted else 1.0
```

### 4.3 原因

分化失败表明:
- 该位置的特征空间已饱和
- 那里的更多容量是浪费的
- 两个神经元都应被剪枝（不只是一个）

---

## 5. 基于熵的手术门控

### 5.1 Fisher 熵门控

通过监控重要性分布来防止过度剪枝:

```python
def entropy_gate(fisher_entropy, max_entropy, threshold=0.3):
    """
    如果网络已经非常稀疏则阻止手术
    （低熵 = 重要神经元很少）
    """
    normalized_entropy = fisher_entropy / max_entropy
    return normalized_entropy > threshold
```

### 5.2 层熵平衡

确保所有层都有意义地贡献:

```python
def layer_entropy_gate(layer_entropy, num_layers, threshold=0.5):
    """
    如果层重要性不平衡则阻止手术
    """
    max_layer_entropy = np.log(num_layers)
    normalized = layer_entropy / max_layer_entropy
    return normalized > threshold
```

---

## 6. 自适应速率调度

### 6.1 余弦退火

```python
def cosine_rate(epoch, total_epochs, base_rate, min_rate=0.0):
    """从 base_rate 到 min_rate 的余弦衰减"""
    progress = epoch / total_epochs
    return min_rate + 0.5 * (base_rate - min_rate) * (1 + np.cos(np.pi * progress))
```

### 6.2 阶段感知速率

| 阶段 | 剪枝率 | 生长率 | 频率 |
|-------|------------|-----------|-----------|
| 探索 | 15% | 10% | 每 100 步 |
| 收敛 | 10% → 3% | 5% → 1% | 每 200 步 |
| 微调 | 0% | 0% | 无 |

### 6.3 熵调整速率

```python
def adjusted_prune_rate(base_rate, entropy_ratio):
    """
    熵越高 = 剪枝空间越大
    熵越低 = 越保守
    """
    # 按熵比率（0 到 1）缩放速率
    return base_rate * entropy_ratio
```

---

## 7. 最佳实践总结

### 7.1 应该做的

✅ 手术期间始终迁移优化器状态  
✅ 生长时使用平均方差，永远不用零  
✅ 手术后强制执行愈合阶段  
✅ 使用多尺度 Fisher 进行稳定剪枝  
✅ 整个训练过程中监控 THS  
✅ 从预热阶段开始（不进行手术）

### 7.2 不应该做的

❌ 将新方差初始化为零（梯度爆炸）  
❌ 为子神经元继承父动量（幽灵梯度）  
❌ 在愈合阶段剪枝  
❌ 忽略分化失败  
❌ 在最终微调阶段应用手术

---

## 参考文献

- LNN 核心算法规范 v2.5
- LNN 架构白皮书
- PyTorch Adam 实现

