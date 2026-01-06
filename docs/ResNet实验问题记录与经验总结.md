# LNN ResNet 实验问题记录与经验总结

> 本文档记录了在 ResNet 架构上实现 LNN 三种进化策略（神经元级、连接级、统一级）过程中遇到的问题、解决方案以及经验教训。

## 目录

1. [实验概述](#1-实验概述)
2. [神经元级进化 (LifeResNet) 实验记录](#2-神经元级进化-liferesnet-实验记录)
3. [连接级进化 (SparseLifeResNet) 实验记录](#3-连接级进化-sparseliferesnet-实验记录)
4. [统一级进化 (UnifiedLifeResNet) 实验记录](#4-统一级进化-unifiedliferesnet-实验记录)
5. [问题思考：为什么统一级进化效果不如单独进化？](#5-问题思考为什么统一级进化效果不如单独进化)
6. [核心经验与最佳实践](#6-核心经验与最佳实践)

---

## 1. 实验概述

### 1.1 实验目标

验证 LNN（Life Neural Network）三种进化策略在 ResNet-50 上的效果：

| 策略 | 进化粒度 | 核心机制 |
|-----|---------|---------|
| Life | 神经元级 | Fisher 重要性 → Filter 剪枝/生长 |
| Sparse | 连接级 | Taylor 重要性 → 连接剪枝/生长 |
| Unified | 双级协同 | 连接剪枝 + 被动Filter死亡 + 生长 |

### 1.2 实验环境

- 数据集：肺炎CT影像（3类：COVID/NORMAL/Viral_Pneumonia）
- 模型：ResNet-50 (Bottleneck Block)
- 初始参数：~23.5M

---

## 2. 神经元级进化 (LifeResNet) 实验记录

### 2.1 实现架构

```
LifeConv2d → LifeBN → LifeBottleneck → LifeResNet
```

### 2.2 遇到的问题

#### 问题 2.2.1：类别数配置错误

**错误信息：**
```
CUDA error: device-side assert triggered
Assertion `t >= 0 && t < n_classes` failed
```

**原因：** `--num-classes` 默认值为 2，实际数据集有 3 个类别

**解决：** 修改默认值为 3

#### 问题 2.2.2：进化调度器 API 错误

**错误信息：**
```
AttributeError: 'AdaptiveEvolutionScheduler' object has no attribute 'should_evolve'
```

**原因：** 混淆了 `EvolutionManager` 和 `AdaptiveEvolutionScheduler` 的接口

**解决：** 使用 `rates = scheduler.get_rates(epoch); if rates.enable_evolution: ...`

#### 问题 2.2.3：Fisher 重要性更新太慢

**现象：** 早期 epoch 剪枝不准确，重要 Filter 被错误删除

**原因：** EMA beta=0.99 导致重要性更新需要约 100 batch

**解决：** 将 beta 改为 0.9

### 2.3 实验结果

- 最佳准确率：96.9%
- 压缩比：~10x
- 稳定性：⭐⭐⭐⭐⭐

---

## 3. 连接级进化 (SparseLifeResNet) 实验记录

### 3.1 实现架构

```
SparseLifeConv2d → SparseLifeBN → SparseLifeBottleneck → SparseLifeResNet
                  (COO 稀疏格式)
```

### 3.2 遇到的问题

#### 问题 3.2.1：BN 层维度不匹配崩溃

**错误信息：**
```
RuntimeError: running_mean should contain 2047 elements not 2048
```

**发生时机：** Epoch 4，`conv3.evolve()` 触发被动死亡后

**原因分析：**
```
Bottleneck 结构：
conv1 → BN1 → conv2 → BN2 → conv3 → BN3
                              ↓
                    被动死亡删除 1 个 Filter
                              ↓
                    BN3 维度未同步（期望 2047，实际 2048）
```

**解决方案：**
1. conv3 禁用被动死亡（保持输出维度稳定）
2. conv1/conv2 的被动死亡在 Block 级别手动同步 BN

```python
# conv3 禁用被动死亡
s3 = self.conv3.evolve(optimizer, enable_passive_death=False)

# conv1/conv2 在 Block 层同步
if s1.get('pruned_filters_passive', 0) > 0:
    _, alive_indices = self.conv1.prune_dead_filters(optimizer)
    self.bn1.sync_prune_channels(alive_indices, optimizer)
    self.conv2.prune_in_channels(optimizer, alive_indices)
```

#### 问题 3.2.2：连接剪枝看起来"均匀"

**现象：** 每个 Filter 都失去差不多比例的连接

**原因：** 重要性 EMA beta=0.9 仍太慢，且初始化为全 1

**解决：** beta 改为 0.7，用 `|weight|` 初始化重要性

### 3.3 实验结果

- 最佳准确率：98.2%
- 压缩比：~12x
- 稳定性：⭐⭐⭐⭐⭐

---

## 4. 统一级进化 (UnifiedLifeResNet) 实验记录

### 4.1 实现架构

```
UnifiedLifeConv2d → UnifiedLifeBN → UnifiedLifeBottleneck → UnifiedLifeResNet
   (连接级 COO)      (神经元同步)     (双级协同进化)
```

### 4.2 遇到的问题（最复杂）

#### 问题 4.2.1：Filter 稀疏度始终为 0%

**现象：** 50 个 epoch 后，Filter 稀疏度仍为 0%

**原因层次：**

| 层级 | 问题 | 修复 |
|-----|------|------|
| 训练脚本 | `filter_prune_ratio` 传错参数 | 使用 `connection_prune_ratio` |
| Scheduler | `filter_prune_multiplier=0.0` | 改为 `1.0` |
| Block | 只有被动死亡，无主动剪枝 | 添加保守主动剪枝 |

#### 问题 4.2.2：被动死亡永远不触发（概率陷阱）

**现象：** 连接稀疏度 80%，但 Filter 稀疏度 0%

**数学分析：**
```
3×3 卷积 Filter 有 2304 个连接
全局剪枝率 11%，保留概率 = 0.89
Filter 全部连接被剪概率 = 0.89^2304 ≈ 0

结论：严格的"0 连接才死亡"条件永远不会满足！
```

#### 问题 4.2.3：功能性死亡阈值导致雪崩

**尝试：** 引入 `death_threshold=0.05`（95% 连接死亡即删除）

**结果：灾难性雪崩**
```
Epoch 28 → 29: Filter 稀疏度 0% → 16.6%
Epoch 29 → 30: Filter 稀疏度 16.6% → 32.8%
Epoch 36: Filter 稀疏度达到 74.2%，准确率从 94.6% 暴跌至 82%
```

**雪崩机制：**
```
Filter A 死亡 → 输出连接删除 → 下游 Filter B 输入减少 
→ Filter B 达到死亡阈值 → Filter B 死亡 → 继续传导...
```

#### 问题 4.2.4：生长功能不工作

**现象：** 日志显示 `生长: +0`

**原因：** 生长条件只检查 `passive_filter_deaths > 0`

**解决：** 改为 `total_pruned = active_pruned + passive_deaths`

### 4.3 最终解决方案

**双主动剪枝 + 严格被动死亡 + 数量限制：**

```python
# 1. 连接剪枝（主力）- 10%
stats = self.conv.prune_connections(optimizer, 0.10)

# 2. 保守 Filter 剪枝（辅助）- 只用 1%
if filter_prune_ratio > 0:
    conservative_ratio = filter_prune_ratio * 0.1
    self._prune_mid_filters_conservative(optimizer, conservative_ratio)

# 3. 严格被动死亡 + 数量限制
death_stats = self._sync_passive_filter_death(
    optimizer,
    death_threshold=0.0,  # 严格模式
    max_deaths=int(channels * 0.02)  # 每次最多删 2%
)
```

### 4.4 实验结果

- 最佳准确率：94.6%
- 压缩比：~7.6x
- 稳定性：⭐⭐⭐

---

## 5. 问题思考：为什么统一级进化效果不如单独进化？

### 5.1 核心矛盾

| 维度 | 神经元级进化 | 连接级进化 | 统一级进化 |
|-----|------------|----------|----------|
| 剪枝粒度 | 粗（整个 Filter） | 细（单个连接） | 混合 |
| 决策依据 | Filter 重要性 | 连接重要性 | 两者协调 |
| 维度同步 | 自动 | 需手动 | 复杂 |
| 副作用 | 无 | 被动死亡 | 级联效应 |

### 5.2 根本原因分析

#### 5.2.1 被动死亡机制的固有缺陷

**问题：** LNN 原则要求"只有当神经元所有连接都死亡时才删除神经元"

**现实困境：**
- 严格模式（0 连接）：概率几乎为 0，永远不触发
- 宽松模式（阈值）：容易雪崩，导致大量神经元死亡

**本质矛盾：** 连接剪枝是全局基于重要性的，分布相对均匀，很难让某个 Filter 的所有连接都被剪掉。

#### 5.2.2 协同优化的超参数敏感性

**统一进化需要平衡 6+ 个超参数：**
1. `connection_prune_ratio`
2. `connection_grow_ratio`
3. `filter_prune_ratio`
4. `filter_grow_ratio`
5. `death_threshold`
6. `max_deaths_per_epoch`

**对比单独进化只需 2 个：** `prune_ratio` 和 `grow_ratio`

#### 5.2.3 级联效应风险

```
Filter 死亡 → 影响下游层输入 → 下游 Filter 功能受损 
→ 可能触发更多死亡 → 网络容量急剧下降
```

**单独进化没有这个问题：**
- 神经元级：直接基于重要性剪枝，无级联
- 连接级：只剪连接，不删神经元，无级联

### 5.3 可能的改进方向

1. **自适应死亡阈值**
   - 根据网络状态动态调整
   - 使用强化学习优化阈值策略

2. **Filter 感知的连接剪枝**
   - 优先剪枝弱 Filter 的连接
   - 让目标 Filter 更快达到死亡条件

3. **异步进化策略**
   - 连接剪枝和 Filter 剪枝交替进行
   - 给网络恢复时间

4. **知识蒸馏辅助**
   - 使用原始网络指导进化
   - 减少进化过程中的性能损失

---

## 6. 核心经验与最佳实践

### 6.1 开发阶段

1. **分步验证**：先单独验证每种进化机制，再组合
2. **完善日志**：输出所有进化统计（剪枝数、生长数、比率）
3. **保守起步**：使用低剪枝率，验证稳定后再提高

### 6.2 调参建议

```python
# 推荐配置
AdaptiveEvolutionScheduler(
    exploration_prune_ratio=0.10,
    exploration_grow_ratio=0.08,
    min_prune_ratio=0.02,
    min_grow_ratio=0.01,
    filter_prune_multiplier=1.0,  # 启用 Filter 剪枝
)

# Block 级保守配置
conservative_ratio = prune_ratio * 0.1  # 只用 1/10
max_deaths = int(channels * 0.02)       # 最多删 2%
```

### 6.3 架构设计原则

1. **维度同步必须在 Block 层处理**
2. **conv3（输出层）禁用被动死亡**
3. **优化器状态必须正确迁移**

### 6.4 踩坑清单

| 坑 | 症状 | 解决 |
|---|------|------|
| 类别数错误 | CUDA 断言失败 | 检查 num_classes 参数 |
| API 混淆 | AttributeError | 区分 Manager/Scheduler |
| BN 不同步 | running_mean 维度错误 | Block 级同步 |
| 被动死亡失效 | Filter 稀疏度 0% | 添加保守主动剪枝 |
| 雪崩效应 | 准确率暴跌 | 严格阈值 + 数量限制 |
| 生长不触发 | 生长数始终 0 | 检查触发条件 |

---

## 更新日志

| 日期 | 内容 |
|-----|------|
| 2026-01-06 | 创建文档，完整记录三种策略的实验问题 |


