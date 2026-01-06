# LNN ResNet 实现问题与解决方案完整记录

> 本文档详细记录了在 ResNet 架构上实现 LNN（Life Neural Network）三种进化策略过程中遇到的所有问题、踩过的坑以及解决方案。

## 目录

1. [项目概述](#1-项目概述)
2. [神经元级进化 (Life Strategy) 问题记录](#2-神经元级进化-life-strategy-问题记录)
3. [连接级进化 (Sparse Strategy) 问题记录](#3-连接级进化-sparse-strategy-问题记录)
4. [统一级进化 (Unified Strategy) 问题记录](#4-统一级进化-unified-strategy-问题记录)
5. [通用问题与解决方案](#5-通用问题与解决方案)
6. [性能对比与分析](#6-性能对比与分析)
7. [经验总结与最佳实践](#7-经验总结与最佳实践)

---

## 1. 项目概述

### 1.1 项目目标

在肺炎CT影像识别任务上验证 LNN 的三种进化策略：
- **神经元级进化 (Life)**：基于 Fisher 信息的 Filter 剪枝与生长
- **连接级进化 (Sparse)**：基于 Taylor 重要性的连接剪枝与生长
- **统一级进化 (Unified)**：连接级 + 神经元级协同进化

### 1.2 数据集

- COVID-19 肺炎CT影像数据集
- 3 类别：COVID / NORMAL / Viral_Pneumonia
- 训练集：3494 张，测试集：389 张

### 1.3 基础架构

- ResNet-50 (Bottleneck Block)
- 初始参数量：~23.5M
- 初始连接数：~23.5M

---

## 2. 神经元级进化 (Life Strategy) 问题记录

### 2.1 问题：CUDA 断言错误 - 类别数不匹配

**错误信息：**
```
CUDA error: device-side assert triggered
Assertion `t >= 0 && t < n_classes` failed
```

**原因分析：**
- 训练脚本 `--num-classes` 默认值为 2
- 实际数据集有 3 个类别
- 导致标签索引越界

**解决方案：**
```python
# 修改前
parser.add_argument('--num-classes', type=int, default=2)

# 修改后
parser.add_argument('--num-classes', type=int, default=3, 
    help='分类数（COVID/NORMAL/Viral_Pneumonia）')
```

**影响范围：** 所有三个训练脚本都需要修改

---

### 2.2 问题：AttributeError: should_evolve 方法不存在

**错误信息：**
```
AttributeError: 'AdaptiveEvolutionScheduler' object has no attribute 'should_evolve'
```

**原因分析：**
- `should_evolve` 是 `EvolutionManager` 的方法
- `AdaptiveEvolutionScheduler` 使用 `get_rates()` 返回 `EvolutionRates` 对象

**解决方案：**
```python
# 修改前
if evolution_scheduler.should_evolve(epoch):
    ...

# 修改后
rates = evolution_scheduler.get_rates(epoch)
if rates.enable_evolution:
    evolution_stats = model.evolve(
        optimizer,
        prune_ratio=rates.filter_prune_ratio,
        grow_ratio=rates.filter_grow_ratio
    )
```

---

### 2.3 问题：Fisher 重要性更新过慢

**现象：**
- 早期 epoch 的重要性评估不准确
- 导致重要 Filter 被错误剪枝

**原因分析：**
- EMA beta 设为 0.99，更新太慢
- 需要约 100 个 batch 才能反映真实重要性

**解决方案：**
```python
# FisherImportanceEvaluator
# 修改前
self.beta = 0.99

# 修改后
self.beta = 0.9  # 更快的重要性更新
```

---

## 3. 连接级进化 (Sparse Strategy) 问题记录

### 3.1 问题：BN 层维度不匹配导致崩溃

**错误信息：**
```
RuntimeError: running_mean should contain 2047 elements not 2048
```

**发生时机：** Epoch 4，在 `conv3.evolve()` 之后

**原因分析：**
```
SparseLifeBottleneck 结构：
conv1 (1x1) → BN1 → conv2 (3x3) → BN2 → conv3 (1x1) → BN3
                                              ↓
                                    被动死亡删除了1个Filter
                                              ↓
                                    BN3 期望 2047，实际 2048
```

**解决方案：**

方案1：在 Block 层级手动同步 BN
```python
def evolve_connections(self, optimizer, ...):
    # conv1/conv2 的被动死亡在 block 层处理
    s1 = self.conv1.evolve(optimizer, enable_passive_death=True)
    if s1.get('pruned_filters_passive', 0) > 0:
        dead_count, alive_indices = self.conv1.prune_dead_filters(optimizer)
        self.bn1.sync_prune_channels(alive_indices, optimizer)  # 同步BN
        self.conv2.prune_in_channels(optimizer, alive_indices)
    
    # conv3 禁用被动死亡（保持输出维度）
    s3 = self.conv3.evolve(optimizer, enable_passive_death=False)
```

方案2：在卷积层内部禁用被动死亡检测
```python
# SparseLifeConv2d.evolve()
def evolve(self, optimizer, ..., enable_passive_death=True):
    if enable_passive_death:
        # 检测被动死亡
        ...
    else:
        stats['pruned_filters_passive'] = 0  # 跳过
```

---

### 3.2 问题：连接重要性更新过慢

**现象：**
- 连接剪枝看起来"均匀分布"
- 每个 Filter 都失去差不多比例的连接

**原因分析：**
- EMA beta = 0.9 仍然太慢
- 重要性初始化为全 1，需要多轮才能分化

**解决方案：**
```python
# 修改前
self.beta = 0.9
self.connection_importance = torch.ones(...)

# 修改后
self.beta = 0.7  # 更激进的更新
self.connection_importance = connection_weights.abs().detach()  # 用权重初始化
```

---

## 4. 统一级进化 (Unified Strategy) 问题记录

### 4.1 问题：Filter 稀疏度始终为 0%

**现象：**
```
Epoch 30: Filter稀疏度: 0.0%  # 从未变化
```

**原因分析（多层问题）：**

**问题层1：Scheduler 设置错误**
```python
# 问题代码
evolution_scheduler = AdaptiveEvolutionScheduler(
    exploration_prune_ratio=args.filter_prune_ratio,  # 这是 0.0！
    ...
)
```

**问题层2：filter_prune_multiplier = 0**
```python
evolution_scheduler = AdaptiveEvolutionScheduler(
    filter_prune_multiplier=0.0,  # 导致 rates.filter_prune_ratio = 0
)
```

**解决方案：**
```python
evolution_scheduler = AdaptiveEvolutionScheduler(
    exploration_prune_ratio=args.connection_prune_ratio,  # 使用连接剪枝率
    filter_prune_multiplier=1.0,  # 启用 Filter 剪枝
)
```

---

### 4.2 问题：被动死亡永远不触发（概率问题）

**现象：**
- 即使连接稀疏度达到 80%，Filter 稀疏度仍为 0%
- 被动死亡从未触发

**原因分析：**
```
3×3 卷积 Filter 有 2304 个连接 (256 × 3 × 3)
全局剪枝率 11%，每个连接被保留概率 = 0.89
一个 Filter 全部连接被剪的概率 = 0.89^2304 ≈ 0 （永远不会发生）
```

**这是设计上的根本性矛盾：**
- 连接剪枝基于全局重要性，分布相对均匀
- 要求 Filter 所有连接死亡才删除，概率太低

---

### 4.3 问题：功能性死亡阈值导致雪崩效应

**尝试的解决方案：**
```python
# 引入功能性死亡阈值
death_threshold = 0.05  # 只要 95% 连接死亡就算死
```

**结果：灾难性雪崩**
```
Epoch 28: Filter稀疏度  0.0%
Epoch 29: Filter稀疏度 16.6%  # 突然跳升
Epoch 30: Filter稀疏度 32.8%  # 继续暴涨
...
Epoch 36: Filter稀疏度 74.2%  # 模型崩溃
准确率从 94.6% 暴跌到 82%
```

**原因分析：**
```
雪崩效应链式反应：
1. Filter A 死亡，其输出连接全部删除
2. 下游 Filter B 的输入连接减少
3. Filter B 达到死亡阈值
4. Filter B 死亡，继续传导...
```

---

### 4.4 最终解决方案：双主动剪枝 + 严格被动死亡

**设计原则：**
```
统一进化 = 连接剪枝(10%) + 保守Filter剪枝(1%) + 严格被动死亡(仅0连接)
              ↓                    ↓                      ↓
           主力压缩           粗粒度补充               兜底机制
```

**实现代码：**
```python
def evolve(self, optimizer, filter_prune_ratio, ...):
    # 1. 连接剪枝（主力）
    stats = self.conv.prune_connections(optimizer, connection_prune_ratio)
    
    # 2. 保守 Filter 剪枝（辅助）
    if filter_prune_ratio > 0:
        conservative_ratio = filter_prune_ratio * 0.1  # 只用 1/10
        self._prune_mid_filters_conservative(optimizer, conservative_ratio)
    
    # 3. 严格被动死亡 + 数量限制
    death_stats = self._sync_passive_filter_death(
        optimizer,
        death_threshold=0.0,  # 严格：只有0连接才死
        max_deaths=int(self.conv2.out_channels * 0.02)  # 最多删2%
    )
```

---

### 4.5 问题：Filter 生长永远不触发

**现象：**
```
Epoch 20: 神经元生长: +0  # 始终为0
```

**原因分析：**
```python
# 问题代码
if filter_grow_ratio > 0 and stats['passive_filter_deaths'] > 0:
    # passive_filter_deaths 一直是 0，所以永远不生长
    grow_stats = self._grow_mid_filters(optimizer, filter_grow_ratio)
```

**解决方案：**
```python
# 修改为：主动剪枝也触发生长
total_filter_pruned = filter_pruned + stats.get('passive_filter_deaths', 0)
if filter_grow_ratio > 0 and total_filter_pruned > 0:
    grow_stats = self._grow_mid_filters(optimizer, filter_grow_ratio)
```

---

### 4.6 问题：日志不显示生长信息

**现象：**
- 训练日志只显示剪枝信息
- 无法确认生长功能是否工作

**解决方案：**
```python
# 提取生长统计
grown_connections = 0
grown_filters = 0
if evolution_stats:
    for layer_stats in evolution_stats.values():
        if isinstance(layer_stats, dict):
            grown_connections += layer_stats.get('grown_connections', 0)
            grown_filters += layer_stats.get('mid_channel_grown', 0)

# 输出完整信息
print(f"  神经元: 当前{count} (累计剪枝: {x}%, 本轮生长: +{grown_filters})")
print(f"  连接: 当前{count} (累计剪枝: {x}%, 本轮生长: +{grown_connections})")
print(f"  本轮进化率: Filter剪枝/生长={p}%/{g}%, 连接剪枝/生长={p}%/{g}%")
```

---

## 5. 通用问题与解决方案

### 5.1 优化器状态迁移问题

**问题描述：**
- 剪枝/生长后，优化器状态（Adam 的 exp_avg, exp_avg_sq）维度不匹配
- 导致训练不稳定或崩溃

**解决方案：**
```python
def _migrate_prune_state(self, optimizer, old_param, new_param, keep_indices):
    """剪枝后迁移优化器状态"""
    for group in optimizer.param_groups:
        for p in group['params']:
            if p is old_param:
                state = optimizer.state.get(p, {})
                if 'exp_avg' in state:
                    new_state = {
                        'step': state['step'],
                        'exp_avg': state['exp_avg'][keep_indices],
                        'exp_avg_sq': state['exp_avg_sq'][keep_indices]
                    }
                    del optimizer.state[p]
                    optimizer.state[new_param] = new_state
                break

def _init_new_param_state(self, optimizer, param, start_idx):
    """生长后初始化新参数的优化器状态"""
    for group in optimizer.param_groups:
        for p in group['params']:
            if p is param:
                state = optimizer.state.get(p, {})
                if 'exp_avg' in state:
                    n_new = param.numel() - start_idx
                    state['exp_avg'] = torch.cat([
                        state['exp_avg'],
                        torch.zeros(n_new, device=param.device)
                    ])
                    state['exp_avg_sq'] = torch.cat([
                        state['exp_avg_sq'],
                        torch.zeros(n_new, device=param.device)
                    ])
                break
```

---

### 5.2 ResNet 跳跃连接维度同步

**问题描述：**
- Bottleneck Block 有 downsample 层
- 主路径剪枝后，跳跃连接维度不匹配

**解决方案：**
```python
class UnifiedLifeBottleneck(nn.Module):
    def evolve(self, optimizer, ...):
        # 主路径进化
        stats = self._evolve_main_path(optimizer, ...)
        
        # 同步 downsample（如果存在）
        if self.downsample is not None:
            # downsample 的输出必须与 conv3 的输出匹配
            # 不能单独剪枝 downsample
            pass
```

**设计决策：**
- 不对 `conv3` 进行主动剪枝（保持 Block 输出维度）
- `downsample` 层保持与输入/输出维度同步

---

### 5.3 显存管理

**问题描述：**
- 进化操作中创建大量临时张量
- 显存逐渐累积，最终 OOM

**解决方案：**
```python
# 在进化后清理显存
if torch.cuda.is_available():
    torch.cuda.empty_cache()

# 使用 torch.no_grad() 避免梯度追踪
@torch.no_grad()
def evolve(self, optimizer, ...):
    ...

# 及时删除不需要的张量
del old_weights, temp_tensor
```

---

## 6. 性能对比与分析

### 6.1 实验结果

| 策略 | 最佳准确率 | 最终压缩比 | 训练稳定性 |
|-----|----------|----------|----------|
| 神经元级 (Life) | 96.9% | ~10x | ⭐⭐⭐⭐⭐ |
| 连接级 (Sparse) | 98.2% | ~12x | ⭐⭐⭐⭐⭐ |
| 统一级 (Unified) | 94.6% | ~7.6x | ⭐⭐⭐ |

### 6.2 统一级进化效果不佳的原因分析

1. **协同复杂度高**
   - 连接剪枝和 Filter 剪枝存在相互干扰
   - 被动死亡机制难以控制

2. **超参数敏感**
   - 需要平衡 4 个剪枝/生长率
   - 死亡阈值难以设定

3. **级联效应风险**
   - Filter 死亡会影响下游层
   - 雪崩效应难以预防

---

## 7. 经验总结与最佳实践

### 7.1 开发建议

1. **分步验证**
   - 先单独验证连接剪枝
   - 再单独验证 Filter 剪枝
   - 最后组合测试

2. **保守参数**
   - 初始使用低剪枝率
   - 验证稳定后逐步提高

3. **完善日志**
   - 输出所有进化统计
   - 包括剪枝数、生长数、当前比率

### 7.2 调参建议

```python
# 推荐的保守配置
AdaptiveEvolutionScheduler(
    exploration_prune_ratio=0.10,   # 探索期剪枝率
    exploration_grow_ratio=0.08,    # 探索期生长率
    min_prune_ratio=0.02,           # 收敛期最低剪枝率
    min_grow_ratio=0.01,            # 收敛期最低生长率
    filter_prune_multiplier=1.0,    # 启用 Filter 剪枝
)

# Block 级保守配置
conservative_prune_ratio = filter_prune_ratio * 0.1  # 实际只用 1/10
max_deaths_per_epoch = int(out_channels * 0.02)      # 最多删 2%
```

### 7.3 后续研究方向

1. **自适应死亡阈值**
   - 根据网络状态动态调整
   - 避免雪崩效应

2. **Filter 感知的连接剪枝**
   - 优先剪枝弱 Filter 的连接
   - 加速目标 Filter 的被动死亡

3. **异步进化策略**
   - 不同层使用不同进化率
   - 避免同时删除过多神经元

---

## 更新日志

| 日期 | 更新内容 |
|-----|---------|
| 2026-01-06 | 创建文档，记录所有问题和解决方案 |


