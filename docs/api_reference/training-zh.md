# API 参考: 训练

动态稀疏网络进化的训练工具。

---

## EvolutionaryOptimizer

动态稀疏训练的中央控制器。

```python
class EvolutionaryOptimizer:
    """
    协调剪枝/生长的进化优化器包装器。
    
    管理:
        - 基于 Fisher 重要性的全局剪枝决策
        - 通过有丝分裂（神经元分裂）的全局生长
        - 级联同步的层依赖链
        - 手术期间的优化器状态迁移
    
    Args:
        optimizer: PyTorch 优化器（Adam、SGD 等）
        model: 包含 Life 层的模型
        fisher_beta: Fisher 分数的 EMA 衰减（默认: 0.99）
    
    Example:
        >>> optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        >>> evo = EvolutionaryOptimizer(optimizer, model)
        >>> 
        >>> # 注册依赖
        >>> evo.chain_layers(model.layer1, model.layer2)
        >>> evo.attach_hooks()
        >>> 
        >>> # 训练循环
        >>> for epoch in range(100):
        ...     for batch in dataloader:
        ...         evo.zero_grad()
        ...         output = model(batch)
        ...         loss.backward()
        ...         evo.step()
        ...     
        ...     # epoch 结束时手术
        ...     evo.prune_global(prune_ratio=0.1)
    """
```

### 方法

#### `chain_layers(prev_layer, next_layer)`

注册层之间的顺序依赖。

```python
evo.chain_layers(model.conv1, model.conv2)
```

**效果**: 当 prev_layer 剪枝输出时，next_layer 自动剪枝对应的输入。

#### `register_bn(layer, bn)`

注册 BatchNorm 依赖。

```python
evo.register_bn(model.conv1, model.bn1)
```

#### `register_adapter(layer, adapter)`

为残差连接注册适配器。

```python
evo.register_adapter(block.conv2, block.adapter)
```

**注意**: layer (conv2) 是主层 (MASTER)，adapter 是从属层 (SLAVE)。

#### `attach_hooks()`

为所有 Life 层附加 Fisher 重要性钩子。

```python
evo.attach_hooks()
# 现在 Fisher 分数将在反向传播期间累积
```

#### `detach_hooks()`

移除 Fisher 重要性钩子。

```python
evo.detach_hooks()
```

#### `prune_global(prune_ratio)`

基于 Fisher 重要性全局剪枝神经元。

| 参数 | 类型 | 描述 |
|-----------|------|-------------|
| `prune_ratio` | `float` | 要剪枝的神经元比例 (0.0-1.0) |

**返回**: 包含以下键的 `dict`:
- `total_pruned`: 剪枝的神经元总数
- `per_layer`: 将层名映射到剪枝数量的字典

```python
stats = evo.prune_global(prune_ratio=0.1)
print(f"剪枝了 {stats['total_pruned']} 个神经元")
```

#### `grow_global(grow_ratio, max_neurons=None)`

通过有丝分裂全局生长神经元。

| 参数 | 类型 | 描述 |
|-----------|------|-------------|
| `grow_ratio` | `float` | 要生长的神经元比例 |
| `max_neurons` | `int` | 每层最大神经元数（可选） |

**返回**: 包含以下键的 `dict`:
- `total_grown`: 生长的神经元总数
- `per_layer`: 将层名映射到生长数量的字典

```python
stats = evo.grow_global(grow_ratio=0.05, max_neurons=512)
print(f"生长了 {stats['total_grown']} 个神经元")
```

#### `set_mitosis_tracker(tracker)`

绑定 MitosisTracker 用于分化监控。

```python
from lnn import MitosisTracker
tracker = MitosisTracker()
evo.set_mitosis_tracker(tracker)
```

#### `zero_grad()`

清零梯度（委托给包装的优化器）。

#### `step()`

执行优化步骤（委托给包装的优化器）。

### 属性

- `optimizer`: 包装的 PyTorch 优化器
- `life_layers`: 注册的 Life 层列表
- `evaluators`: 将层映射到 FisherImportanceEvaluator 的字典

---

## FisherImportanceEvaluator

使用 Fisher 信息计算神经元重要性分数。

```python
class FisherImportanceEvaluator:
    """
    基于 Fisher 信息的重要性评分。
    
    重要性计算为: I_i ≈ E[(g_i * z_i)²]
    其中 g_i 是梯度，z_i 是激活值。
    
    Args:
        beta: EMA 衰减因子（默认: 0.99）
    
    Example:
        >>> evaluator = FisherImportanceEvaluator(beta=0.99)
        >>> evaluator.attach(layer)
        >>> 
        >>> # 反向传播后
        >>> scores = evaluator.get_score()
        >>> print(f"重要性分数: {scores.shape}")
    """
```

### 方法

#### `attach(layer)`

为层附加钩子。

#### `detach()`

从层移除钩子。

#### `get_score()`

获取当前 Fisher 重要性分数。

**返回**: 形状为 (out_features,) 的 `torch.Tensor`

#### `reset()`

重置累积的分数。

---

## OptimizerPatcher

参数调整大小期间优化器状态迁移的底层工具。

```python
class OptimizerPatcher:
    """
    处理参数调整大小期间的优化器状态迁移。
    
    对 Adam 优化器至关重要:
        - 动量 (exp_avg): 对新神经元重置为 0
        - 方差 (exp_avg_sq): 继承层平均值（永远不为零！）
    
    Example:
        >>> # 剪枝期间
        >>> OptimizerPatcher.patch_optimizer(
        ...     optimizer, old_param, new_param,
        ...     dim=0, keep_indices=keep_indices
        ... )
        >>> 
        >>> # 生长期间
        >>> OptimizerPatcher.patch_optimizer_growth(
        ...     optimizer, old_param, new_param,
        ...     dim=0, n_new=10
        ... )
    """
```

### 静态方法

#### `patch_optimizer(optimizer, old_param, new_param, dim, keep_indices)`

剪枝后迁移优化器状态。

#### `patch_optimizer_growth(optimizer, old_param, new_param, dim, n_new)`

生长后迁移优化器状态。

**警告**: 对于 Adam，新方差设置为层平均值，不是零！

---

## 另请参阅

- [模块 API](modules-zh.md) - 层定义
- [引擎 API](engine-zh.md) - 调度器
- [集成指南](../getting_started/integration_guide-zh.md) - 使用模式

