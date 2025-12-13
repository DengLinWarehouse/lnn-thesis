# API 参考: 引擎

进化调度和检查点管理。

---

## AdaptiveEvolutionScheduler

动态稀疏训练的三阶段自适应调度器。

```python
class AdaptiveEvolutionScheduler:
    """
    具有三个训练阶段的自适应调度器:
    
    1. **探索** (0-30%): 高速率，激进的拓扑搜索
    2. **收敛** (30-80%): 余弦退火，逐步稳定
    3. **微调** (80-100%): 熵门控的最小调整
    
    Args:
        total_epochs: 总训练轮数
        base_prune_rate: 初始剪枝率（默认: 0.1）
        base_grow_rate: 初始生长率（默认: 0.05）
        min_rate: 退火后的最小速率（默认: 0.01）
        warmup_epochs: 开始时不进行手术的轮数（默认: 5）
        cooldown_epochs: 结束时不进行手术的轮数（默认: 10）
        exploration_fraction: 探索阶段占比（默认: 0.3）
        convergence_fraction: 收敛阶段占比（默认: 0.5）
        entropy_threshold: 熵门控阈值（默认: 0.5）
    
    Example:
        >>> scheduler = AdaptiveEvolutionScheduler(
        ...     total_epochs=100,
        ...     base_prune_rate=0.05,
        ...     base_grow_rate=0.04
        ... )
        >>> 
        >>> for epoch in range(100):
        ...     config = scheduler.get_rates(epoch, current_entropy)
        ...     if config['should_surgery']:
        ...         evo.prune_global(config['prune_rate'])
        ...         evo.grow_global(config['grow_rate'])
    """
```

### 方法

#### `get_rates(epoch, entropy=None)`

获取当前 epoch 的推荐速率。

| 参数 | 类型 | 描述 |
|-----------|------|-------------|
| `epoch` | `int` | 当前轮数 |
| `entropy` | `float` | 当前 Fisher 熵（可选） |

**返回**: 包含以下键的 `dict`:
- `prune_rate`: 推荐的剪枝率
- `grow_rate`: 推荐的生长率
- `phase`: 当前阶段 ('warmup', 'exploration', 'convergence', 'finetuning', 'cooldown')
- `should_surgery`: 是否允许手术

```python
config = scheduler.get_rates(epoch=50, entropy=0.6)
print(f"阶段: {config['phase']}")
print(f"剪枝率: {config['prune_rate']:.4f}")
print(f"生长率: {config['grow_rate']:.4f}")
print(f"是否手术: {config['should_surgery']}")
```

### 阶段行为

| 阶段 | 剪枝率 | 生长率 | 手术 |
|-------|------------|-----------|---------|
| 预热 | 0 | 0 | 否 |
| 探索 | base_rate | base_rate | 是 |
| 收敛 | base → min (余弦) | base → min (余弦) | 是 |
| 微调 | 熵门控 | 熵门控 | 有条件 |
| 冷却 | 0 | 0 | 否 |

---

## CheckpointManager

多目标检查点管理。

```python
class CheckpointManager:
    """
    具有多目标选择的模型检查点管理器。
    
    特性:
        - 定期检查点保存
        - 多维指标跟踪
        - 模型选择的复合评分
        - 自动清理旧检查点
    
    Args:
        save_dir: 检查点目录
        checkpoint_interval: 每 N 轮保存一次（默认: 5）
        max_checkpoints: 保留的最大检查点数（默认: 20）
        metrics_weights: 复合分数的指标权重字典
            默认: {'val_acc': 0.6, 'param_efficiency': 0.2, 'ths': 0.2}
    
    Example:
        >>> manager = CheckpointManager(
        ...     save_dir='checkpoints/',
        ...     checkpoint_interval=5
        ... )
        >>> 
        >>> # 训练期间
        >>> metrics = {
        ...     'val_acc': 0.95,
        ...     'total_params': 5000000,
        ...     'ths': 0.65
        ... }
        >>> manager.save(model, optimizer, epoch, metrics)
        >>> 
        >>> # 训练后
        >>> best = manager.select_best_checkpoint('composite')
        >>> manager.export_best_model('best_model.pt')
    """
```

### 方法

#### `save(model, optimizer, epoch, metrics, life_layers=None)`

如果达到间隔则保存检查点。

**返回**: 如果保存则返回文件路径，否则返回 None

#### `save_checkpoint(epoch, model, optimizer, metrics, extra_state=None)`

强制保存检查点。

**返回**: 文件路径字符串

#### `select_best_checkpoint(criterion='composite', top_k=1)`

按标准选择最佳检查点。

| 标准 | 描述 |
|-----------|-------------|
| `'composite'` | 所有指标的加权组合 |
| `'val_acc'` | 最高验证准确率 |
| `'param_efficiency'` | 最高参数效率 |
| `'ths'` | 最高拓扑健康分数 |

**返回**: 检查点元数据字典列表

```python
best_ckpts = manager.select_best_checkpoint('composite', top_k=3)
for ckpt in best_ckpts:
    print(f"Epoch {ckpt['epoch']}: score={ckpt['composite_score']:.4f}")
```

#### `load_checkpoint(checkpoint_path, model, optimizer=None)`

加载检查点。

**返回**: 检查点数据字典

#### `export_best_model(output_path, criterion='composite')`

将最佳模型导出到单独文件。

**返回**: 输出路径字符串

#### `print_report()`

打印检查点管理摘要。

---

## 另请参阅

- [训练 API](training-zh.md) - EvolutionaryOptimizer
- [监控 API](monitoring-zh.md) - 健康指标
- [教程](../tutorials/) - 使用示例

