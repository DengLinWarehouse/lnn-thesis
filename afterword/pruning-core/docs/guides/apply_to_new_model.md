# 将动态物理剪枝应用到新模型

本指南说明如何把 DPP 从 ResNet 参考实现迁移到新的神经网络。

## 第一步：识别可进化边界

先画出模型的张量维度流：

```text
Layer A output channels
  → Layer B input channels
  → Normalization
  → Residual / Concatenate / Attention projection
```

只有能同步更新所有依赖维度的位置，才适合做 Filter 级物理剪枝。

## 第二步：替换基础层

常见替换关系：

```text
nn.Conv2d  → DPPUnitConv2d / DPPConnectionConv2d / DPPHybridConv2d
nn.Linear  → DPPUnitLinear / DPPConnectionLinear / DPPHybridLinear
nn.BatchNorm2d → DPPUnitBatchNorm2d / DPPConnectionBatchNorm2d / DPPHybridBatchNorm2d
```

如果模型不是 CNN，也可以只使用 Linear 级或自定义可进化层，关键是实现：

- `attach_importance_hooks()`
- `detach_importance_hooks()`
- `evolve(optimizer, ...)`
- `get_sparsity_stats()`

## 第三步：实现级联同步

Filter 删除后必须同步：

- 当前层 bias；
- 当前层 BN；
- 下游层输入通道；
- 残差 adapter；
- 分类头输入维度。

如果存在 concat、multi-head attention、skip connection，需要为每条分支定义同步规则。

## 第四步：迁移优化器状态

剪枝：

```text
old_state[index_keep] → new_state
```

生长：

```text
exp_avg 新增部分 = 0
exp_avg_sq 新增部分 = 旧状态平均方差
param_groups 旧 Parameter 引用 → 新 Parameter 引用
```

这是 DPP 的硬约束。只改 `module.weight = nn.Parameter(...)` 而不更新 optimizer，会导致新参数不训练。

## 第五步：接入调度器

建议使用：

```python
from dynamic_physical_pruning import AdaptiveEvolutionScheduler, EvolutionManager
```

训练循环中：

1. forward / backward / optimizer.step；
2. 更新重要性；
3. 根据 epoch 获取进化 rates；
4. 调用模型 `evolve`；
5. 记录结构变化。

## 第六步：设置保护阈值

新模型初次接入时建议保守：

```yaml
evolution:
  pruning:
    connection_ratio: 0.02
    filter_ratio: 0.03
  growth:
    connection_ratio: 0.01
    filter_ratio: 0.01
  protection:
    max_connection_sparsity: 0.35
    max_filter_sparsity: 0.20
```

先跑通稳定性，再用 AutoHPO 放大搜索空间。

## 第七步：最小验证清单

- 单层 forward shape 正确；
- 单层 prune/grow 后 optimizer param_groups 正确；
- block 级残差维度一致；
- 1 epoch dummy dataset 可训练；
- checkpoint 可保存和加载；
- 稀疏度统计和实际参数数量一致；
- 关闭进化时结果等价普通训练。
