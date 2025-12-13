# 核心概念

## 物理稀疏性

传统剪枝方法使用**掩码** - 它们将权重置零但保留在内存中:

```
密集:   Weight[1000, 1000] = 内存中 100 万参数
掩码:   Weight[1000, 1000] + Mask[1000, 1000] = 仍然 100 万+ 在内存中
```

LNN 使用**物理稀疏性** - 它实际移除参数:

```
初始: Weight[1000, 1000] = 100 万参数
剪枝后:  Weight[700, 800]   = 56 万参数 (减少 44%!)
```

## 关键组件

### LifeLinear / LifeConv2d

`nn.Linear` 和 `nn.Conv2d` 的即插即用替代品，支持:
- 物理输出维度剪枝 (`prune_out_dim`)
- 物理输入维度剪枝 (`prune_in_dim`)
- 神经元生长 (`grow_out_dim`, `grow_in_dim`)
- 集成的 Fisher 重要性评估

### OptimizerPatcher

当你剪枝一个层时，优化器的内部状态（动量、方差）必须调整大小以匹配。`OptimizerPatcher` 自动处理这一过程。

### EvolutionaryOptimizer

高级包装器，协调:
- 跨所有层的全局剪枝
- 级联同步（当 layer1 被剪枝时，layer2 的输入同步）
- 通过钩子收集 Fisher 分数

### Fisher 信息

神经元按重要性评分:

$$
\text{Importance}_i \approx \mathbb{E}[(z_i \cdot g_i)^2]
$$

其中 $z_i$ 是激活值，$g_i$ 是其梯度。

## 级联同步

当你剪枝 layer1 的输出时，layer2 的输入维度必须收缩:

```
之前: layer1[100→50] → layer2[50→10]
剪枝 layer1 到 30 个输出
之后:  layer1[100→30] → layer2[30→10]  ← 输入已同步!
```

使用 `evo.chain_layers(layer1, layer2)` 来设置。

## 三阶段进化

1. **探索阶段** (0-30%): 高剪枝/生长率，寻找良好结构
2. **收敛阶段** (30-80%): 余弦退火的速率，稳定拓扑
3. **微调阶段** (80-100%): 最小干预，精炼权重

