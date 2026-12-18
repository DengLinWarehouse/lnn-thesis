# 三阶段进化调度策略

动态物理剪枝必须调度。没有调度的结构手术容易出现两个极端：前期误杀关键结构，后期持续扰动导致无法收敛。

## 阶段 0：Warmup

目标：先让模型形成可靠的重要性信号。

行为：

- 禁止剪枝和生长；
- 正常训练权重；
- 挂载 importance hooks；
- 累积 Fisher / Taylor 统计。

常见配置：

```yaml
training:
  warmup:
    enabled: true
    epochs: 5
```

## 阶段 1：Exploration

目标：快速探索结构空间。

行为：

- 剪枝率和生长率较高；
- 允许更多结构变化；
- 重点观察稀疏度、死亡数和准确率波动。

风险：

- 探索期过长会造成容量持续下降；
- 连接剪枝率过高会触发稀疏度正反馈；
- DPPHybrid 中死亡阈值过宽会导致雪崩。

## 阶段 2：Convergence

目标：降低结构扰动，让拓扑稳定下来。

行为：

- 使用余弦或线性衰减降低剪枝/生长率；
- 更依赖保护机制；
- 停止过度激进的 Filter 生长。

## 阶段 3：Finetuning

目标：低强度确认结构是否仍有必要微调。

行为：

- 使用熵门控，只有模型输出不确定性高于阈值时才允许低强度剪枝/生长；
- 若熵低于阈值，则不做结构手术；
- 这一阶段仍属于结构搜索尾声，不能等同于最终固定结构。

## 阶段 4：Cooldown

目标：固定结构，只精调权重。

行为：

- 禁止结构手术；
- 保留学习率调度；
- 保存 best checkpoint；
- 生成最终指标和分析文件。

常见配置：

```yaml
training:
  cooldown:
    enabled: true
    epochs: 10
```

## 保护机制

建议所有正式实验启用：

```yaml
evolution:
  protection:
    max_connection_sparsity: 0.5
    max_filter_sparsity: 0.35
    acc_drop_threshold: 0.06
    acc_drop_pause_epochs: 5
    nan_early_stop: true
    evolution_patience: 12
```

这些保护的意义：

- `max_connection_sparsity`：避免连接稀疏度逼近 100%；
- `max_filter_sparsity`：避免层宽被过度压缩；
- `acc_drop_threshold`：准确率突然下跌时暂停进化；
- `nan_early_stop`：避免 NaN 污染后续实验；
- `evolution_patience`：进化长期无收益时停止结构搜索。

## 调度口径

实验报告中不能只写“剪枝率=0.05”。需要同时报告：

- warmup epoch；
- exploration / convergence 比例；
- cooldown epoch；
- 实际发生的剪枝数、生长数、死亡数；
- 最终连接稀疏度和 Filter 稀疏度。
