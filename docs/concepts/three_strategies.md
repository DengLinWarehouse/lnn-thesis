# 三类动态物理剪枝模型

本仓库保留三种已经在研究工程中验证过的核心策略。它们不是互相替代关系，而是从单粒度到双粒度的演进路径。

## 1. Filter / Neuron 级进化

代表实现：

- `DPPUnitConv2d`
- `DPPUnitLinear`
- `DPPUnitBatchNorm2d`
- `DPPUnitBottleneck`
- `DPPUnitResNet50 / DPPUnitResNet101`

核心动作：

- 基于 Fisher 重要性删除低价值输出通道；
- 通过 Mitosis 复制高价值 Filter；
- 同步后续层输入通道和 BN 状态；
- 迁移优化器状态。

适用场景：

- 追求真实结构缩小；
- 目标硬件主要支持 dense conv/linear；
- 网络拓扑中维度同步关系明确。

风险：

- 残差网络必须同步主分支和 identity 分支；
- 生长率过高会引入噪声；
- 剪枝太早会破坏尚未稳定的重要性估计。

## 2. Connection 级进化

代表实现：

- `DPPConnectionConv2d`
- `DPPConnectionLinear`
- `DPPConnectionBottleneck`
- `DPPConnectionResNet50 / DPPConnectionResNet101`

核心动作：

- 以稀疏连接列表保存连接索引和值；
- 基于 `|w * grad|` 删除低价值连接；
- 随机或策略性生长新连接；
- 保留输出通道数量，结构变化更细粒度。

适用场景：

- 需要高压缩率或研究连接拓扑演化；
- 不希望频繁改变层宽；
- 可接受稀疏表示带来的实现复杂度。

风险：

- 若 forward 重建 dense weight，则延迟收益有限；
- 连接剪枝率过高会导致稀疏度正反馈；
- 生长连接必须替换 optimizer param_groups，否则新增连接不会被训练。

## 3. DPPHybrid 双粒度进化

代表实现：

- `DPPHybridConv2d`
- `DPPHybridLinear`
- `DPPHybridBottleneck`
- `DPPHybridResNet50 / DPPHybridResNet101`

核心动作：

1. 常规连接级剪枝；
2. 对弱 Filter 执行预算化定向灭活；
3. 严格被动死亡：只有 0 连接 Filter 才物理删除；
4. 连接级生长；
5. Filter 级 Mitosis 生长。

## DPPHybrid 的关键问题：被动死亡概率陷阱

如果一个 Filter 有 `K` 条连接，每条连接被剪概率是 `q`，那么该 Filter 全部连接死亡概率约为：

```text
P(dead) = q^K
```

在大卷积中 `K` 很大，因此严格被动死亡几乎不会自然发生。原研究工程中 DPPHybrid 原始方案表现不如单粒度策略，根因就在这里。

## 预算化定向灭活

为解决概率陷阱，本仓库保留最新方案：Budget-targeted deactivation。

策略：

- 每次选择少量低重要性 Filter 作为目标集合；
- 对目标 Filter 内部连接施加高剪枝预算；
- 非目标 Filter 仍按常规连接剪枝率处理；
- 只允许严格被动死亡，并限制每轮死亡数量。

这样可以让 Filter 死亡从不可控概率事件变成受预算约束的结构手术。

## 推荐实验顺序

```text
Base
  → DPPUnit
  → DPPConnection
  → DPPHybrid no targeting
  → DPPHybrid + Budget-targeted
```

只有完成前两类单粒度验证后，才建议解释 DPPHybrid 的收益或失败。
