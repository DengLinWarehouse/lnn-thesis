# API 参考

LNN (Life Neural Network) 的完整 API 文档。

---

## 快速导入参考

```python
# 核心模块
from lnn import LifeLinear, LifeConv2d, LifeBatchNorm2d

# 模型
from lnn import LifeResNet, LifeResNetBlock, LifeAdapter
from lnn import resnet18, resnet34

# 训练
from lnn import EvolutionaryOptimizer

# 引擎
from lnn import AdaptiveEvolutionScheduler, CheckpointManager

# 监控
from lnn import (
    TopologyHealthMonitor,
    TopologyMetricsCalculator,
    GradientFlowMonitor,
    MitosisTracker,
    LayerCouplingAnalyzer,
)

# 工具
from lnn import FisherImportanceEvaluator, LNNVisualizer
```

---

## API 章节

### [模块](modules-zh.md)

支持动态稀疏性的核心神经网络层。

- `LifeLinear` - 可物理调整大小的线性层
- `LifeConv2d` - 可物理调整大小的卷积
- `LifeBatchNorm2d` - 动态通道批归一化
- `LifeAdapter` - 残差连接适配器
- `LifeResNetBlock` - 完整残差块
- `LifeResNet` - ResNet-18/34 实现

### [训练](training-zh.md)

动态稀疏网络的训练工具。

- `EvolutionaryOptimizer` - 中央进化控制器
- `FisherImportanceEvaluator` - 重要性评分
- `OptimizerPatcher` - 状态迁移工具

### [引擎](engine-zh.md)

进化调度和检查点管理。

- `AdaptiveEvolutionScheduler` - 三阶段调度器
- `CheckpointManager` - 多目标检查点管理

### [监控](monitoring-zh.md)

训练健康监控和分析。

- `TopologyMetricsCalculator` - Fisher 熵、THS
- `GradientFlowMonitor` - 梯度流分析
- `MitosisTracker` - 分化健康跟踪
- `LayerCouplingAnalyzer` - 层耦合分析

---

## 版本

当前 API 版本: **2.5.0**

请参阅 [CHANGELOG](../../CHANGELOG.md) 了解版本历史。

