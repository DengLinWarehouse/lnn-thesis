# -*- coding: utf-8 -*-
"""旧研究命名兼容层。

新代码应使用 DPPUnit / DPPConnection / DPPHybrid 命名。本文件只用于帮助旧实验脚本
平滑迁移，后续主文档和配置不再推荐 Life/SparseLife/UnifiedLife 名称。
"""

from . import (
    DPPUnitConv2d,
    DPPUnitLinear,
    DPPUnitBatchNorm2d,
    DPPUnitAdapter,
    DPPUnitBottleneck,
    DPPUnitResNet50,
    DPPUnitResNet101,
    DPPConnectionConv2d,
    DPPConnectionLinear,
    DPPConnectionBatchNorm2d,
    DPPConnectionAdapter,
    DPPConnectionBottleneck,
    DPPConnectionResNet50,
    DPPConnectionResNet101,
    DPPHybridConv2d,
    DPPHybridLinear,
    DPPHybridBatchNorm2d,
    DPPHybridAdapter,
    DPPHybridBottleneck,
    DPPHybridResNet50,
    DPPHybridResNet101,
)

LifeConv2d = DPPUnitConv2d
LifeLinear = DPPUnitLinear
LifeBatchNorm2d = DPPUnitBatchNorm2d
LifeAdapter = DPPUnitAdapter
LifeBottleneck = DPPUnitBottleneck
LifeResNet50 = DPPUnitResNet50
LifeResNet101 = DPPUnitResNet101

SparseLifeConv2d = DPPConnectionConv2d
SparseLifeLinear = DPPConnectionLinear
SparseLifeBatchNorm2d = DPPConnectionBatchNorm2d
SparseLifeAdapter = DPPConnectionAdapter
SparseLifeBottleneck = DPPConnectionBottleneck
SparseLifeResNet50 = DPPConnectionResNet50
SparseLifeResNet101 = DPPConnectionResNet101

UnifiedLifeConv2d = DPPHybridConv2d
UnifiedLifeLinear = DPPHybridLinear
UnifiedLifeBatchNorm2d = DPPHybridBatchNorm2d
UnifiedLifeAdapter = DPPHybridAdapter
UnifiedLifeBottleneck = DPPHybridBottleneck
UnifiedLifeResNet50 = DPPHybridResNet50
UnifiedLifeResNet101 = DPPHybridResNet101

__all__ = [name for name in globals() if name.endswith(('Conv2d', 'Linear', 'BatchNorm2d', 'Adapter', 'Bottleneck', 'ResNet50', 'ResNet101'))]
