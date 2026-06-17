# -*- coding: utf-8 -*-
"""
DPP Networks - 完整ResNet网络实现
=================================

三种进化策略对应的完整ResNet-50网络：
1. DPPUnitResNet50: 神经元级进化
2. DPPConnectionResNet50: 连接级进化
3. DPPHybridResNet50: DPPHybrid 双粒度进化

创建日期: 2025-12-25
"""

from .dpp_unit_resnet import DPPUnitResNet50, DPPUnitResNet101
from .dpp_connection_resnet import DPPConnectionResNet50, DPPConnectionResNet101
from .dpp_hybrid_resnet import DPPHybridResNet50, DPPHybridResNet101


__all__ = [
    'DPPUnitResNet50',
    'DPPUnitResNet101',
    'DPPConnectionResNet50',
    'DPPConnectionResNet101',
    'DPPHybridResNet50',
    'DPPHybridResNet101',
]

