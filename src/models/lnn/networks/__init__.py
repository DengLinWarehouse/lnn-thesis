# -*- coding: utf-8 -*-
"""
LNN Networks - 完整ResNet网络实现
=================================

三种进化策略对应的完整ResNet-50网络：
1. FilterResNet50（代码类 `LifeResNet50`）: 神经元级进化
2. SparseLifeResNet50: 连接级进化
3. UnifiedLifeResNet50: 统一融合进化

创建日期: 2025-12-25
"""

from .life_resnet import LifeResNet50, LifeResNet101
from .sparse_life_resnet import SparseLifeResNet50, SparseLifeResNet101
from .unified_life_resnet import UnifiedLifeResNet50, UnifiedLifeResNet101


__all__ = [
    'LifeResNet50',
    'LifeResNet101',
    'SparseLifeResNet50',
    'SparseLifeResNet101',
    'UnifiedLifeResNet50',
    'UnifiedLifeResNet101',
]

