# -*- coding: utf-8 -*-
"""
LNN Blocks - ResNet 基本构建块
==============================

三种进化策略对应的Bottleneck块：
1. LifeBottleneck: 神经元级进化
2. SparseLifeBottleneck: 连接级进化
3. UnifiedLifeBottleneck: 统一融合进化

创建日期: 2025-12-25
"""

from .life_bottleneck import LifeBottleneck
from .sparse_life_bottleneck import SparseLifeBottleneck
from .unified_life_bottleneck import UnifiedLifeBottleneck


__all__ = [
    'LifeBottleneck',
    'SparseLifeBottleneck',
    'UnifiedLifeBottleneck',
]

