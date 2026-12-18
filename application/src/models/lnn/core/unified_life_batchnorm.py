# -*- coding: utf-8 -*-
"""
UnifiedLifeBatchNorm2d - 统一进化批归一化层
===========================================

被动同步层：跟随前置UnifiedLifeConv的维度变化。

创建日期: 2025-12-25
"""

from .life_batchnorm import LifeBatchNorm2d


class UnifiedLifeBatchNorm2d(LifeBatchNorm2d):
    """
    统一进化版 BatchNorm2d
    
    功能与LifeBatchNorm2d相同，作为被动同步层。
    为代码一致性和语义清晰单独定义。
    """
    pass

