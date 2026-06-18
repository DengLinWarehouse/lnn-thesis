# -*- coding: utf-8 -*-
"""
DPPHybridBatchNorm2d - DPPHybrid 批归一化层
============================================

被动同步层：跟随前置DPPHybridConv的维度变化。

创建日期: 2025-12-25
"""

from .dpp_unit_batchnorm import DPPUnitBatchNorm2d


class DPPHybridBatchNorm2d(DPPUnitBatchNorm2d):
    """
    DPPHybrid BatchNorm2d
    
    功能与DPPUnitBatchNorm2d相同，作为被动同步层。
    为代码一致性和语义清晰单独定义。
    """
    pass

