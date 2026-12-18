# -*- coding: utf-8 -*-
"""
LNN 层导入 - 兼容性模块
=======================

此模块为向后兼容保留，建议直接使用 core 目录下的独立实现：
- core.LifeConv2d, core.LifeLinear 等 (神经元级)
- core.SparseLifeConv2d, core.SparseLifeLinear 等 (连接级)
- core.UnifiedLifeConv2d, core.UnifiedLifeLinear 等 (统一融合)

创建日期: 2025-12-25
"""

# 从 core 目录导入所有层
from .core import (
    # 工具类
    OptimizerPatcher,
    FisherImportanceEvaluator,
    ConnectionImportanceEvaluator,
    
    # 神经元级进化层
    LifeConv2d,
    LifeLinear,
    LifeBatchNorm2d,
    LifeAdapter,
    
    # 连接级进化层
    SparseLifeConv2d,
    SparseLifeLinear,
    SparseLifeBatchNorm2d,
    SparseLifeAdapter,
    
    # 统一融合进化层
    UnifiedLifeConv2d,
    UnifiedLifeLinear,
    UnifiedLifeBatchNorm2d,
    UnifiedLifeAdapter,
)


__all__ = [
    # 工具类
    'OptimizerPatcher',
    'FisherImportanceEvaluator',
    'ConnectionImportanceEvaluator',
    
    # 神经元级
    'LifeConv2d',
    'LifeLinear',
    'LifeBatchNorm2d',
    'LifeAdapter',
    
    # 连接级
    'SparseLifeConv2d',
    'SparseLifeLinear',
    'SparseLifeBatchNorm2d',
    'SparseLifeAdapter',
    
    # 统一融合
    'UnifiedLifeConv2d',
    'UnifiedLifeLinear',
    'UnifiedLifeBatchNorm2d',
    'UnifiedLifeAdapter',
]
