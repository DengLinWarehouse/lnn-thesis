# -*- coding: utf-8 -*-
"""
LNN 稀疏层导入 - 兼容性模块
===========================

此模块为向后兼容保留，建议直接使用 core 目录下的独立实现：
- core.SparseLifeConv2d
- core.SparseLifeLinear
- core.SparseLifeBatchNorm2d
- core.SparseLifeAdapter

创建日期: 2025-12-25
"""

# 从 core 目录导入连接级进化层
from .core import (
    SparseLifeConv2d,
    SparseLifeLinear,
    SparseLifeBatchNorm2d,
    SparseLifeAdapter,
    ConnectionImportanceEvaluator,
)


__all__ = [
    'SparseLifeConv2d',
    'SparseLifeLinear',
    'SparseLifeBatchNorm2d',
    'SparseLifeAdapter',
    'ConnectionImportanceEvaluator',
]
