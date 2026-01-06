# -*- coding: utf-8 -*-
"""
LNN 块导入 - 兼容性模块
=======================

此模块为向后兼容保留，建议直接使用 blocks 目录下的独立实现：
- blocks.LifeBottleneck (神经元级)
- blocks.SparseLifeBottleneck (连接级)
- blocks.UnifiedLifeBottleneck (统一融合)

创建日期: 2025-12-25
"""

# 从 blocks 目录导入
from .blocks import (
    LifeBottleneck,
    SparseLifeBottleneck,
    UnifiedLifeBottleneck,
)


__all__ = [
    'LifeBottleneck',
    'SparseLifeBottleneck',
    'UnifiedLifeBottleneck',
]
