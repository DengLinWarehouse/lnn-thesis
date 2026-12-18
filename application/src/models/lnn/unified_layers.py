# -*- coding: utf-8 -*-
"""
LNN 统一进化层导入 - 兼容性模块
===============================

此模块为向后兼容保留，建议直接使用 core 目录下的独立实现：
- core.UnifiedLifeConv2d
- core.UnifiedLifeLinear
- core.UnifiedLifeBatchNorm2d
- core.UnifiedLifeAdapter

创建日期: 2025-12-25
"""

# 从 core 目录导入统一融合进化层
from .core import (
    UnifiedLifeConv2d,
    UnifiedLifeLinear,
    UnifiedLifeBatchNorm2d,
    UnifiedLifeAdapter,
)


__all__ = [
    'UnifiedLifeConv2d',
    'UnifiedLifeLinear',
    'UnifiedLifeBatchNorm2d',
    'UnifiedLifeAdapter',
]
