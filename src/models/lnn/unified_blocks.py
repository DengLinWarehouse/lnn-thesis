# -*- coding: utf-8 -*-
"""
LNN 统一进化块导入 - 兼容性模块
===============================

此模块为向后兼容保留，建议直接使用 blocks 目录下的独立实现：
- blocks.UnifiedLifeBottleneck

创建日期: 2025-12-25
"""

# 从 blocks 目录导入
from .blocks import UnifiedLifeBottleneck

# 兼容别名
UnifiedBottleneck = UnifiedLifeBottleneck
UnifiedBasicBlock = UnifiedLifeBottleneck  # 简化别名，实际应使用 UnifiedLifeBasicBlock

# 从 core 导入 Adapter
from .core import UnifiedLifeAdapter

UnifiedAdapter = UnifiedLifeAdapter


__all__ = [
    'UnifiedLifeBottleneck',
    'UnifiedBottleneck',
    'UnifiedBasicBlock',
    'UnifiedAdapter',
    'UnifiedLifeAdapter',
]
