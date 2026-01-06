# -*- coding: utf-8 -*-
"""
LNN 统一进化 ResNet 导入 - 兼容性模块
=====================================

此模块为向后兼容保留，建议直接使用 networks 目录下的独立实现：
- networks.UnifiedLifeResNet50
- networks.UnifiedLifeResNet101

创建日期: 2025-12-25
"""

# 从 networks 目录导入
from .networks import UnifiedLifeResNet50, UnifiedLifeResNet101

# 兼容别名
UnifiedResNetMedical = UnifiedLifeResNet50


def create_unified_resnet(depth: int = 50, num_classes: int = 2, **kwargs):
    """创建统一进化 ResNet"""
    if depth == 50:
        return UnifiedLifeResNet50(num_classes=num_classes, **kwargs)
    elif depth == 101:
        return UnifiedLifeResNet101(num_classes=num_classes, **kwargs)
    else:
        raise ValueError(f"Unsupported depth: {depth}. Use 50 or 101.")


def unified_resnet50(num_classes: int = 2, **kwargs):
    """创建 UnifiedResNet-50"""
    return UnifiedLifeResNet50(num_classes=num_classes, **kwargs)


__all__ = [
    'UnifiedLifeResNet50',
    'UnifiedLifeResNet101',
    'UnifiedResNetMedical',
    'create_unified_resnet',
    'unified_resnet50',
]
