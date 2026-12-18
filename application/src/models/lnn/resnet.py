# -*- coding: utf-8 -*-
"""
LNN ResNet 导入 - 兼容性模块
============================

此模块为向后兼容保留。

提供 LifeResNetMedical 等别名，用于医学影像识别任务。
实际使用时，建议根据需求选择具体的进化策略：

- networks.LifeResNet50: 神经元级进化 (Filter 级别剪枝/生长)
- networks.SparseLifeResNet50: 连接级进化 (连接级别稀疏化)
- networks.UnifiedLifeResNet50: 统一融合进化 (双粒度同时进化)

创建日期: 2025-12-25
"""

import warnings

# 导入三种策略的 ResNet
from .networks import (
    LifeResNet50,
    LifeResNet101,
    SparseLifeResNet50,
    SparseLifeResNet101,
    UnifiedLifeResNet50,
    UnifiedLifeResNet101,
)

# 导入基类
from .networks.unified_life_resnet import UnifiedLifeResNet


def LifeResNetMedical(num_classes: int = 2, in_channels: int = 3, depth: int = 50,
                      base_channels: int = 64, min_channels: int = 8, use_sparse_fc: bool = False):
    """
    LifeResNet 医学影像识别网络 - 统一进化版本
    
    此函数创建 UnifiedLifeResNet50/101 实例，用于医学影像任务。
    同时支持神经元级和连接级进化。
    
    如需使用单独的进化策略，请直接使用：
    - LifeResNet50: 神经元级进化
    - SparseLifeResNet50: 连接级进化
    - UnifiedLifeResNet50: 统一融合进化
    
    Args:
        num_classes: 分类数量
        in_channels: 输入通道数
        depth: ResNet深度 (50/101)
        base_channels: 基础通道数（未使用，保留兼容性）
        min_channels: 最小通道约束（未使用，保留兼容性）
        use_sparse_fc: [已废弃] 无效参数
    
    Returns:
        UnifiedLifeResNet 模型实例
    """
    if use_sparse_fc:
        warnings.warn(
            "use_sparse_fc 参数已废弃。统一进化版本自动管理稀疏化。",
            DeprecationWarning,
            stacklevel=2
        )
    
    if depth == 50:
        return UnifiedLifeResNet50(
            num_classes=num_classes,
            in_channels=in_channels
        )
    elif depth == 101:
        return UnifiedLifeResNet101(
            num_classes=num_classes,
            in_channels=in_channels
        )
    else:
        raise ValueError(f"不支持的深度: {depth}。请使用 50 或 101。")


def create_life_resnet(depth: int = 50, num_classes: int = 2, 
                       strategy: str = 'unified', **kwargs):
    """
    创建 LNN ResNet
    
    Args:
        depth: ResNet 深度 (50/101)
        num_classes: 分类数
        strategy: 进化策略
            - 'life' or 'neuron': 神经元级进化
            - 'sparse' or 'connection': 连接级进化
            - 'unified' or 'hybrid': 统一融合进化
    
    Returns:
        对应策略的 LNN ResNet 模型
    """
    if strategy in ('life', 'neuron'):
        if depth == 50:
            return LifeResNet50(num_classes=num_classes, **kwargs)
        else:
            return LifeResNet101(num_classes=num_classes, **kwargs)
    elif strategy in ('sparse', 'connection'):
        if depth == 50:
            return SparseLifeResNet50(num_classes=num_classes, **kwargs)
        else:
            return SparseLifeResNet101(num_classes=num_classes, **kwargs)
    elif strategy in ('unified', 'hybrid'):
        if depth == 50:
            return UnifiedLifeResNet50(num_classes=num_classes, **kwargs)
        else:
            return UnifiedLifeResNet101(num_classes=num_classes, **kwargs)
    else:
        raise ValueError(f"未知策略: {strategy}")


def life_resnet50(num_classes: int = 2, **kwargs):
    """创建神经元级进化 ResNet-50"""
    return LifeResNet50(num_classes=num_classes, **kwargs)


def sparse_life_resnet50(num_classes: int = 2, **kwargs):
    """创建连接级进化 ResNet-50"""
    return SparseLifeResNet50(num_classes=num_classes, **kwargs)


def unified_life_resnet50(num_classes: int = 2, **kwargs):
    """创建统一融合进化 ResNet-50"""
    return UnifiedLifeResNet50(num_classes=num_classes, **kwargs)


__all__ = [
    # 兼容别名
    'LifeResNetMedical',
    
    # 创建函数
    'create_life_resnet',
    'life_resnet50',
    'sparse_life_resnet50',
    'unified_life_resnet50',
    
    # 直接导入
    'LifeResNet50',
    'LifeResNet101',
    'SparseLifeResNet50',
    'SparseLifeResNet101',
    'UnifiedLifeResNet50',
    'UnifiedLifeResNet101',
]
