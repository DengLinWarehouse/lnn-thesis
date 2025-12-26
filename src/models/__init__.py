"""
LNN Models - 生命神经网络模型
==============================

本模块提供使用 LNN 核心组件构建的完整模型。

支持的模型：
1. **统一进化版 ResNet（推荐）**
   - LNNResNet18/34/50/101/152
   - 使用 UnifiedLifeXxx 层
   - 支持神经元级 + 连接级双粒度进化

2. **神经元级进化 ResNet**
   - LifeResNet
   - 使用 LifeXxx 层
   - 仅支持神经元级进化

创建日期: 2025-12-23
版本: v2.9.0
"""

# ============================================================
# 统一进化版模型（推荐）
# ============================================================

from .lnn_resnet import (
    # 基类
    LNNResNet,
    
    # ImageNet 版本
    LNNResNet18,
    LNNResNet34,
    LNNResNet50,
    LNNResNet101,
    LNNResNet152,
    
    # CIFAR 专用版本
    LNNResNet18_CIFAR,
    LNNResNet50_CIFAR,
)

from .lnn_bottleneck import LNNBottleneck
from .lnn_basic_block import LNNBasicBlock

# ============================================================
# 神经元级进化模型（旧版，保持兼容）
# ============================================================

from .life_resnet import LifeResNet
from .life_resnet_block import LifeResNetBlock, LifeAdapter

# ============================================================
# 公开接口
# ============================================================

__all__ = [
    # 统一进化版（推荐）
    'LNNResNet',
    'LNNResNet18',
    'LNNResNet34',
    'LNNResNet50',
    'LNNResNet101',
    'LNNResNet152',
    'LNNResNet18_CIFAR',
    'LNNResNet50_CIFAR',
    'LNNBottleneck',
    'LNNBasicBlock',
    
    # 神经元级进化版（旧版）
    'LifeResNet',
    'LifeResNetBlock',
    'LifeAdapter',
]

