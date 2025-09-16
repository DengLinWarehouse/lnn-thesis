"""
自适应层模块

提供各种自适应层的实现。

主要组件:
- AdaptiveLayer: 自适应层
- AdaptiveActivation: 自适应激活函数
- AttentionLayer: 注意力层
"""

from .adaptive_layer import AdaptiveLayer
from .adaptive_activation import AdaptiveActivation, Swish, Mish
from .attention_layer import SimpleSelfAttention

__all__ = [
    'AdaptiveLayer',
    'AdaptiveActivation',
    'Swish',
    'Mish',
    'SimpleSelfAttention'
]

__version__ = "1.0.0"
__author__ = "DengLinWarehouse"
