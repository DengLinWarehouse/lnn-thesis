"""
层级生长模块

提供智能层级生长和插入功能。

主要组件:
- AdaptiveLayer: 自适应层
- LayerBirthExecutor: 生长执行器
- 各种激活函数和注意力机制
"""

from .adaptive_layers import (
    AdaptiveLayer,
    AdaptiveActivation,
    Swish,
    Mish,
    SimpleSelfAttention
)

from .birth_executor import (
    LayerBirthExecutor,
    InsertionValidator,
    LayerDesigner,
    ConnectionManager
)

__all__ = [
    # 自适应层组件
    'AdaptiveLayer',
    'AdaptiveActivation',
    'Swish',
    'Mish',
    'SimpleSelfAttention',
    
    # 生长执行器组件
    'LayerBirthExecutor',
    'InsertionValidator',
    'LayerDesigner',
    'ConnectionManager'
]

__version__ = "2.0.0"
__author__ = "DengLinWarehouse"
__description__ = "Intelligent layer birth and growth mechanisms for Life Neural Networks"
