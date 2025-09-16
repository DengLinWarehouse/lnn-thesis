"""
层工厂模块

提供各种类型层的创建功能。

主要组件:
- AdaptiveLayerFactory: 自适应层工厂
- RescueLayerFactory: 救援层工厂
- BridgeLayerFactory: 桥接层工厂
"""

from .adaptive_layer_factory import AdaptiveLayerFactory
from .rescue_layer_factory import RescueLayerFactory
from .bridge_layer_factory import BridgeLayerFactory

__all__ = [
    'AdaptiveLayerFactory',
    'RescueLayerFactory',
    'BridgeLayerFactory'
]

__version__ = "1.0.0"
__author__ = "DengLinWarehouse"
