"""
生命神经网络基础类

提供项目中通用的基础类和抽象类。
实现通用功能和模式，减少代码重复。

作者: DengLinWarehouse
版本: 1.0
日期: 2025年9月22日
"""

from .base_service import BaseService
from .base_coordinator import BaseCoordinator
from .coordination_context import CoordinationContext
from .base_config_strategy import BaseConfigStrategy

__all__ = [
    'BaseService',
    'BaseCoordinator', 
    'CoordinationContext',
    'BaseConfigStrategy'
]
