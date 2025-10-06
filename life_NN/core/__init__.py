"""
生命神经网络核心抽象层

提供项目的核心抽象、接口定义和依赖注入容器。
这是架构重构的核心模块，定义了整个系统的基础架构。

作者: DengLinWarehouse
版本: 1.0 - 架构重构版
日期: 2025年9月22日
"""

from .di_container import DIContainer, ServiceRegistry
from .interfaces import *
from .base_classes import *

__all__ = [
    'DIContainer',
    'ServiceRegistry',
    # 接口会在interfaces模块中定义
    # 基础类会在base_classes模块中定义
]
