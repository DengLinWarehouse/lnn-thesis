"""
生长执行器模块

提供层级生长的执行和管理功能。

主要组件:
- InsertionValidator: 插入验证器
- LayerDesigner: 层设计器
- ConnectionManager: 连接管理器
- LayerBirthExecutor: 生长执行器（主接口）
"""

from .insertion_validator import InsertionValidator
from .layer_designer import LayerDesigner
from .connection_manager import ConnectionManager
from .birth_executor import LayerBirthExecutor

__all__ = [
    'InsertionValidator',
    'LayerDesigner',
    'ConnectionManager',
    'LayerBirthExecutor'
]

__version__ = "1.0.0"
__author__ = "DengLinWarehouse"
