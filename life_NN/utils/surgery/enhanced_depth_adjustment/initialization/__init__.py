"""
初始化模块

提供任务自适应的网络初始化功能。

主要组件:
- TemplateManager: 初始化模板管理器
- AdaptiveInitializer: 自适应初始化器
- ConfigGenerator: 配置生成器
"""

from .template_manager import TemplateManager
from .adaptive_initializer import AdaptiveInitializer
from .config_generator import ConfigGenerator

__all__ = [
    'TemplateManager',
    'AdaptiveInitializer',
    'ConfigGenerator'
]

__version__ = "1.0.0"
__author__ = "DengLinWarehouse"
