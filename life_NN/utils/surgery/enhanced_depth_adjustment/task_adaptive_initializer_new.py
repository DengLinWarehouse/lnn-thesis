# -*- coding: utf-8 -*-
"""
任务自适应初始化器 - 统一接口

提供向后兼容的接口，实际功能已模块化到子目录中。

作者：DengLinWarehouse
版本：v2.0 - 模块化重构版
"""

from typing import Dict, List, Optional, Tuple, Any
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# 导入模块化组件
from .task_analysis import TaskComplexityAnalyzer
from .initialization import AdaptiveInitializer, TemplateManager, ConfigGenerator

# 向后兼容：保持原有的类名和接口
TaskAdaptiveInitializer = AdaptiveInitializer

# 导出所有组件
__all__ = [
    'TaskComplexityAnalyzer',
    'TaskAdaptiveInitializer',  # 向后兼容
    'AdaptiveInitializer',
    'TemplateManager',
    'ConfigGenerator'
]

# 兼容性提示
import warnings

def _show_migration_warning():
    """显示迁移提示"""
    warnings.warn(
        "task_adaptive_initializer.py已重构为模块化设计。"
        "建议使用新的模块化接口获得更好的性能和可维护性。"
        "当前接口保持兼容，但可能在未来版本中弃用。",
        FutureWarning,
        stacklevel=3
    )

# 可选：在导入时显示一次性提示
# _show_migration_warning()

# 便捷函数：快速创建自适应初始化器
def create_adaptive_initializer() -> AdaptiveInitializer:
    """
    创建自适应初始化器的便捷函数
    
    返回:
        AdaptiveInitializer实例
    """
    return AdaptiveInitializer()

# 便捷函数：快速进行任务自适应初始化
def quick_adaptive_initialization(train_loader: DataLoader, 
                                task_type: str = "classification") -> Dict[str, Any]:
    """
    快速进行任务自适应初始化的便捷函数
    
    参数:
        train_loader: 训练数据加载器
        task_type: 任务类型
        
    返回:
        初始化配置字典
    """
    initializer = AdaptiveInitializer()
    return initializer.adaptive_network_initialization(train_loader, task_type)
