"""
训练管理模块

统一的训练任务管理系统，提供模块化的配置、执行、监控和分析功能。

主要组件:
- TaskConfigManager: 任务配置管理
- TaskExecutor: 训练任务执行
- TaskMonitor: 训练监控和分析
- TrainingTaskManager: 统一管理器接口

使用示例:
    from training_management import TrainingTaskManager
    
    manager = TrainingTaskManager()
    result = manager.start_training("config.yaml")
    progress = manager.monitor_training_progress("exp1", "cifar100")
"""

from .task_config import TaskConfigManager
from .task_executor import TaskExecutor
from .task_monitor import TaskMonitor
from .training_manager_new import TrainingTaskManager

__all__ = [
    'TaskConfigManager',
    'TaskExecutor',
    'TaskMonitor', 
    'TrainingTaskManager'
]

__version__ = "2.0.0"
__author__ = "DengLinWarehouse"
__description__ = "Modular training task management system"
