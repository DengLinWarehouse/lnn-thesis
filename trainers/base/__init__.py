"""
训练器基础模块

包含所有训练器的公共基类和工具：
- base_trainer: 抽象基类，定义训练器接口
- checkpoint_manager: 检查点管理工具
- metrics_tracker: 指标跟踪和记录工具
- logging_manager: 训练日志管理
"""

from .base_trainer import BaseTrainer
from .checkpoint_manager import CheckpointManager
from .metrics_tracker import MetricsTracker
from .logging_manager import LoggingManager

__all__ = ['BaseTrainer', 'CheckpointManager', 'MetricsTracker', 'LoggingManager']
