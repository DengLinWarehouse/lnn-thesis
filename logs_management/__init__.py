"""
日志管理模块

统一的训练日志管理系统，提供模块化的日志发现、解析、归档和报告功能。

主要组件:
- LogFinder: 日志发现和验证
- LogParser: 日志解析和数据提取
- LogArchiver: 日志归档和清理
- LogSaver: 日志保存和实验结构创建
- LogReporter: 日志报告和统计分析
- LogsManager: 统一管理器接口

使用示例:
    from logs_management import LogsManager
    
    manager = LogsManager()
    logs = manager.find_training_logs(task_type="cifar100")
    manager.archive_old_logs(days_threshold=30)
"""

from .log_finder import LogFinder
from .log_parser import LogParser
from .log_archiver import LogArchiver
from .log_saver import LogSaver
from .log_reporter import LogReporter
from .logs_manager_new import LogsManager

__all__ = [
    'LogFinder',
    'LogParser',
    'LogArchiver', 
    'LogSaver',
    'LogReporter',
    'LogsManager'
]

__version__ = "2.0.0"
__author__ = "DengLinWarehouse"
__description__ = "Modular training logs management system"
