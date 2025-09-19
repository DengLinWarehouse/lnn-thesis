"""
生命神经网络项目统一管理系统

提供训练、工具、日志、数据分析的统一管理接口。
"""

from .core_manager import CoreManager
from .training_module import TrainingModule  
from .analysis_module import AnalysisModule
from .monitoring_module import MonitoringModule

__all__ = [
    'CoreManager',
    'TrainingModule', 
    'AnalysisModule',
    'MonitoringModule'
]
