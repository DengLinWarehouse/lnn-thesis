"""
生命神经网络核心接口定义

定义了系统中所有核心服务的接口，实现依赖倒置原则。
通过接口定义，实现模块间的松耦合设计。

作者: DengLinWarehouse
版本: 1.0
日期: 2025年9月22日
"""

from .config_interface import IConfigService
from .surgery_interface import ISurgeryService  
from .training_interface import ITrainingService
from .model_interface import IModelService
from .data_interface import IDataService
from .coordinator_interface import ICoordinator, CoordinationType

__all__ = [
    'IConfigService',
    'ISurgeryService', 
    'ICoordinator',
    'CoordinationType',
    'ITrainingService',
    'IModelService',
    'IDataService'
]
