"""
健康评估器模块

提供网络健康状态评估和救援模式判断功能。

主要组件:
- NetworkHealthEvaluator: 网络健康评估器
- RescueModeController: 救援模式控制器
"""

from .network_health_evaluator import NetworkHealthEvaluator
from .rescue_mode_controller import RescueModeController

__all__ = [
    'NetworkHealthEvaluator',
    'RescueModeController'
]

__version__ = "1.0.0"
__author__ = "DengLinWarehouse"
