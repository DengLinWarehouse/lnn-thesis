"""
激进插入策略模块

提供激进式层级插入和救援模式功能。

主要组件:
- AggressiveInsertionStrategy: 激进插入策略主类
- NetworkHealthEvaluator: 网络健康评估器
- RescueModeController: 救援模式控制器
- OpportunityFinder: 插入机会查找器
- 各种层工厂
"""

from .health_evaluator import NetworkHealthEvaluator, RescueModeController
from .insertion_finder import OpportunityFinder, CompatibilityChecker, ScoreAdjuster
from .layer_factory import AdaptiveLayerFactory, RescueLayerFactory, BridgeLayerFactory
from .aggressive_strategy import AggressiveInsertionStrategy

__all__ = [
    # 主策略类
    'AggressiveInsertionStrategy',
    
    # 健康评估组件
    'NetworkHealthEvaluator',
    'RescueModeController',
    
    # 插入查找组件
    'OpportunityFinder',
    'CompatibilityChecker',
    'ScoreAdjuster',
    
    # 层工厂组件
    'AdaptiveLayerFactory',
    'RescueLayerFactory',
    'BridgeLayerFactory'
]

__version__ = "2.0.0"
__author__ = "DengLinWarehouse"
__description__ = "Aggressive insertion strategy with rescue mode for Life Neural Networks"
