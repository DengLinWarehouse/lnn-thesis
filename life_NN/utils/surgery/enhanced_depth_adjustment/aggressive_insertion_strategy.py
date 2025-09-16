"""
激进式层级插入策略 - 统一接口

提供向后兼容的接口，实际功能已模块化到aggressive_insertion目录中。

作者：DengLinWarehouse
版本：v2.0 - 模块化重构版
"""

from typing import Dict, List, Optional, Tuple, Any
import torch
import torch.nn as nn

# 导入模块化组件
from .aggressive_insertion import (
    AggressiveInsertionStrategy,
    NetworkHealthEvaluator,
    RescueModeController,
    OpportunityFinder,
    CompatibilityChecker,
    ScoreAdjuster,
    AdaptiveLayerFactory,
    RescueLayerFactory,
    BridgeLayerFactory
)

# 导出所有组件（保持向后兼容）
__all__ = [
    'AggressiveInsertionStrategy',
    'NetworkHealthEvaluator',
    'RescueModeController',
    'OpportunityFinder',
    'CompatibilityChecker',
    'ScoreAdjuster',
    'AdaptiveLayerFactory',
    'RescueLayerFactory',
    'BridgeLayerFactory'
]

# 兼容性提示
import warnings

def _show_migration_warning():
    """显示迁移提示"""
    warnings.warn(
        "aggressive_insertion_strategy.py已重构为模块化设计。"
        "建议使用新的模块化接口获得更好的性能和可维护性。"
        "当前接口保持兼容，但可能在未来版本中弃用。",
        FutureWarning,
        stacklevel=3
    )

# 可选：在导入时显示一次性提示
# _show_migration_warning()

# 便捷函数：快速创建激进插入策略
def create_aggressive_insertion_strategy(config: Optional[Dict] = None) -> AggressiveInsertionStrategy:
    """
    创建激进插入策略的便捷函数
    
    参数:
        config: 配置参数
        
    返回:
        AggressiveInsertionStrategy实例
    """
    return AggressiveInsertionStrategy(config)

# 便捷函数：快速评估网络健康
def quick_health_evaluation(network: nn.Module, 
                           training_metrics: Dict[str, float]) -> Dict[str, float]:
    """
    快速网络健康评估的便捷函数
    
    参数:
        network: 目标网络
        training_metrics: 训练指标
        
    返回:
        健康评估结果
    """
    evaluator = NetworkHealthEvaluator()
    return evaluator.evaluate_network_health(network, training_metrics)

# 便捷函数：检查是否需要救援模式
def check_rescue_mode_needed(health_scores: Dict[str, float],
                            training_metrics: Dict[str, float],
                            config: Optional[Dict] = None) -> bool:
    """
    检查是否需要救援模式的便捷函数
    
    参数:
        health_scores: 健康评估结果
        training_metrics: 训练指标
        config: 救援模式配置
        
    返回:
        是否需要救援模式
    """
    controller = RescueModeController(config)
    return controller.should_activate_rescue_mode(health_scores, training_metrics)
