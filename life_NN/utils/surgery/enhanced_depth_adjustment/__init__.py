"""
增强的网络深度自适应调整模块

实现基于分析报告的深度调整技术：
- 多维度层级健康评估
- 智能层级插入策略  
- 渐进式深度调整
- 任务复杂度感知

作者：DengLinWarehouse
"""

from .enhanced_health_evaluator import EnhancedLayerHealthEvaluator
from .adaptive_insertion import AdaptiveLayerInsertion
from .progressive_adjustment import ProgressiveDepthAdjustment, AdjustmentPhase
from .task_complexity_analyzer import TaskComplexityAnalyzer, TaskComplexity
from .enhanced_depth_coordinator import EnhancedDepthCoordinator

# 版本信息
__version__ = "1.0.0"
__author__ = "DengLinWarehouse"

# 公开的API
__all__ = [
    "EnhancedLayerHealthEvaluator",
    "AdaptiveLayerInsertion", 
    "ProgressiveDepthAdjustment",
    "AdjustmentPhase",
    "TaskComplexityAnalyzer",
    "TaskComplexity",
    "EnhancedDepthCoordinator"
]

# 便捷创建函数
def create_enhanced_depth_system(
    network,
    task_info: dict = None,
    initial_performance: dict = None
):
    """
    便捷函数：创建增强的深度调整系统
    
    参数:
        network: LifeSequential网络
        task_info: 任务信息字典，包含input_shape、num_classes等
        initial_performance: 初始性能字典，包含accuracy、convergence_rate等
    
    返回:
        EnhancedDepthCoordinator实例
    """
    return EnhancedDepthCoordinator(
        network=network,
        task_info=task_info,
        initial_performance=initial_performance
    )
