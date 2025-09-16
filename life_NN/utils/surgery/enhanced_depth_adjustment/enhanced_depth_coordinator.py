"""
增强的深度调整协调器 - 统一接口

提供向后兼容的接口，实际功能已模块化到depth_coordinator目录中。

作者：DengLinWarehouse
版本：v2.0 - 模块化重构版
"""

from typing import Dict, List, Optional, Any, Tuple
import torch
import torch.nn as nn
from life_NN.models.layers import LifeLinear, LifeConv2d, LifeSequential

# 导入模块化组件
from .depth_coordinator import (
    EnhancedDepthCoordinator,
    PerformanceTracker,
    MetricsAnalyzer,
    AdjustmentExecutor,
    LayerAdjustmentManager,
    SafetyMonitor,
    WarningManager
)

# 导出所有组件（保持向后兼容）
__all__ = [
    'EnhancedDepthCoordinator',
    'PerformanceTracker',
    'MetricsAnalyzer',
    'AdjustmentExecutor',
    'LayerAdjustmentManager',
    'SafetyMonitor',
    'WarningManager'
]

# 兼容性提示
import warnings

def _show_migration_warning():
    """显示迁移提示"""
    warnings.warn(
        "enhanced_depth_coordinator.py已重构为模块化设计。"
        "建议使用新的模块化接口获得更好的性能和可维护性。"
        "当前接口保持兼容，但可能在未来版本中弃用。",
        FutureWarning,
        stacklevel=3
    )

# 可选：在导入时显示一次性提示
# _show_migration_warning()

# 便捷函数：快速创建增强深度协调器
def create_enhanced_depth_coordinator(
    network: LifeSequential,
    task_info: Optional[Dict[str, Any]] = None,
    initial_performance: Optional[Dict[str, float]] = None,
    enable_auto_adaptation: bool = True
) -> EnhancedDepthCoordinator:
    """
    创建增强深度协调器的便捷函数
    
    参数:
        network: 生命神经网络
        task_info: 任务信息字典
        initial_performance: 初始性能指标
        enable_auto_adaptation: 是否启用自动适应
        
    返回:
        EnhancedDepthCoordinator实例
    """
    return EnhancedDepthCoordinator(
        network=network,
        task_info=task_info,
        initial_performance=initial_performance,
        enable_auto_adaptation=enable_auto_adaptation
    )

# 便捷函数：快速性能跟踪
def quick_performance_tracking(
    current_performance: Dict[str, float],
    layer_health_scores: Dict[str, float]
) -> Dict[str, Any]:
    """
    快速性能跟踪的便捷函数
    
    参数:
        current_performance: 当前性能指标
        layer_health_scores: 层健康评分
        
    返回:
        性能分析结果
    """
    tracker = PerformanceTracker()
    return tracker.update_performance_tracking(current_performance, layer_health_scores)

# 便捷函数：快速安全检查
def quick_safety_check(
    network: LifeSequential,
    adjustment_result: Dict[str, Any],
    current_step: int = 0,
    last_adjustment_step: int = -1
) -> Dict[str, Any]:
    """
    快速安全检查的便捷函数
    
    参数:
        network: 目标网络
        adjustment_result: 调整结果
        current_step: 当前步数
        last_adjustment_step: 上次调整步数
        
    返回:
        安全检查结果
    """
    monitor = SafetyMonitor()
    return monitor.perform_safety_check(network, adjustment_result, current_step, last_adjustment_step)
