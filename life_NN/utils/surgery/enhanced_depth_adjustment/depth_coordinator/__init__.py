"""
深度协调器模块

提供增强的深度调整协调功能。

主要组件:
- EnhancedDepthCoordinator: 增强深度协调器
- PerformanceTracker: 性能跟踪器
- AdjustmentExecutor: 调整执行器
- SafetyMonitor: 安全监控器
"""

from .performance_tracker import PerformanceTracker, MetricsAnalyzer
from .adjustment_executor import AdjustmentExecutor, LayerAdjustmentManager
from .safety_monitor import SafetyMonitor, WarningManager
from .enhanced_coordinator import EnhancedDepthCoordinator

__all__ = [
    'EnhancedDepthCoordinator',
    'PerformanceTracker',
    'MetricsAnalyzer',
    'AdjustmentExecutor',
    'LayerAdjustmentManager',
    'SafetyMonitor',
    'WarningManager'
]

__version__ = "2.0.0"
__author__ = "DengLinWarehouse"
__description__ = "Enhanced depth coordination system for Life Neural Networks"
