"""
生命神经网络工具模块

包含分支管理、重要性评估等辅助工具。

作者：DengLinWarehouse
版本：3.0
"""

# 导入分支管理器
try:
    from life_NN.utils.branch_manager import BranchManager
    from life_NN.utils.layer_health_monitor import LayerHealthMonitor
    from life_NN.utils.network_metrics_collector import NetworkMetricsCollector
    _has_all_utils = True
except ImportError as e:
    import warnings
    warnings.warn(f"部分工具模块导入失败: {e}", ImportWarning)
    BranchManager = None
    LayerHealthMonitor = None
    NetworkMetricsCollector = None
    _has_all_utils = False

# 导入真实活力计算器
try:
    from life_NN.utils.true_vitality_calculator import (
        compute_true_vitality,
        format_vitality_report,
        get_layer_vitality_stats,
        print_vitality_report
    )
    _has_vitality_calculator = True
except ImportError as e:
    import warnings
    warnings.warn(f"真实活力计算器导入失败: {e}", ImportWarning)
    compute_true_vitality = None
    format_vitality_report = None
    get_layer_vitality_stats = None
    print_vitality_report = None
    _has_vitality_calculator = False

__all__ = [
    'BranchManager',
    'LayerHealthMonitor',
    'NetworkMetricsCollector',
    'compute_true_vitality',
    'format_vitality_report',
    'get_layer_vitality_stats',
    'print_vitality_report',
]

