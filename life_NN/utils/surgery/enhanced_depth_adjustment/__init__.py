"""
生命神经网络深度调整功能模块

实现LNN技术的深度调整功能组件：
- 多维度层级健康评估
- 智能层级插入策略  
- 渐进式深度调整
- 任务复杂度感知

注：本模块是生命神经网络技术的功能组件，不是独立技术

作者：DengLinWarehouse
"""

from .enhanced_health_evaluator import EnhancedLayerHealthEvaluator
from .adaptive_insertion import AdaptiveLayerInsertion
from .progressive_adjustment import ProgressiveDepthAdjustment, AdjustmentPhase
from .task_complexity_analyzer import TaskComplexityAnalyzer, TaskComplexity
from .enhanced_depth_coordinator import EnhancedDepthCoordinator

# LNN激进式进化功能组件
from .aggressive_insertion_strategy import AggressiveInsertionStrategy
from .task_adaptive_initializer import TaskAdaptiveInitializer, TaskComplexityAnalyzer as NewTaskComplexityAnalyzer
from .evolution_coordinator import EvolutionCoordinator

# LNN平衡增长功能组件
import sys
import os
_parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _parent_dir not in sys.path:
    sys.path.insert(0, _parent_dir)

try:
    from ..depth_width_coordinator import DepthWidthCoordinator, create_depth_width_coordinator
    from ..depth_priority_insertion import DepthPriorityInsertion, create_depth_priority_inserter  
    from ..balanced_growth_manager import BalancedGrowthManager, create_balanced_growth_manager
    _BALANCED_GROWTH_AVAILABLE = True
except ImportError as e:
    _BALANCED_GROWTH_AVAILABLE = False
    print(f"警告：平衡增长组件导入失败: {e}")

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
    "EnhancedDepthCoordinator",
    # 新增：激进式进化策略API
    "AggressiveInsertionStrategy",
    "TaskAdaptiveInitializer", 
    "NewTaskComplexityAnalyzer",
    "EvolutionCoordinator"
]

# 动态添加平衡增长API
if _BALANCED_GROWTH_AVAILABLE:
    __all__.extend([
        "DepthWidthCoordinator",
        "DepthPriorityInsertion", 
        "BalancedGrowthManager",
        "create_depth_width_coordinator",
        "create_depth_priority_inserter",
        "create_balanced_growth_manager"
    ])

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

def create_aggressive_evolution_system(config: dict = None):
    """
    便捷函数：创建激进式进化系统
    
    参数:
        config: 配置参数字典
    
    返回:
        EvolutionCoordinator实例
    """
    return EvolutionCoordinator(config=config)

def create_adaptive_network_from_data(train_loader, task_type: str = "classification", 
                                    force_poor_network: bool = False):
    """
    便捷函数：从数据自动创建自适应网络
    
    参数:
        train_loader: 训练数据加载器
        task_type: 任务类型 ("classification", "regression", "sequence")
        force_poor_network: 是否强制创建差网络用于测试进化能力
    
    返回:
        (network, init_config) 元组
    """
    coordinator = EvolutionCoordinator()
    return coordinator.initialize_adaptive_network(
        train_loader, task_type, force_poor_network
    )

def create_balanced_depth_width_system(task_type: str = "classification",
                                     max_neurons: int = 100000,
                                     max_depth: int = 50,
                                     enable_depth_priority: bool = True):
    """
    便捷函数：创建平衡的深度-宽度管理系统
    
    参数:
        task_type: 任务类型
        max_neurons: 最大神经元数量
        max_depth: 最大网络深度
        enable_depth_priority: 是否启用深度优先策略
    
    返回:
        BalancedGrowthManager实例，如果不可用则返回None
    """
    if not _BALANCED_GROWTH_AVAILABLE:
        print("警告：平衡增长组件不可用，请检查依赖")
        return None
    
    return create_balanced_growth_manager(
        task_type=task_type,
        max_neurons=max_neurons,
        max_depth=max_depth,
        enable_depth_priority=enable_depth_priority
    )

def create_depth_priority_system(max_depth: int = 50, 
                                max_width_per_layer: int = 2048):
    """
    便捷函数：创建深度优先插入系统
    
    参数:
        max_depth: 最大网络深度
        max_width_per_layer: 每层最大宽度
    
    返回:
        DepthPriorityInsertion实例，如果不可用则返回None
    """
    if not _BALANCED_GROWTH_AVAILABLE:
        print("警告：深度优先组件不可用，请检查依赖")
        return None
    
    return create_depth_priority_inserter(
        max_depth=max_depth,
        max_width_per_layer=max_width_per_layer
    )
