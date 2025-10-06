"""
生命神经网络手术工具包

提供神经元级别和层级的动态结构调整功能：
- 神经元生死管理
- 层级动态变化
- 结构完整性保护
- 安全机制监控

使用示例:
    from life_NN.utils.surgery import LayerDynamicsCoordinator, ComprehensiveSafetyManager
    
    # 创建协调器
    coordinator = LayerDynamicsCoordinator(network, safety_mode="balanced")
    
    # 在训练循环中
    result = coordinator.step(current_step, train_loss, val_loss, metrics, optimizer)

作者：DengLinWarehouse
"""

# 导入核心组件
from .layer_lifecycle import (
    LayerLifecycleManager,
    LayerDynamicsConfig,
    LayerLifeMetrics,
    LayerDependencyGraph,
    LayerDeathDetector,
    LayerBirthDetector
)

from .layer_death import (
    LayerDeathExecutor,
    GradualLayerDeath,
    SkipConnection
)

from .layer_birth import (
    LayerBirthExecutor,
    AdaptiveLayer,
    AdaptiveActivation,
    SimpleSelfAttention
)

# layer_coordinator_core已删除，功能已整合到layer_coordinator_main
# from .layer_coordinator_core import (
#     StructuralCheckpoint,
#     NetworkIntegrityValidator
# )

from .layer_coordinator_main import (
    LayerDynamicsCoordinator
)

from .safety_mechanisms import (
    PerformanceMonitor,
    StructuralStabilityGuard,
    EmergencyController,
    ComprehensiveSafetyManager
)

# 神经元级别的手术工具（现有功能）
from .neuron_surgery import (
    add_new_neurons,
    compact_neurons,
    perform_neuron_surgery
)

from .surgery_adapter import (
    surgery_step
)

# 增强的深度调整模块（新功能）
from .enhanced_depth_adjustment import (
    EnhancedLayerHealthEvaluator,
    AdaptiveLayerInsertion,
    ProgressiveDepthAdjustment,
    TaskComplexityAnalyzer,
    EnhancedDepthCoordinator,
    create_enhanced_depth_system
)

# 版本信息
__version__ = "2.0.0"
__author__ = "DengLinWarehouse"

# 公开的API
__all__ = [
    # 层级动态变化核心
    "LayerDynamicsCoordinator",
    "LayerLifecycleManager",
    "LayerDynamicsConfig",
    
    # 层级死亡与生长
    "LayerDeathExecutor",
    "LayerBirthExecutor",
    "GradualLayerDeath",
    "AdaptiveLayer",
    
    # 安全机制
    "ComprehensiveSafetyManager",
    "PerformanceMonitor",
    "StructuralStabilityGuard",
    "EmergencyController",
    
    # 工具组件
    # "StructuralCheckpoint",  # 已删除，功能整合到LayerDynamicsCoordinator
    # "NetworkIntegrityValidator",  # 已删除，功能整合到LayerDynamicsCoordinator
    "SkipConnection",
    
    # 神经元级别操作（兼容现有接口）
    "surgery_step",
    "add_new_neurons",
    "compact_neurons",
    "perform_neuron_surgery",
    
    # 增强的深度调整功能（新功能）
    "EnhancedLayerHealthEvaluator",
    "AdaptiveLayerInsertion",
    "ProgressiveDepthAdjustment",
    "TaskComplexityAnalyzer",
    "EnhancedDepthCoordinator",
    "create_enhanced_depth_system",
    
    # 策略工厂函数
    "create_layer_dynamics_strategy_system",
    "parse_layer_dynamics_config"
]

# 便捷创建函数
def create_layer_dynamics_system(
    network, 
    safety_mode: str = "balanced",
    enable_safety: bool = True
):
    """
    便捷函数：创建完整的层级动态变化系统
    
    参数:
        network: LifeSequential网络
        safety_mode: 安全模式 ("conservative", "balanced", "aggressive")
        enable_safety: 是否启用安全机制
    
    返回:
        (coordinator, safety_manager) 元组
    """
    # 创建协调器
    coordinator = LayerDynamicsCoordinator(network, safety_mode=safety_mode)
    
    # 创建安全管理器
    safety_manager = None
    if enable_safety:
        safety_manager = ComprehensiveSafetyManager(network)
        
        # 将安全检查集成到协调器中
        original_step = coordinator.step
        
        def safe_step(current_step, train_loss, val_loss=None, metrics=None, optimizer=None):
            # 安全检查
            safety_status = safety_manager.get_safety_status()
            if safety_status['emergency_active']:
                return {
                    'step': current_step,
                    'actions_taken': ['emergency_state_active'],
                    'network_changes': False,
                    'validation_passed': False,
                    'warnings': ['系统处于紧急状态，结构变化被禁用']
                }
            
            # 执行原始步骤
            result = original_step(current_step, train_loss, val_loss, metrics, optimizer)
            
            # 记录到安全管理器
            if result.get('network_changes', False):
                for action in result.get('actions_taken', []):
                    if '移除' in action or '插入' in action:
                        # 提取层索引（简化实现）
                        layer_idx = 0  # 实际应该从action字符串中解析
                        change_type = 'death' if '移除' in action else 'birth'
                        
                        safety_manager.record_structure_change_result(
                            current_step, change_type, layer_idx, True, 
                            {'loss': train_loss, 'accuracy': metrics.get('accuracy') if metrics else None}
                        )
            
            return result
        
        # 替换step方法
        coordinator.step = safe_step
    
    return coordinator, safety_manager


# 配置默认参数的便捷函数
def configure_conservative_mode():
    """配置保守的层级动态变化参数"""
    LayerDynamicsConfig.MAX_LAYER_CHANGES_PER_EPOCH = 1
    LayerDynamicsConfig.LAYER_CHANGE_COOLDOWN = 100
    LayerDynamicsConfig.MIN_NETWORK_DEPTH = 4
    LayerDynamicsConfig.LAYER_DEATH_CONSECUTIVE_PERIODS = 8
    LayerDynamicsConfig.LAYER_BIRTH_OVERFIT_SIGNAL = 5


def configure_aggressive_mode():
    """配置激进的层级动态变化参数"""
    LayerDynamicsConfig.MAX_LAYER_CHANGES_PER_EPOCH = 3
    LayerDynamicsConfig.LAYER_CHANGE_COOLDOWN = 20
    LayerDynamicsConfig.MIN_NETWORK_DEPTH = 2
    LayerDynamicsConfig.LAYER_DEATH_CONSECUTIVE_PERIODS = 3
    LayerDynamicsConfig.LAYER_BIRTH_OVERFIT_SIGNAL = 2


def configure_balanced_mode():
    """配置平衡的层级动态变化参数（默认）"""
    LayerDynamicsConfig.MAX_LAYER_CHANGES_PER_EPOCH = 2
    LayerDynamicsConfig.LAYER_CHANGE_COOLDOWN = 50
    LayerDynamicsConfig.MIN_NETWORK_DEPTH = 3
    LayerDynamicsConfig.LAYER_DEATH_CONSECUTIVE_PERIODS = 5
    LayerDynamicsConfig.LAYER_BIRTH_OVERFIT_SIGNAL = 3


# 增强的深度调整便捷函数
def create_enhanced_depth_coordinator(
    network,
    task_info: dict = None,
    initial_performance: dict = None,
    enable_auto_adaptation: bool = True
):
    """
    便捷函数：创建增强的深度调整协调器
    
    参数:
        network: LifeSequential网络
        task_info: 任务信息字典
            - input_shape: 输入形状 (tuple)
            - num_classes: 类别数量 (int)
            - dataset_size: 数据集大小 (int)
            - data_type: 数据类型 ('image', 'text', 'tabular')
        initial_performance: 初始性能字典
            - initial_accuracy: 初始准确率 (float)
            - convergence_rate: 收敛速度 (float)
        enable_auto_adaptation: 是否启用自动适应
    
    返回:
        EnhancedDepthCoordinator实例
    
    使用示例:
        # 创建任务信息
        task_info = {
            'input_shape': (3, 32, 32),
            'num_classes': 100,
            'dataset_size': 50000,
            'data_type': 'image'
        }
        
        # 创建协调器
        coordinator = create_enhanced_depth_coordinator(
            network=my_network,
            task_info=task_info,
            enable_auto_adaptation=True
        )
        
        # 在训练循环中使用
        result = coordinator.step(step, train_loss, val_loss, metrics, optimizer)
    """
    return create_enhanced_depth_system(
        network=network,
        task_info=task_info,
        initial_performance=initial_performance
    )


def create_layer_dynamics_strategy_system(
    network,
    strategy_type: str = "traditional",
    safety_mode: str = "balanced",
    enable_safety: bool = True,
    task_info: dict = None,
    initial_performance: dict = None
):
    """
    策略工厂函数：根据配置选择层级动态调整策略
    
    参数:
        network: LifeSequential网络
        strategy_type: 策略类型 ("traditional", "enhanced")
        safety_mode: 安全模式 ("conservative", "balanced", "aggressive")
        enable_safety: 是否启用安全机制
        task_info: 任务信息字典（增强策略使用）
        initial_performance: 初始性能字典（增强策略使用）
    
    返回:
        根据策略类型返回相应的协调器:
        - traditional: (coordinator, safety_manager) 元组
        - enhanced: EnhancedDepthCoordinator 实例
    
    使用示例:
        # 传统策略
        coordinator, safety_manager = create_layer_dynamics_strategy_system(
            network, strategy_type="traditional", safety_mode="balanced"
        )
        
        # 增强策略
        enhanced_coordinator = create_layer_dynamics_strategy_system(
            network, strategy_type="enhanced", task_info=task_info
        )
    """
    if strategy_type == "traditional":
        print(f"Creating traditional layer dynamics system (mode: {safety_mode}, safety: {enable_safety})")
        return create_layer_dynamics_system(
            network=network,
            safety_mode=safety_mode,
            enable_safety=enable_safety
        )
    
    elif strategy_type == "enhanced":
        print(f"Creating enhanced depth adjustment system (mode: {safety_mode}, safety: {enable_safety})")
        coordinator = create_enhanced_depth_coordinator(
            network=network,
            task_info=task_info,
            initial_performance=initial_performance,
            enable_auto_adaptation=enable_safety
        )
        # 设置安全模式
        coordinator._safety_mode = safety_mode
        return coordinator
    
    else:
        raise ValueError(f"不支持的策略类型: {strategy_type}. 支持的类型: 'traditional', 'enhanced'")


def parse_layer_dynamics_config(cfg: dict):
    """
    解析层级动态配置并提取策略相关参数
    
    参数:
        cfg: 配置字典
    
    返回:
        解析后的配置参数字典
    """
    # 首先尝试从train.layer_dynamics路径获取配置（新格式）
    train_config = cfg.get("train", {})
    layer_dynamics_config = train_config.get("layer_dynamics", {})
    
    # 如果新格式没有配置，回退到lnn.layer_dynamics路径（旧格式）
    if not layer_dynamics_config:
        lnn_config = cfg.get("lnn", {})
        layer_dynamics_config = lnn_config.get("layer_dynamics", {})
    
    # 基本配置
    strategy_type = layer_dynamics_config.get("strategy_type", "traditional")
    enabled = layer_dynamics_config.get("enabled", True)
    safety_mode = layer_dynamics_config.get("safety_mode", "balanced")
    enable_safety = layer_dynamics_config.get("enable_safety", True)
    
    # 任务信息构建（用于增强策略）
    task_info = None
    if strategy_type == "enhanced":
        dataset_config = cfg.get("dataset", {})
        task_info = {
            'input_shape': dataset_config.get('input_size', [1]),
            'num_classes': dataset_config.get('num_classes', 2),
            'dataset_size': dataset_config.get('dataset_size', 10000),
            'data_type': _infer_data_type(dataset_config.get('name', 'unknown'))
        }
    
    return {
        'strategy_type': strategy_type,
        'enabled': enabled,
        'safety_mode': safety_mode,
        'enable_safety': enable_safety,
        'task_info': task_info
    }


def _infer_data_type(dataset_name: str) -> str:
    """根据数据集名称推断数据类型"""
    dataset_name = dataset_name.lower()
    if 'cifar' in dataset_name or 'imagenet' in dataset_name or 'mnist' in dataset_name:
        return 'image'
    elif 'ptb' in dataset_name or 'wikitext' in dataset_name or 'language' in dataset_name:
        return 'text'
    else:
        return 'tabular'