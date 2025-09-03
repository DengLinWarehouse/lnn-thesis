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

from .layer_coordinator_core import (
    StructuralCheckpoint,
    NetworkIntegrityValidator
)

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
    "StructuralCheckpoint",
    "NetworkIntegrityValidator",
    "SkipConnection",
    
    # 神经元级别操作（兼容现有接口）
    "surgery_step",
    "add_new_neurons",
    "compact_neurons",
    "perform_neuron_surgery"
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