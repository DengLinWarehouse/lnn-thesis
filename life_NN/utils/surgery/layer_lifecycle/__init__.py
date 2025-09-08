"""
层级生命周期管理模块

实现网络层级的动态生长与死亡机制的完整系统。

主要组件:
- LayerDynamicsConfig: 层级动态变化配置参数
- LayerLifeMetrics: 层级生命指标计算器
- LayerDependencyGraph: 层级依赖关系图管理
- LayerDeathDetector: 层级死亡检测器
- LayerBirthDetector: 层级诞生检测器
- LayerLifecycleManager: 层级生命周期管理器（主接口）

使用示例:
    from life_NN.utils.surgery.layer_lifecycle import LayerLifecycleManager
    
    manager = LayerLifecycleManager(network)
    manager.update_layer_metrics(layer_idx, layer, activations, gradients)
    death_occurred, removed_layers = manager.process_layer_death(current_step)
    birth_occurred, new_layers = manager.process_layer_birth(current_step)
"""

from .config import LayerDynamicsConfig
from .metrics import LayerLifeMetrics
from .dependency_graph import LayerDependencyGraph
from .death_detector import LayerDeathDetector
from .birth_detector import LayerBirthDetector
from .lifecycle_manager import LayerLifecycleManager

__all__ = [
    'LayerDynamicsConfig',
    'LayerLifeMetrics',
    'LayerDependencyGraph',
    'LayerDeathDetector',
    'LayerBirthDetector',
    'LayerLifecycleManager'
]

__version__ = "2.0.0"
__author__ = "DengLinWarehouse"
__description__ = "Dynamic layer lifecycle management for Life Neural Networks"
