"""
LNN网络手术工具包

提供生命神经网络结构重建（"手术"）所需的核心工具：
- optimizer_state: 优化器状态管理
- neuron_surgery: 神经元/通道删除和添加
- weight_migration: 权重和连接迁移
- layer_coordinator: 层间关系协调

主要功能：
1. 优化器状态管理：在结构变化前后保持训练的连续性
2. 神经元手术：安全地删除死亡神经元，添加新神经元
3. 权重迁移：确保结构变化后网络功能的连续性
4. 层间关系维护：处理多层网络中的连接依赖

这些工具确保了LNN在动态调整结构时不会破坏已学到的知识。
"""

from .optimizer_state import (
    capture_optimizer_snapshot,
    migrate_optimizer_state,
    restore_optimizer_snapshot
)

from .neuron_surgery import (
    compact_neurons,
    add_new_neurons,
    perform_neuron_surgery
)

from .weight_migration import (
    migrate_weights,
    copy_layer_weights,
    initialize_new_weights
)

from .layer_coordinator import (
    find_next_life_indices,
    find_prev_linear_indices,
    coordinate_layer_changes,
    surgery_step
)

# 保持向后兼容性
find_next_linear_indices = find_next_life_indices

__all__ = [
    # 优化器状态管理
    'capture_optimizer_snapshot',
    'migrate_optimizer_state', 
    'restore_optimizer_snapshot',
    
    # 神经元手术
    'compact_neurons',
    'add_new_neurons',
    'perform_neuron_surgery',
    
    # 权重迁移
    'migrate_weights',
    'copy_layer_weights',
    'initialize_new_weights',
    
    # 层间协调
    'find_next_life_indices',
    'find_prev_linear_indices',
    'coordinate_layer_changes',
    'surgery_step',
    
    # 向后兼容
    'find_next_linear_indices',
]
