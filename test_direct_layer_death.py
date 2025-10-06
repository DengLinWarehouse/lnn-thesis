#!/usr/bin/env python3
"""
直接测试层级删除功能
"""

import torch
import torch.nn as nn
from life_NN.models.layers.life_linear import LifeLinear
from life_NN.models.layers.life_sequential import LifeSequential
from life_NN.utils.surgery.enhanced_depth_adjustment.depth_coordinator.adjustment_executor.adjustment_executor import AdjustmentExecutor

def create_test_network():
    """创建测试网络"""
    layers = [
        LifeLinear(10, 8, life_init=0.1, death_threshold=1.5),  # 极低生命值
        nn.ReLU(),
        LifeLinear(8, 6, life_init=0.1, death_threshold=1.5),   # 极低生命值
        nn.ReLU(),
        LifeLinear(6, 4, life_init=2.0, death_threshold=2.0),   # 正常生命值
        nn.ReLU(),
        LifeLinear(4, 2, life_init=2.0, death_threshold=2.0),   # 正常生命值
    ]
    
    network = LifeSequential(layers)
    return network

def simulate_critical_health(network):
    """模拟极度不健康的层状态"""
    life_layers = [layer for layer in network.modules() if isinstance(layer, LifeLinear)]
    
    for i, layer in enumerate(life_layers):
        if i < 2:  # 前两层变得极度不健康
            # 极低生命值
            if hasattr(layer, 'life'):
                layer.life.fill_(0.05)
            
            # 极低存活率
            if hasattr(layer, 'alive_mask'):
                alive_count = max(1, int(layer.alive_mask.numel() * 0.02))  # 只有2%存活
                layer.alive_mask.fill_(False)
                layer.alive_mask.view(-1)[:alive_count] = True
            
            # 极小梯度
            if hasattr(layer, 'weight'):
                layer.weight.grad = torch.randn_like(layer.weight) * 1e-7

def test_direct_layer_death():
    """直接测试层级删除"""
    print("=" * 60)
    print("Direct Layer Death Test")
    print("=" * 60)
    
    # 创建网络
    network = create_test_network()
    print(f"Initial network depth: {len(network.layers)} layers")
    print(f"Initial LifeLinear layers: {len([l for l in network.modules() if isinstance(l, LifeLinear)])}")
    
    # 显示初始结构
    print("\nInitial network structure:")
    for i, layer in enumerate(network.layers):
        print(f"  {i}: {type(layer).__name__}")
    
    # 模拟极度不健康状态
    print("\nSimulating critical health conditions...")
    simulate_critical_health(network)
    
    # 创建基础调整执行器（不是改进版）
    executor = AdjustmentExecutor(network)
    
    # 手动创建健康度摘要
    layer_health_summary = {}
    life_layers = [layer for layer in network.modules() if isinstance(layer, LifeLinear)]
    layer_indices = [i for i, layer in enumerate(network.layers) if isinstance(layer, LifeLinear)]
    
    for idx, (layer_idx, layer) in enumerate(zip(layer_indices, life_layers)):
        if idx < 2:  # 前两层极度不健康
            layer_health_summary[layer_idx] = {
                'overall_health': 0.05,
                'activity_health': 0.03,
                'stability_health': 0.02,
                'gradient_health': 0.01
            }
        else:  # 后两层相对健康
            layer_health_summary[layer_idx] = {
                'overall_health': 0.8,
                'activity_health': 0.9,
                'stability_health': 0.7,
                'gradient_health': 0.8
            }
    
    print("\nLayer health summary:")
    for layer_id, health in layer_health_summary.items():
        print(f"  Layer {layer_id}: overall={health['overall_health']:.3f}")
    
    # 创建纯粹的死亡原因（没有birth_reasons）
    death_reasons = [f'layer_{layer_id}_critical_health' for layer_id in layer_health_summary.keys() if layer_health_summary[layer_id]['overall_health'] < 0.2]
    
    print(f"\nDeath reasons: {death_reasons}")
    
    # 直接调用层级删除
    print("\nAttempting layer deletion...")
    deletion_result = executor._attempt_layer_deletion(death_reasons, layer_health_summary)
    
    print(f"Deletion result: {deletion_result}")
    
    # 显示删除后的结构
    print(f"\nPost-deletion network depth: {len(network.layers)} layers")
    print(f"Post-deletion LifeLinear layers: {len([l for l in network.modules() if isinstance(l, LifeLinear)])}")
    
    print("\nPost-deletion network structure:")
    for i, layer in enumerate(network.layers):
        print(f"  {i}: {type(layer).__name__}")
    
    print("\nDirect layer death test completed!")

if __name__ == "__main__":
    test_direct_layer_death()
