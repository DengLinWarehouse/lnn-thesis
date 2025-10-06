#!/usr/bin/env python3
"""
生命神经网络层级死亡功能测试脚本
专门用于验证层级删除功能是否正常工作
"""

import torch
import torch.nn as nn
from life_NN.models.layers.life_linear import LifeLinear
from life_NN.models.layers.life_sequential import LifeSequential
from life_NN.utils.surgery.enhanced_depth_adjustment.depth_coordinator.adjustment_executor.adjustment_executor import AdjustmentExecutor
from life_NN.utils.surgery.enhanced_depth_adjustment.depth_coordinator.enhanced_coordinator import EnhancedDepthCoordinator

def create_test_network():
    """创建一个简单的测试网络"""
    network = LifeSequential()
    
    # 创建多层网络，其中一些层会有较低的健康度
    layers = [
        LifeLinear(10, 8, life_init=0.5, death_threshold=1.5),  # 低生命值，容易死亡
        nn.ReLU(),
        LifeLinear(8, 6, life_init=2.0, death_threshold=2.0),   # 正常生命值
        nn.ReLU(),
        LifeLinear(6, 4, life_init=0.3, death_threshold=1.2),   # 极低生命值，最容易死亡
        nn.ReLU(),
        LifeLinear(4, 2, life_init=1.8, death_threshold=2.0),   # 正常生命值
    ]
    
    for i, layer in enumerate(layers):
        network.add_module(f"layer_{i}", layer)
    
    return network

def simulate_unhealthy_layers(network):
    """模拟不健康的层状态"""
    life_layers = [layer for layer in network.modules() if isinstance(layer, LifeLinear)]
    
    for i, layer in enumerate(life_layers):
        # 模拟生命值衰减
        if hasattr(layer, 'life'):
            # 让某些层的生命值变得很低
            if i in [0, 2]:  # 第0层和第2层变得不健康
                layer.life.fill_(0.1)  # 极低生命值
            elif i == 1:
                layer.life.fill_(0.8)  # 中等生命值
            else:
                layer.life.fill_(1.5)  # 相对健康
        
        # 模拟存活率下降
        if hasattr(layer, 'alive_mask'):
            if i in [0, 2]:  # 第0层和第2层存活率很低
                alive_count = int(layer.alive_mask.numel() * 0.05)  # 只有5%存活
                layer.alive_mask.fill_(False)
                layer.alive_mask.view(-1)[:alive_count] = True
            elif i == 1:
                alive_count = int(layer.alive_mask.numel() * 0.3)  # 30%存活
                layer.alive_mask.fill_(False)
                layer.alive_mask.view(-1)[:alive_count] = True
        
        # 模拟梯度问题
        if hasattr(layer, 'weight'):
            layer.weight.grad = torch.randn_like(layer.weight) * (0.001 if i in [0, 2] else 0.1)

def test_layer_death():
    """测试层级死亡功能"""
    print("=" * 60)
    print("Life Neural Network Layer Death Function Test")
    print("=" * 60)
    
    # 创建测试网络
    network = create_test_network()
    print(f"📊 初始网络深度: {len(list(network.children()))} 层")
    print(f"📊 初始LifeLinear层数: {len([l for l in network.modules() if isinstance(l, LifeLinear)])}")
    
    # 显示初始网络结构
    print("\n🏗️ 初始网络结构:")
    for i, (name, layer) in enumerate(network.named_children()):
        print(f"  {i}: {name} -> {type(layer).__name__}")
    
    # 模拟不健康状态
    print("\n💀 模拟层级健康度下降...")
    simulate_unhealthy_layers(network)
    
    # 创建增强深度协调器
    coordinator = EnhancedDepthCoordinator(
        network=network,
        task_info={'task_type': 'classification', 'num_classes': 2},
        use_improved_executor=True
    )
    
    # 模拟训练步骤和性能分析
    print("\n🔍 执行健康度评估...")
    layer_health = coordinator._evaluate_layers_health()
    
    print("\n📋 层级健康度报告:")
    for layer_id, health in layer_health.items():
        print(f"  Layer {layer_id}: "
              f"overall={health.get('overall_health', 0):.3f}, "
              f"activity={health.get('activity_health', 0):.3f}, "
              f"stability={health.get('stability_health', 0):.3f}")
    
    # 模拟性能分析
    performance_analysis = {
        'trend_analysis': {
            'accuracy': {'direction': 'declining', 'magnitude': 0.15}
        },
        'improvement_analysis': {
            'improvement': -0.12  # 性能下降12%
        }
    }
    
    # 检查是否需要调整
    print("\n🔍 检查是否需要层级调整...")
    need_adjustment, reasons = coordinator._check_adjustment_necessity(
        performance_analysis, layer_health
    )
    
    print(f"📊 需要调整: {need_adjustment}")
    print(f"📊 调整原因: {reasons}")
    
    if need_adjustment:
        # 执行层级调整（包括可能的删除）
        print("\n⚡ 执行层级调整...")
        adjustment_result = coordinator.adjustment_executor.execute_layer_adjustment(
            reasons, layer_health
        )
        
        print(f"📊 调整结果: {adjustment_result}")
        
        # 显示调整后的网络结构
        print(f"\n📊 调整后网络深度: {len(list(network.children()))} 层")
        print(f"📊 调整后LifeLinear层数: {len([l for l in network.modules() if isinstance(l, LifeLinear)])}")
        
        print("\n🏗️ 调整后网络结构:")
        for i, (name, layer) in enumerate(network.named_children()):
            print(f"  {i}: {name} -> {type(layer).__name__}")
    
    print("\n✅ 层级死亡功能测试完成!")

if __name__ == "__main__":
    test_layer_death()
