# -*- coding: utf-8 -*-
"""
激进式进化策略使用示例
演示如何使用新的激进式进化功能来解决"差网络"进化问题

作者：DengLinWarehouse
版本：v1.0
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import sys
import os
from typing import Dict, Any

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 导入生命神经网络相关模块
from life_NN.utils.surgery.enhanced_depth_adjustment import (
    EvolutionCoordinator,
    create_aggressive_evolution_system,
    create_adaptive_network_from_data
)

try:
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False


def create_synthetic_dataset(num_samples: int = 1000, input_dim: int = 20, 
                           num_classes: int = 5, complexity: str = "medium"):
    """
    创建合成数据集用于测试
    
    参数:
        num_samples: 样本数量
        input_dim: 输入维度
        num_classes: 类别数量
        complexity: 数据复杂度 ("simple", "medium", "complex")
    """
    np.random.seed(42)
    torch.manual_seed(42)
    
    if complexity == "simple":
        # 简单线性可分数据
        X = torch.randn(num_samples, input_dim)
        y = (X[:, 0] + X[:, 1] > 0).long() % num_classes
    elif complexity == "medium":
        # 中等复杂度数据
        X = torch.randn(num_samples, input_dim)
        y = ((X[:, 0] ** 2 + X[:, 1] ** 2) > 1).long()
        y = (y + (X[:, 2] > 0).long()) % num_classes
    else:  # complex
        # 复杂非线性数据
        X = torch.randn(num_samples, input_dim)
        y = torch.zeros(num_samples, dtype=torch.long)
        for i in range(num_classes):
            mask = (torch.sin(X[:, i] * 2) + torch.cos(X[:, i+1] * 3) > 0)
            y[mask] = i
    
    # 创建数据加载器
    dataset = TensorDataset(X, y)
    train_loader = DataLoader(dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(dataset, batch_size=32, shuffle=False)
    
    return train_loader, val_loader


def evaluate_network(network: nn.Module, data_loader: DataLoader) -> Dict[str, float]:
    """评估网络性能"""
    network.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    
    criterion = nn.CrossEntropyLoss()
    
    with torch.no_grad():
        for inputs, targets in data_loader:
            outputs = network(inputs)
            loss = criterion(outputs, targets)
            total_loss += loss.item()
            
            _, predicted = torch.max(outputs.data, 1)
            total += targets.size(0)
            correct += (predicted == targets).sum().item()
    
    accuracy = correct / total
    avg_loss = total_loss / len(data_loader)
    
    return {
        'accuracy': accuracy,
        'loss': avg_loss,
        'gradient_norm': 1.0  # 简化，实际应该计算真实梯度范数
    }


def train_one_epoch(network: nn.Module, train_loader: DataLoader, 
                   optimizer: optim.Optimizer) -> Dict[str, float]:
    """训练一个epoch"""
    network.train()
    total_loss = 0.0
    correct = 0
    total = 0
    
    criterion = nn.CrossEntropyLoss()
    
    for inputs, targets in train_loader:
        optimizer.zero_grad()
        outputs = network(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += targets.size(0)
        correct += (predicted == targets).sum().item()
    
    accuracy = correct / total
    avg_loss = total_loss / len(train_loader)
    
    return {
        'accuracy': accuracy,
        'loss': avg_loss
    }


def demonstrate_aggressive_evolution():
    """演示激进式进化策略"""
    print("🚀 激进式进化策略演示")
    print("=" * 50)
    
    # 1. 创建合成数据集
    print("📊 创建合成数据集...")
    train_loader, val_loader = create_synthetic_dataset(
        num_samples=1000, 
        input_dim=20, 
        num_classes=5, 
        complexity="complex"
    )
    
    # 2. 使用便捷函数创建自适应网络（强制差网络模式）
    print("🏗️ 创建自适应网络（强制差网络模式）...")
    network, init_config = create_adaptive_network_from_data(
        train_loader, 
        task_type="classification",
        force_poor_network=True  # 强制创建差网络用于测试进化能力
    )
    
    print(f"   初始网络类型: {init_config['architecture_config']['network_type']}")
    print(f"   初始深度: {init_config['architecture_config']['initial_depth']}")
    print(f"   复杂度等级: {init_config['complexity_analysis']['complexity_level']}")
    print(f"   初始策略: {init_config['evolution_config']['strategy_name']}")
    
    # 3. 创建优化器
    optimizer = optim.Adam(network.parameters(), lr=0.001)
    
    # 4. 创建进化协调器
    coordinator = create_aggressive_evolution_system()
    
    # 5. 训练循环与进化协调
    print("\n🎯 开始训练与进化过程...")
    num_epochs = 20
    
    # 记录进化历史
    evolution_history = {
        'epochs': [],
        'accuracy': [],
        'loss': [],
        'strategy': [],
        'network_changes': [],
        'rescue_mode': []
    }
    
    for epoch in range(num_epochs):
        # 训练一个epoch
        train_metrics = train_one_epoch(network, train_loader, optimizer)
        
        # 评估网络性能
        val_metrics = evaluate_network(network, val_loader)
        
        # 合并训练和验证指标
        metrics = {**train_metrics, **val_metrics}
        
        # 协调进化步骤
        evolution_result = coordinator.coordinate_evolution_step(
            network, metrics, epoch, optimizer
        )
        
        # 记录历史
        evolution_history['epochs'].append(epoch)
        evolution_history['accuracy'].append(metrics['accuracy'])
        evolution_history['loss'].append(metrics['loss'])
        evolution_history['strategy'].append(
            evolution_result['performance_summary'].get('current_strategy', 'unknown')
        )
        evolution_history['network_changes'].append(
            len(evolution_result.get('insertions_made', []))
        )
        evolution_history['rescue_mode'].append(
            evolution_result.get('rescue_mode_activated', False)
        )
        
        # 打印进度
        print(f"Epoch {epoch:2d}: "
              f"Acc={metrics['accuracy']:.3f}, "
              f"Loss={metrics['loss']:.3f}, "
              f"Strategy={evolution_result['performance_summary'].get('current_strategy', 'unknown')}")
        
        # 显示进化事件
        if evolution_result.get('strategy_changed', False):
            print(f"   🔄 策略切换: {evolution_result.get('new_strategy', 'unknown')}")
        
        if evolution_result.get('network_modified', False):
            insertions = evolution_result.get('insertions_made', [])
            print(f"   🌱 网络进化: 插入了 {len(insertions)} 个新层")
            for insertion in insertions:
                print(f"      - 位置{insertion['position']}: {insertion['layer_type']} "
                      f"(策略: {insertion['strategy']}, 评分: {insertion['score']:.3f})")
        
        if evolution_result.get('rescue_mode_activated', False):
            print(f"   🚨 救援模式激活")
    
    # 6. 显示最终统计
    print("\n📈 训练完成，显示进化统计...")
    final_stats = coordinator.get_evolution_statistics()
    
    print(f"总进化步骤: {final_stats['total_evolution_steps']}")
    print(f"策略切换次数: {final_stats['strategy_switches']}")
    print(f"救援模式激活次数: {final_stats['rescue_mode_activations']}")
    print(f"总插入层数: {final_stats['total_insertions']}")
    print(f"最终准确率: {final_stats['performance_tracker']['current_accuracy']:.3f}")
    
    # 7. 策略使用统计
    print(f"\n策略使用统计:")
    for strategy, count in final_stats['strategy_usage'].items():
        print(f"  {strategy}: {count} 次")
    
    # 8. 可视化进化过程（可选）
    if MATPLOTLIB_AVAILABLE:
        try:
            visualize_evolution_process(evolution_history)
        except Exception as e:
            print(f"⚠️ 可视化失败: {e}")
    else:
        print("⚠️ matplotlib未安装，跳过可视化")
    
    # 9. 生成进化报告
    print("\n📋 生成进化报告...")
    evolution_report = coordinator.export_evolution_report()
    
    print("优化建议:")
    for recommendation in evolution_report['recommendations']:
        print(f"  - {recommendation}")
    
    return network, evolution_history, evolution_report


def visualize_evolution_process(history: Dict[str, Any]):
    """可视化进化过程"""
    if not MATPLOTLIB_AVAILABLE:
        print("⚠️ matplotlib不可用，无法可视化")
        return
        
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 8))
    
    epochs = history['epochs']
    
    # 准确率变化
    ax1.plot(epochs, history['accuracy'], 'b-', linewidth=2)
    ax1.set_title('准确率变化')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.grid(True)
    
    # 损失变化
    ax2.plot(epochs, history['loss'], 'r-', linewidth=2)
    ax2.set_title('损失变化')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.grid(True)
    
    # 策略变化
    strategy_colors = {'conservative': 'green', 'balanced': 'orange', 'aggressive': 'red'}
    for i, strategy in enumerate(history['strategy']):
        color = strategy_colors.get(strategy, 'gray')
        ax3.scatter(epochs[i], i, c=color, s=50)
    ax3.set_title('策略变化')
    ax3.set_xlabel('Epoch')
    ax3.set_ylabel('Strategy Index')
    ax3.grid(True)
    
    # 网络变化次数
    ax4.bar(epochs, history['network_changes'], alpha=0.7)
    ax4.set_title('每Epoch网络变化次数')
    ax4.set_xlabel('Epoch')
    ax4.set_ylabel('Changes Count')
    ax4.grid(True)
    
    # 标记救援模式
    rescue_epochs = [e for e, rescue in zip(epochs, history['rescue_mode']) if rescue]
    for ax in [ax1, ax2, ax3, ax4]:
        for rescue_epoch in rescue_epochs:
            ax.axvline(x=rescue_epoch, color='red', linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    plt.savefig('evolution_process.png', dpi=300, bbox_inches='tight')
    plt.show()
    print("📊 进化过程可视化已保存为 evolution_process.png")


def compare_with_traditional_approach():
    """对比传统方法和激进式进化方法"""
    print("\n🔬 对比实验：传统方法 vs 激进式进化")
    print("=" * 50)
    
    # 创建相同的数据集
    train_loader, val_loader = create_synthetic_dataset(
        num_samples=1000, input_dim=20, num_classes=5, complexity="complex"
    )
    
    results = {}
    
    # 1. 传统固定网络
    print("🏛️ 测试传统固定网络...")
    traditional_network = nn.Sequential(
        nn.Linear(20, 16),  # 故意设计得很小
        nn.ReLU(),
        nn.Linear(16, 8),
        nn.ReLU(),
        nn.Linear(8, 5)
    )
    
    optimizer_traditional = optim.Adam(traditional_network.parameters(), lr=0.001)
    
    # 训练传统网络
    for epoch in range(20):
        train_one_epoch(traditional_network, train_loader, optimizer_traditional)
    
    traditional_performance = evaluate_network(traditional_network, val_loader)
    results['traditional'] = traditional_performance
    print(f"传统网络最终准确率: {traditional_performance['accuracy']:.3f}")
    
    # 2. 激进式进化网络
    print("🚀 测试激进式进化网络...")
    evolution_network, _, _ = demonstrate_aggressive_evolution()
    evolution_performance = evaluate_network(evolution_network, val_loader)
    results['evolution'] = evolution_performance
    print(f"进化网络最终准确率: {evolution_performance['accuracy']:.3f}")
    
    # 3. 对比结果
    print("\n📊 对比结果:")
    improvement = (evolution_performance['accuracy'] - traditional_performance['accuracy']) / traditional_performance['accuracy'] * 100
    print(f"准确率改善: {improvement:.1f}%")
    
    if improvement > 10:
        print("✅ 激进式进化策略显著优于传统方法！")
    elif improvement > 0:
        print("✅ 激进式进化策略优于传统方法")
    else:
        print("⚠️ 需要进一步调优参数")
    
    return results


if __name__ == "__main__":
    print("🧬 生命神经网络激进式进化策略演示")
    print("=" * 60)
    
    try:
        # 主要演示
        network, history, report = demonstrate_aggressive_evolution()
        
        # 对比实验
        comparison_results = compare_with_traditional_approach()
        
        print("\n🎉 演示完成！")
        print("新的激进式进化策略已成功集成到生命神经网络项目中。")
        
    except Exception as e:
        print(f"❌ 演示过程中出现错误: {e}")
        import traceback
        traceback.print_exc()
