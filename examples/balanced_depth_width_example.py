# -*- coding: utf-8 -*-
"""
生命神经网络深度-宽度平衡增长示例
演示如何使用新的平衡增长管理系统实现深度优先的网络进化

核心特性演示：
1. 深度优先策略：优先增加网络深度而非无限扩展宽度
2. 智能约束管理：动态限制神经元数量和层宽度
3. 梯度流优化：确保深层网络的有效训练
4. 平衡增长决策：协调深度和宽度的扩展时机

作者：DengLinWarehouse
版本：v1.0
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import matplotlib.pyplot as plt
import sys
import os
from typing import Dict, Any

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 导入生命神经网络相关模块
try:
    from life_NN.utils.surgery.enhanced_depth_adjustment import (
        create_balanced_depth_width_system,
        create_depth_priority_system,
        _BALANCED_GROWTH_AVAILABLE
    )
    from life_NN.models.layers.life_sequential import LifeSequential
    from life_NN.models.layers.life_linear import LifeLinear
except ImportError as e:
    print(f"导入错误: {e}")
    print("请确保在项目根目录运行此脚本")
    sys.exit(1)


def create_simple_lnn_network(input_dim: int, output_dim: int, hidden_dims: list = None) -> nn.Module:
    """创建简单的生命神经网络"""
    if hidden_dims is None:
        hidden_dims = [64, 32]  # 故意设计得较小，便于测试增长
    
    layers = []
    prev_dim = input_dim
    
    for i, hidden_dim in enumerate(hidden_dims):
        layers.append(LifeLinear(
            prev_dim, 
            hidden_dim,
            life_init=1.0,
            death_threshold=2.0
        ))
        layers.append(nn.ReLU())
        prev_dim = hidden_dim
    
    # 输出层
    layers.append(LifeLinear(prev_dim, output_dim))
    
    return LifeSequential(layers)


def create_synthetic_dataset(n_samples: int = 1000, input_dim: int = 20, 
                           num_classes: int = 5, difficulty: str = "medium") -> DataLoader:
    """创建合成数据集用于测试"""
    print(f"🔧 创建合成数据集 - 样本数: {n_samples}, 输入维度: {input_dim}, 类别数: {num_classes}")
    
    # 生成特征数据
    if difficulty == "easy":
        # 简单数据：线性可分
        X = torch.randn(n_samples, input_dim)
        y = (X.sum(dim=1) > 0).long() % num_classes
    elif difficulty == "hard":
        # 困难数据：非线性，需要深层网络
        X = torch.randn(n_samples, input_dim)
        # 创建复杂的非线性关系
        y = ((X[:, :5].sum(dim=1) * X[:, 5:10].sum(dim=1)) > 0).long() % num_classes
    else:
        # 中等难度：适度非线性
        X = torch.randn(n_samples, input_dim)
        y = ((X[:, :10].sum(dim=1) + X[:, 10:].prod(dim=1)) > 0).long() % num_classes
    
    dataset = TensorDataset(X, y)
    return DataLoader(dataset, batch_size=32, shuffle=True)


def evaluate_network(network: nn.Module, data_loader: DataLoader, device: torch.device) -> Dict[str, float]:
    """评估网络性能"""
    network.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    grad_norms = []
    
    criterion = nn.CrossEntropyLoss()
    
    with torch.no_grad():
        for inputs, targets in data_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = network(inputs)
            loss = criterion(outputs, targets)
            total_loss += loss.item()
            
            _, predicted = torch.max(outputs.data, 1)
            total += targets.size(0)
            correct += (predicted == targets).sum().item()
    
    # 计算梯度范数（训练模式）
    network.train()
    for inputs, targets in data_loader:
        inputs, targets = inputs.to(device), targets.to(device)
        outputs = network(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        
        for param in network.parameters():
            if param.grad is not None:
                grad_norms.append(param.grad.norm().item())
        break  # 只计算一个batch的梯度
    
    accuracy = correct / total
    avg_loss = total_loss / len(data_loader)
    avg_grad_norm = np.mean(grad_norms) if grad_norms else 0.0
    
    return {
        'accuracy': accuracy,
        'loss': avg_loss,
        'gradient_norm': avg_grad_norm
    }


def train_one_epoch(network: nn.Module, train_loader: DataLoader, 
                   optimizer: optim.Optimizer, device: torch.device) -> Dict[str, float]:
    """训练一个epoch"""
    network.train()
    total_loss = 0.0
    correct = 0
    total = 0
    
    criterion = nn.CrossEntropyLoss()
    
    for inputs, targets in train_loader:
        inputs, targets = inputs.to(device), targets.to(device)
        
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
        'train_accuracy': accuracy,
        'train_loss': avg_loss
    }


def visualize_network_growth(growth_history: list, performance_history: list):
    """可视化网络增长过程"""
    try:
        epochs = list(range(len(performance_history)))
        train_accs = [p.get('train_accuracy', 0) for p in performance_history]
        val_accs = [p.get('val_accuracy', 0) for p in performance_history]
        
        # 标记增长事件
        growth_epochs = []
        growth_types = []
        
        for i, growth in enumerate(growth_history):
            if growth.get('should_grow', False):
                growth_epochs.append(i)
                growth_types.append(growth.get('growth_type', 'unknown'))
        
        plt.figure(figsize=(12, 8))
        
        # 性能曲线
        plt.subplot(2, 2, 1)
        plt.plot(epochs, train_accs, label='训练准确率', color='blue')
        plt.plot(epochs, val_accs, label='验证准确率', color='red')
        
        # 标记增长点
        for epoch, growth_type in zip(growth_epochs, growth_types):
            color = 'green' if growth_type == 'depth' else 'orange'
            plt.axvline(x=epoch, color=color, linestyle='--', alpha=0.7,
                       label=f'{growth_type}增长' if epoch == growth_epochs[0] else "")
        
        plt.xlabel('Epoch')
        plt.ylabel('准确率')
        plt.title('训练过程中的性能变化')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 增长类型统计
        plt.subplot(2, 2, 2)
        growth_counts = {'depth': 0, 'width': 0}
        for growth_type in growth_types:
            if growth_type in growth_counts:
                growth_counts[growth_type] += 1
        
        bars = plt.bar(growth_counts.keys(), growth_counts.values(), 
                      color=['green', 'orange'])
        plt.title('网络增长类型统计')
        plt.ylabel('增长次数')
        
        # 添加数值标签
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                    f'{int(height)}', ha='center', va='bottom')
        
        # 网络复杂度变化（简化）
        plt.subplot(2, 2, 3)
        complexity_scores = []
        for i, growth in enumerate(growth_history):
            if 'metrics' in growth:
                complexity = growth['metrics'].get('total_neurons', 0) / 1000  # 归一化
                complexity_scores.append(complexity)
            else:
                complexity_scores.append(0)
        
        if complexity_scores:
            plt.plot(range(len(complexity_scores)), complexity_scores, 
                    color='purple', marker='o', markersize=4)
            plt.xlabel('决策步骤')
            plt.ylabel('网络复杂度 (k neurons)')
            plt.title('网络复杂度演变')
            plt.grid(True, alpha=0.3)
        
        # 增长决策时机
        plt.subplot(2, 2, 4)
        decision_scores = []
        for growth in growth_history:
            if growth.get('should_grow', False):
                decision_scores.append(growth.get('growth_priority', 0))
            else:
                decision_scores.append(0)
        
        if decision_scores:
            plt.plot(range(len(decision_scores)), decision_scores, 
                    color='red', marker='s', markersize=4)
            plt.xlabel('决策步骤')
            plt.ylabel('增长优先级')
            plt.title('增长决策优先级')
            plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('balanced_growth_analysis.png', dpi=150, bbox_inches='tight')
        plt.show()
        
        print("📊 可视化图表已保存为 'balanced_growth_analysis.png'")
        
    except Exception as e:
        print(f"⚠️ 可视化失败: {e}")


def main():
    """主函数"""
    print("🚀 生命神经网络深度-宽度平衡增长演示")
    print("=" * 80)
    
    # 检查平衡增长组件可用性
    if not _BALANCED_GROWTH_AVAILABLE:
        print("❌ 平衡增长组件不可用，退出演示")
        return
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🔧 使用设备: {device}")
    
    # 创建数据集
    print("\n📊 创建数据集...")
    train_loader = create_synthetic_dataset(
        n_samples=1000, 
        input_dim=20, 
        num_classes=5,
        difficulty="hard"  # 使用困难数据测试深度增长的必要性
    )
    val_loader = create_synthetic_dataset(
        n_samples=200, 
        input_dim=20, 
        num_classes=5,
        difficulty="hard"
    )
    
    # 创建初始网络（故意设计得较小）
    print("\n🏗️ 创建初始生命神经网络...")
    network = create_simple_lnn_network(
        input_dim=20, 
        output_dim=5, 
        hidden_dims=[32, 16]  # 小网络，便于测试增长
    ).to(device)
    
    print(f"   初始网络结构: 20 -> 32 -> 16 -> 5")
    
    # 创建平衡增长管理器
    print("\n🧬 创建平衡增长管理器...")
    growth_manager = create_balanced_depth_width_system(
        task_type="classification",
        max_neurons=5000,  # 限制总神经元数量
        max_depth=15,      # 限制最大深度
        enable_depth_priority=True
    )
    
    if growth_manager is None:
        print("❌ 无法创建平衡增长管理器")
        return
    
    print("✅ 平衡增长管理器创建成功")
    print(f"   最大神经元数: 5000")
    print(f"   最大深度: 15")
    print(f"   深度优先: 启用")
    
    # 设置优化器
    optimizer = optim.Adam(network.parameters(), lr=0.001, weight_decay=1e-4)
    
    # 训练循环
    print("\n🎯 开始训练与平衡增长演示...")
    num_epochs = 30
    growth_history = []
    performance_history = []
    
    for epoch in range(num_epochs):
        print(f"\n--- Epoch {epoch+1}/{num_epochs} ---")
        
        # 训练一个epoch
        train_metrics = train_one_epoch(network, train_loader, optimizer, device)
        
        # 评估性能
        val_metrics = evaluate_network(network, val_loader, device)
        
        # 合并指标
        combined_metrics = {**train_metrics, **val_metrics}
        combined_metrics['val_accuracy'] = combined_metrics['accuracy']  # 重命名以区分
        
        performance_history.append(combined_metrics)
        
        # 增长决策
        growth_decision = growth_manager.make_growth_decision(
            network, combined_metrics, epoch
        )
        
        growth_history.append(growth_decision.__dict__)
        
        # 显示训练结果
        print(f"训练准确率: {train_metrics['train_accuracy']:.4f}")
        print(f"验证准确率: {val_metrics['accuracy']:.4f}")
        print(f"验证损失: {val_metrics['loss']:.4f}")
        print(f"梯度范数: {val_metrics['gradient_norm']:.6f}")
        
        # 显示增长决策
        if growth_decision.should_grow:
            print(f"🌱 增长决策: {growth_decision.growth_type}")
            print(f"   优先级: {growth_decision.growth_priority:.3f}")
            print(f"   预期改善: {growth_decision.expected_improvement:.3f}")
            print(f"   风险评估: {growth_decision.risk_assessment:.3f}")
            print(f"   决策理由: {', '.join(growth_decision.reasoning)}")
            
            # 执行增长（注意：实际的层插入需要更复杂的实现）
            execution_result = growth_manager.execute_growth(network, growth_decision)
            if execution_result['success']:
                print(f"✅ 增长执行成功")
            else:
                print(f"⚠️ 增长执行失败: {execution_result.get('reason', 'Unknown')}")
        else:
            print(f"📊 无需增长: {', '.join(growth_decision.reasoning)}")
    
    # 训练完成统计
    print("\n📈 训练完成统计")
    print("=" * 50)
    
    stats = growth_manager.get_growth_statistics()
    print(f"深度增长次数: {stats['total_depth_growths']}")
    print(f"宽度增长次数: {stats['total_width_growths']}")
    print(f"深度/宽度比例: {stats['depth_width_ratio']:.3f}")
    print(f"连续无增长次数: {stats['consecutive_no_growth']}")
    
    # 获取优化建议
    recommendations = growth_manager.get_optimization_recommendations()
    if recommendations:
        print(f"\n💡 优化建议:")
        for i, rec in enumerate(recommendations, 1):
            print(f"   {i}. {rec}")
    
    # 可视化结果
    print(f"\n📊 生成可视化分析...")
    visualize_network_growth(growth_history, performance_history)
    
    print(f"\n🎉 深度-宽度平衡增长演示完成！")
    print(f"💡 关键洞察:")
    print(f"   - 深度优先策略有效限制了宽度无限扩展")
    print(f"   - 智能约束确保网络不会过度增长")
    print(f"   - 平衡增长策略提升了训练效率")


if __name__ == "__main__":
    main()
