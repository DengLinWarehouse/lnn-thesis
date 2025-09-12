# -*- coding: utf-8 -*-
"""
CIFAR-100 激进式进化策略训练示例
使用真实的CIFAR-100数据集演示激进式进化功能

作者：DengLinWarehouse
版本：v1.0
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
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


def load_cifar100_data(batch_size=32):
    """加载CIFAR-100数据集"""
    print("📊 加载CIFAR-100数据集...")
    
    # 数据预处理
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
    ])
    
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
    ])
    
    # 加载数据集
    train_dataset = torchvision.datasets.CIFAR100(
        root='./dataset', train=True, download=True, transform=transform_train
    )
    test_dataset = torchvision.datasets.CIFAR100(
        root='./dataset', train=False, download=True, transform=transform_test
    )
    
    # 创建数据加载器
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    
    print(f"✅ 数据集加载完成")
    print(f"   训练样本数: {len(train_dataset)}")
    print(f"   测试样本数: {len(test_dataset)}")
    print(f"   批次大小: {batch_size}")
    
    return train_loader, test_loader


def evaluate_network(network: nn.Module, data_loader: DataLoader, device: torch.device) -> Dict[str, float]:
    """评估网络性能"""
    network.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    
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
    
    accuracy = correct / total
    avg_loss = total_loss / len(data_loader)
    
    return {
        'accuracy': accuracy,
        'loss': avg_loss,
        'gradient_norm': 1.0  # 简化，实际应该计算真实梯度范数
    }


def train_one_epoch(network: nn.Module, train_loader: DataLoader, 
                   optimizer: optim.Optimizer, device: torch.device) -> Dict[str, float]:
    """训练一个epoch"""
    network.train()
    total_loss = 0.0
    correct = 0
    total = 0
    
    criterion = nn.CrossEntropyLoss()
    
    for batch_idx, (inputs, targets) in enumerate(train_loader):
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
        
        # 每100个batch打印一次进度
        if batch_idx % 100 == 0:
            print(f'   Batch [{batch_idx}/{len(train_loader)}] '
                  f'Loss: {loss.item():.4f} '
                  f'Acc: {100.*correct/total:.2f}%')
    
    accuracy = correct / total
    avg_loss = total_loss / len(train_loader)
    
    return {
        'accuracy': accuracy,
        'loss': avg_loss
    }


def main():
    """主函数"""
    print("🚀 CIFAR-100 激进式进化策略训练")
    print("=" * 60)
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🔧 使用设备: {device}")
    
    # 加载数据
    train_loader, test_loader = load_cifar100_data(batch_size=128)
    
    # 方式1: 使用自适应网络初始化（推荐）
    print("\n🏗️ 创建自适应网络...")
    network, init_config = create_adaptive_network_from_data(
        train_loader, 
        task_type="classification",
        force_poor_network=False  # 设为True可以测试从差网络开始的进化能力
    )
    network = network.to(device)
    
    print(f"✅ 网络创建完成")
    print(f"   网络类型: {init_config['architecture_config']['network_type']}")
    print(f"   初始深度: {init_config['architecture_config']['initial_depth']}")
    print(f"   复杂度等级: {init_config['complexity_analysis']['complexity_level']}")
    print(f"   初始策略: {init_config['evolution_config']['strategy_name']}")
    
    # 创建优化器
    optimizer = optim.Adam(network.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50)
    
    # 创建激进式进化协调器
    print("\n🧬 创建激进式进化协调器...")
    coordinator = create_aggressive_evolution_system()
    
    # 训练循环
    print("\n🎯 开始训练...")
    num_epochs = 50
    best_accuracy = 0.0
    
    for epoch in range(num_epochs):
        print(f"\n--- Epoch {epoch+1}/{num_epochs} ---")
        
        # 训练一个epoch
        train_metrics = train_one_epoch(network, train_loader, optimizer, device)
        
        # 评估网络性能
        val_metrics = evaluate_network(network, test_loader, device)
        
        # 合并训练和验证指标
        metrics = {**train_metrics, **val_metrics}
        
        # 协调进化步骤
        evolution_result = coordinator.coordinate_evolution_step(
            network, metrics, epoch, optimizer
        )
        
        # 更新学习率
        scheduler.step()
        
        # 打印训练结果
        print(f"训练准确率: {train_metrics['accuracy']:.4f}")
        print(f"验证准确率: {val_metrics['accuracy']:.4f}")
        print(f"验证损失: {val_metrics['loss']:.4f}")
        print(f"当前策略: {evolution_result['performance_summary'].get('current_strategy', 'unknown')}")
        
        # 显示进化事件
        if evolution_result.get('strategy_changed', False):
            new_strategy = evolution_result.get('new_strategy', 'unknown')
            print(f"🔄 策略切换: {new_strategy}")
        
        if evolution_result.get('network_modified', False):
            insertions = evolution_result.get('insertions_made', [])
            print(f"🌱 网络进化: 插入了 {len(insertions)} 个新层")
            for insertion in insertions:
                print(f"   - 位置{insertion['position']}: {insertion['layer_type']} "
                      f"(策略: {insertion['strategy']}, 评分: {insertion['score']:.3f})")
        
        if evolution_result.get('rescue_mode_activated', False):
            print(f"🚨 救援模式激活")
        
        # 保存最佳模型
        if val_metrics['accuracy'] > best_accuracy:
            best_accuracy = val_metrics['accuracy']
            torch.save({
                'epoch': epoch,
                'model_state_dict': network.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'accuracy': best_accuracy,
                'evolution_config': init_config
            }, 'best_aggressive_evolution_model.pth')
            print(f"💾 保存最佳模型 (准确率: {best_accuracy:.4f})")
    
    # 训练完成统计
    print("\n📈 训练完成！")
    final_stats = coordinator.get_evolution_statistics()
    
    print(f"最佳验证准确率: {best_accuracy:.4f}")
    print(f"总进化步骤: {final_stats['total_evolution_steps']}")
    print(f"策略切换次数: {final_stats['strategy_switches']}")
    print(f"救援模式激活次数: {final_stats['rescue_mode_activations']}")
    print(f"总插入层数: {final_stats['total_insertions']}")
    
    print(f"\n策略使用统计:")
    for strategy, count in final_stats['strategy_usage'].items():
        print(f"  {strategy}: {count} 次")
    
    # 生成进化报告
    print("\n📋 生成进化报告...")
    evolution_report = coordinator.export_evolution_report()
    
    print("优化建议:")
    for recommendation in evolution_report['recommendations']:
        print(f"  - {recommendation}")
    
    print("\n🎉 CIFAR-100 激进式进化训练完成！")
    print(f"最佳模型已保存为: best_aggressive_evolution_model.pth")


if __name__ == "__main__":
    main()
