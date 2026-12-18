# -*- coding: utf-8 -*-
"""
统一进化训练示例
=================

展示如何使用统一进化 ResNet 进行医学影像分类训练。

特点：
1. 同一网络层同时支持神经元级 + 连接级进化
2. 使用余弦退火策略调节进化率
3. 除输入层和输出层外，所有层使用统一进化技术

用法:
    python examples/train_unified_evolution.py --epochs 100 --depth 50
    python examples/train_unified_evolution.py --quick  # 快速测试
"""

import os
import sys
import argparse
import time
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models.lnn import (
    # 统一进化组件
    UnifiedResNetMedical,
    unified_resnet18,
    unified_resnet34,
    unified_resnet50,
    # 进化系统
    CosineAnnealingEvolutionScheduler,
    UnifiedEvolutionWrapper,
)


def create_dummy_data(num_samples: int = 100, num_classes: int = 3, 
                      img_size: int = 224, in_channels: int = 3):
    """创建虚拟数据用于测试"""
    x = torch.randn(num_samples, in_channels, img_size, img_size)
    y = torch.randint(0, num_classes, (num_samples,))
    return TensorDataset(x, y)


def train_epoch(model, loader, criterion, wrapper, scheduler_config, 
                epoch, device, global_step):
    """训练一个 epoch"""
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for batch_idx, (inputs, targets) in enumerate(loader):
        inputs, targets = inputs.to(device), targets.to(device)
        
        wrapper.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        wrapper.step()
        
        total_loss += loss.item()
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()
        
        global_step += 1
        
        # 检查是否应该执行进化手术
        if scheduler_config['phase'] != 'warmup':
            interval = scheduler_config.get('surgery_interval', 50)
            if interval != float('inf') and global_step % interval == 0:
                print(f"\n[Epoch {epoch}] Step {global_step}: 执行进化手术...")
                print(f"  进化率: Filter剪枝={scheduler_config.get('filter_prune_rate', 0):.2%}, "
                      f"Filter生长={scheduler_config.get('filter_grow_rate', 0):.2%}")
                print(f"          连接剪枝={scheduler_config.get('connection_prune_rate', 0):.2%}, "
                      f"连接生长={scheduler_config.get('connection_grow_rate', 0):.2%}")
                
                stats = wrapper.evolve(scheduler_config)
                
                # 详细的神经元级（Filter级）进化日志
                print(f"\n  === 神经元级（Filter级）进化 ===")
                print(f"  主动 Filter 剪枝: {stats.get('total_pruned_filters', 0)} 个")
                print(f"  Mitosis Filter 生长: {stats.get('total_grown_filters', 0)} 个")
                
                # 详细的连接级进化日志
                print(f"\n  === 连接级进化 ===")
                print(f"  连接剪枝: {stats.get('total_pruned_connections', 0)} 个")
                print(f"  连接生长: {stats.get('total_grown_connections', 0)} 个")
                
                # 打印每层的统计
                for layer_name in ['layer1', 'layer2', 'layer3', 'layer4']:
                    layer_stats = stats.get(layer_name, [])
                    if layer_stats:
                        total_pruned_f = sum(
                            b['output'].get('pruned_filters_active', 0) + 
                            b['output'].get('pruned_filters_passive', 0)
                            for b in layer_stats if isinstance(b.get('output'), dict)
                        )
                        total_pruned_c = sum(
                            b['output'].get('pruned_connections', 0)
                            for b in layer_stats if isinstance(b.get('output'), dict)
                        )
                        if total_pruned_f > 0 or total_pruned_c > 0:
                            print(f"  {layer_name}: Filter剪枝={total_pruned_f}, 连接剪枝={total_pruned_c}")
    
    acc = 100. * correct / total
    avg_loss = total_loss / len(loader)
    
    return avg_loss, acc, global_step


def evaluate(model, loader, criterion, device):
    """评估模型"""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
    
    acc = 100. * correct / total
    avg_loss = total_loss / len(loader)
    
    return avg_loss, acc


def main():
    parser = argparse.ArgumentParser(description='统一进化 ResNet 训练')
    parser.add_argument('--epochs', type=int, default=100, help='训练轮数')
    parser.add_argument('--batch-size', type=int, default=16, help='批次大小')
    parser.add_argument('--lr', type=float, default=0.001, help='学习率')
    parser.add_argument('--depth', type=int, default=50, choices=[18, 34, 50], 
                        help='ResNet 深度')
    parser.add_argument('--num-classes', type=int, default=3, help='分类数量')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--quick', action='store_true', help='快速测试模式')
    
    # 进化参数
    parser.add_argument('--filter-prune-rate', type=float, default=0.10, help='Filter 剪枝基础率')
    parser.add_argument('--filter-grow-rate', type=float, default=0.05, help='Filter 生长基础率')
    parser.add_argument('--conn-prune-rate', type=float, default=0.15, help='连接剪枝基础率')
    parser.add_argument('--conn-grow-rate', type=float, default=0.08, help='连接生长基础率')
    parser.add_argument('--surgery-interval', type=int, default=50, help='手术间隔（步数）')
    
    args = parser.parse_args()
    
    # 快速测试模式
    if args.quick:
        args.epochs = 5
        args.batch_size = 4
        args.surgery_interval = 10
        print("[快速测试模式] epochs=5, batch_size=4, surgery_interval=10")
    
    print("=" * 60)
    print("统一进化 ResNet 训练")
    print("=" * 60)
    print(f"设备: {args.device}")
    print(f"深度: ResNet-{args.depth}")
    print(f"轮数: {args.epochs}")
    print(f"批次: {args.batch_size}")
    print(f"Filter 剪枝率: {args.filter_prune_rate}")
    print(f"连接剪枝率: {args.conn_prune_rate}")
    print("=" * 60)
    
    # 创建模型
    print("\n[1] 创建 UnifiedResNet 模型...")
    if args.depth == 18:
        model = unified_resnet18(num_classes=args.num_classes)
    elif args.depth == 34:
        model = unified_resnet34(num_classes=args.num_classes)
    else:
        model = unified_resnet50(num_classes=args.num_classes)
    
    model = model.to(args.device)
    print(model.get_architecture_summary())
    
    # 创建数据
    print("\n[2] 创建数据加载器...")
    train_data = create_dummy_data(200 if not args.quick else 32, args.num_classes)
    val_data = create_dummy_data(50 if not args.quick else 8, args.num_classes)
    
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=args.batch_size)
    
    print(f"训练样本: {len(train_data)}, 验证样本: {len(val_data)}")
    
    # 创建优化器和损失函数
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()
    
    # 创建统一进化包装器
    print("\n[3] 创建统一进化包装器...")
    wrapper = UnifiedEvolutionWrapper(optimizer, model, min_filters=4)
    
    # 挂载重要性评估钩子
    wrapper.attach_hooks()
    
    # 创建余弦退火调度器
    print("\n[4] 创建余弦退火进化调度器...")
    scheduler = CosineAnnealingEvolutionScheduler(
        total_epochs=args.epochs,
        base_filter_prune_rate=args.filter_prune_rate,
        base_filter_grow_rate=args.filter_grow_rate,
        base_connection_prune_rate=args.conn_prune_rate,
        base_connection_grow_rate=args.conn_grow_rate,
        explore_ratio=0.15,
        converge_ratio=0.70,
        base_surgery_interval=args.surgery_interval,
        warmup_epochs=2 if not args.quick else 1,
    )
    
    phase_info = scheduler.get_phase_info()
    print(f"预热结束: epoch {phase_info['warmup_end']}")
    print(f"探索结束: epoch {phase_info['explore_end']}")
    print(f"收敛结束: epoch {phase_info['converge_end']}")
    
    # 训练循环
    print("\n[5] 开始训练...")
    print("-" * 60)
    
    global_step = 0
    best_acc = 0
    
    for epoch in range(args.epochs):
        start_time = time.time()
        
        # 获取当前进化配置
        entropy = wrapper.compute_fisher_entropy()
        config = scheduler.get_rates(epoch, entropy)
        
        # 训练
        train_loss, train_acc, global_step = train_epoch(
            model, train_loader, criterion, wrapper, config,
            epoch, args.device, global_step
        )
        
        # 验证
        val_loss, val_acc = evaluate(model, val_loader, criterion, args.device)
        
        epoch_time = time.time() - start_time
        
        # 打印结果
        print(f"Epoch {epoch:3d}/{args.epochs} | "
              f"Phase: {config['phase']:15s} | "
              f"Train Loss: {train_loss:.4f} Acc: {train_acc:.1f}% | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.1f}% | "
              f"Time: {epoch_time:.1f}s")
        
        # 每 10 个 epoch 打印稀疏度统计
        if (epoch + 1) % 10 == 0 or epoch == args.epochs - 1:
            sparsity_stats = model.get_sparsity_stats()
            conn_sparsities = [s['sparsity'] for s in sparsity_stats['connection_sparsity']]
            if conn_sparsities:
                print(f"  [稀疏度] 连接平均: {conn_sparsities[0]} ~ {conn_sparsities[-1]}")
        
        if val_acc > best_acc:
            best_acc = val_acc
    
    # 卸载钩子
    wrapper.detach_hooks()
    
    # 打印最终统计
    print("\n" + "=" * 60)
    print("训练完成")
    print("=" * 60)
    print(f"最佳验证准确率: {best_acc:.2f}%")
    wrapper.print_summary()
    
    # 打印最终架构
    print("\n最终架构:")
    model.print_architecture()


if __name__ == '__main__':
    main()

