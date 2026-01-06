# -*- coding: utf-8 -*-
"""
神经元级进化 ResNet-50 训练脚本
==============================

使用 LifeResNet50 进行训练，仅执行 Filter 级别的剪枝和生长。
基于 Fisher 信息评估神经元重要性。

用法:
    python train_life_resnet.py [--epochs 100] [--lr 0.001] [--name my_experiment]

创建日期: 2025-12-26
"""

import os
import sys
import argparse
import time
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

# 添加路径
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from models.lnn import LifeResNet50, AdaptiveEvolutionScheduler, EvolutionDataCollector, LNNVisualizer
from data import get_loaders
from configs import lnn_config


def count_filters(model):
    """
    统计模型中的Filter/神经元数量
    
    Returns:
        dict: 包含各层Filter数量统计
    """
    conv_filters = 0
    linear_neurons = 0
    
    for name, m in model.named_modules():
        if hasattr(m, 'out_channels'):
            conv_filters += m.out_channels
        elif hasattr(m, 'out_features') and 'fc' in name:
            linear_neurons += m.out_features
    
    return {
        'conv_filters': conv_filters,
        'linear_neurons': linear_neurons,
        'total': conv_filters + linear_neurons
    }


def train_epoch(model, loader, criterion, optimizer, device):
    """训练一个epoch"""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(loader, desc='Training')
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'acc': f'{100.*correct/total:.2f}%'
        })
    
    return total_loss / len(loader), correct / total


@torch.no_grad()
def validate(model, loader, criterion, device):
    """验证"""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        total_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
    
    return total_loss / len(loader), correct / total


def main():
    parser = argparse.ArgumentParser(description='神经元级进化 ResNet-50 训练')
    parser.add_argument('--epochs', type=int, default=100, help='训练轮数')
    parser.add_argument('--lr', type=float, default=0.001, help='学习率')
    parser.add_argument('--batch-size', type=int, default=32, help='批次大小')
    parser.add_argument('--name', type=str, default=None, help='实验名称')
    parser.add_argument('--save-dir', type=str, default='./experiments/life', help='保存目录')
    parser.add_argument('--num-classes', type=int, default=3, help='分类数（COVID/NORMAL/Viral_Pneumonia）')
    parser.add_argument('--prune-ratio', type=float, default=0.1, help='剪枝比例')
    parser.add_argument('--grow-ratio', type=float, default=0.05, help='生长比例')
    args = parser.parse_args()
    
    # 设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    
    # 实验名称
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    experiment_name = args.name or f"LifeResNet50_{timestamp}"
    save_dir = Path(args.save_dir) / experiment_name
    save_dir.mkdir(parents=True, exist_ok=True)
    
    print("\n" + "=" * 60)
    print("神经元级进化 ResNet-50 训练")
    print("=" * 60)
    print(f"实验名称: {experiment_name}")
    print(f"保存目录: {save_dir}")
    print(f"训练轮数: {args.epochs}")
    print(f"学习率: {args.lr}")
    print(f"剪枝比例: {args.prune_ratio}")
    print(f"生长比例: {args.grow_ratio}")
    print("=" * 60 + "\n")
    
    # 数据
    train_loader, val_loader = get_loaders(mode='lnn')
    if train_loader is None:
        print("错误: 无法加载数据")
        return
    
    # 模型
    model = LifeResNet50(num_classes=args.num_classes)
    model = model.to(device)
    
    initial_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    initial_filters = count_filters(model)
    print(f"初始参数量: {initial_params:,}")
    print(f"初始神经元数: {initial_filters['total']:,} (Conv Filter: {initial_filters['conv_filters']:,}, FC神经元: {initial_filters['linear_neurons']:,})")
    
    # 优化器和调度器
    optimizer = Adam(model.parameters(), lr=args.lr)
    lr_scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.01)
    criterion = nn.CrossEntropyLoss()
    
    # 进化调度器
    evolution_scheduler = AdaptiveEvolutionScheduler(
        total_epochs=args.epochs,
        exploration_ratio=0.3,
        convergence_ratio=0.5,
        exploration_prune_ratio=args.prune_ratio,
        exploration_grow_ratio=args.grow_ratio,
    )
    
    # 数据收集器
    data_collector = EvolutionDataCollector(
        save_dir=str(save_dir),
        experiment_name=experiment_name,
        model_type='life'
    )
    
    # 挂载重要性钩子
    model.attach_importance_hooks()
    
    best_val_acc = 0.0
    best_model_path = None
    
    for epoch in range(args.epochs):
        epoch_start = time.time()
        
        # 获取当前阶段和进化率
        phase = evolution_scheduler.get_phase(epoch)
        rates = evolution_scheduler.get_rates(epoch)
        
        # 训练
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        
        # 验证
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        
        # 学习率调度
        lr_scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']
        
        # 进化操作（仅神经元级）
        evolved = False
        evolution_stats = {}
        if rates.enable_evolution:
            model.train()
            evolution_stats = model.evolve(
                optimizer,
                prune_ratio=rates.filter_prune_ratio,
                grow_ratio=rates.filter_grow_ratio,
            )
            evolved = True
            evolution_scheduler.step()
            
            # 清理显存
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        
        # 获取稀疏度统计
        sparsity_stats = model.get_sparsity_stats() if hasattr(model, 'get_sparsity_stats') else {}
        
        epoch_time = time.time() - epoch_start
        
        # 打印进度
        evolved_str = "✓" if evolved else "✗"
        print(f"\nEpoch {epoch:3d} [{phase:12s}] | "
              f"Train: {train_loss:.4f}/{train_acc:.4f} | "
              f"Val: {val_loss:.4f}/{val_acc:.4f} | "
              f"LR: {current_lr:.6f} | Evolved: {evolved_str}")
        
        if evolved:
            current_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            current_filters = count_filters(model)
            compression = initial_params / current_params if current_params > 0 else 1.0
            filter_reduction = 1 - current_filters['total'] / initial_filters['total'] if initial_filters['total'] > 0 else 0
            filter_sparsity = sparsity_stats.get('filter_sparsity', 0.0)
            
            # 提取生长统计
            grown_filters = 0
            if evolution_stats:
                for layer_stats in evolution_stats.values():
                    if isinstance(layer_stats, dict):
                        grown_filters += layer_stats.get('grown_filters', 0)
                        for key, val in layer_stats.items():
                            if isinstance(val, dict):
                                grown_filters += val.get('grown_filters', 0)
            
            print(f"  参数量: {current_params:,} (压缩比: {compression:.2f}x)")
            print(f"  神经元: 当前{current_filters['total']:,} (累计剪枝: {filter_reduction:.1%}, 本轮生长: +{grown_filters})")
            print(f"  连接: 与神经元同步变化 [神经元级进化不单独操作连接]")
            print(f"  本轮进化率: Filter剪枝/生长={rates.filter_prune_ratio:.2%}/{rates.filter_grow_ratio:.2%}")
        
        # 保存最佳模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_path = save_dir / 'best.pth'
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_val_acc': best_val_acc,
                'model_type': 'life',
            }, best_model_path)
            print(f"  ★ 新的最佳模型! Val Acc: {val_acc:.4f}")
    
    # 移除钩子
    model.detach_importance_hooks()
    
    # 保存最终模型
    final_path = save_dir / 'final.pth'
    torch.save({
        'epoch': args.epochs,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'best_val_acc': best_val_acc,
        'model_type': 'life',
    }, final_path)
    
    # 最终统计
    final_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    compression = initial_params / final_params if final_params > 0 else 1.0
    
    print("\n" + "=" * 60)
    print("训练完成!")
    print("=" * 60)
    print(f"最佳验证准确率: {best_val_acc:.4f}")
    print(f"初始参数量: {initial_params:,}")
    print(f"最终参数量: {final_params:,}")
    print(f"压缩比: {compression:.2f}x")
    print(f"最佳模型: {best_model_path}")
    print(f"最终模型: {final_path}")
    print("=" * 60)


if __name__ == '__main__':
    main()

