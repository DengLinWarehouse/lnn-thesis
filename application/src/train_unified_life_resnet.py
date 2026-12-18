# -*- coding: utf-8 -*-
"""
统一融合进化 ResNet-50 训练脚本
==============================

使用 UnifiedLifeResNet50 进行训练，同时执行神经元级和连接级进化。
这是 LNN 技术的完整形态，推荐使用。

用法:
    python train_unified_life_resnet.py [--epochs 100] [--lr 0.001] [--name my_experiment]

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

from models.lnn import UnifiedLifeResNet50, AdaptiveEvolutionScheduler, EvolutionDataCollector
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
    parser = argparse.ArgumentParser(description='统一融合进化 ResNet-50 训练')
    parser.add_argument('--epochs', type=int, default=100, help='训练轮数')
    parser.add_argument('--lr', type=float, default=0.001, help='学习率')
    parser.add_argument('--batch-size', type=int, default=32, help='批次大小')
    parser.add_argument('--name', type=str, default=None, help='实验名称')
    parser.add_argument('--save-dir', type=str, default='./experiments/unified', help='保存目录')
    parser.add_argument('--num-classes', type=int, default=3, help='分类数（COVID/NORMAL/Viral_Pneumonia）')
    # LNN协同进化原则（重新设计）：保守的主动Filter剪枝 + 严格的被动死亡
    parser.add_argument('--filter-prune-ratio', type=float, default=0.1, help='Filter剪枝比例（实际使用1/10，即1%保守剪枝）')
    parser.add_argument('--connection-prune-ratio', type=float, default=0.1, help='连接剪枝比例')
    parser.add_argument('--filter-grow-ratio', type=float, default=0.05, help='Filter生长比例（恢复被动死亡损失的容量）')
    parser.add_argument('--connection-grow-ratio', type=float, default=0.05, help='连接生长比例')
    # 🆕 方案A：Filter感知连接剪枝
    parser.add_argument('--use-filter-aware', action='store_true', help='启用Filter感知连接剪枝（方案A）')
    parser.add_argument('--filter-importance-weight', type=float, default=0.5, help='Filter重要性权重α (0=纯连接, 1=纯Filter感知)')
    args = parser.parse_args()
    
    # 设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    
    # 实验名称
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    experiment_name = args.name or f"UnifiedLifeResNet50_{timestamp}"
    save_dir = Path(args.save_dir) / experiment_name
    save_dir.mkdir(parents=True, exist_ok=True)
    
    print("\n" + "=" * 60)
    print("统一融合进化 ResNet-50 训练 (LNN协同进化)")
    print("=" * 60)
    print(f"实验名称: {experiment_name}")
    print(f"保存目录: {save_dir}")
    print(f"训练轮数: {args.epochs}")
    print(f"学习率: {args.lr}")
    print("--- LNN协同进化原则 ---")
    if args.use_filter_aware:
        print("  🆕 方案A: Filter感知连接剪枝 (启用)")
        print(f"     Filter重要性权重 α={args.filter_importance_weight}")
        print("  连接级: Filter感知剪枝（优先剪枝弱Filter的连接，触发被动死亡）")
    else:
        print("  连接级: 主动剪枝+生长（细粒度，基于连接重要性）")
    print("  神经元级: 被动死亡+生长（粗粒度，基于Filter生存状态）")
    print(f"连接剪枝/生长比例: {args.connection_prune_ratio}/{args.connection_grow_ratio}")
    print(f"Filter剪枝/生长比例: {args.filter_prune_ratio * 0.1:.1%}/{args.filter_grow_ratio} (保守模式)")
    print("=" * 60 + "\n")
    
    # 数据
    train_loader, val_loader = get_loaders(mode='lnn')
    if train_loader is None:
        print("错误: 无法加载数据")
        return
    
    # 模型
    model = UnifiedLifeResNet50(num_classes=args.num_classes)
    model = model.to(device)
    
    # 获取初始统计
    initial_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    initial_connections = model.total_connections if hasattr(model, 'total_connections') else initial_params
    max_connections = model.max_connections if hasattr(model, 'max_connections') else initial_connections
    initial_filters = count_filters(model)
    
    print(f"初始参数量: {initial_params:,}")
    print(f"初始连接数: {initial_connections:,}")
    print(f"初始神经元数: {initial_filters['total']:,} (Conv Filter: {initial_filters['conv_filters']:,}, FC神经元: {initial_filters['linear_neurons']:,})")
    
    # 优化器和调度器
    optimizer = Adam(model.parameters(), lr=args.lr)
    lr_scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.01)
    criterion = nn.CrossEntropyLoss()
    
    # 进化调度器
    # 注意：exploration_prune_ratio 是连接剪枝的基准
    # Filter剪枝由 filter_prune_multiplier 控制，设为 1.0 表示使用 args.filter_prune_ratio
    # 在 UnifiedLifeBottleneck 中会再乘以 0.1 变成保守模式 (1%)
    evolution_scheduler = AdaptiveEvolutionScheduler(
        total_epochs=args.epochs,
        exploration_ratio=0.3,
        convergence_ratio=0.5,
        exploration_prune_ratio=args.connection_prune_ratio,
        exploration_grow_ratio=args.connection_grow_ratio,
        separate_filter_connection=True,
        filter_prune_multiplier=1.0,  # 启用Filter剪枝（在block中会变成保守模式）
    )
    
    # 数据收集器
    data_collector = EvolutionDataCollector(
        save_dir=str(save_dir),
        experiment_name=experiment_name,
        model_type='unified'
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
        
        # 进化操作（双粒度）- 带准确率保护
        evolved = False
        evolution_stats = {}
        # 准确率保护：如果当前准确率低于最佳准确率超过10%，则跳过进化
        acc_drop = best_val_acc - val_acc if best_val_acc > 0 else 0
        should_evolve = rates.enable_evolution and acc_drop < 0.10
        
        if should_evolve:
            model.train()
            evolution_stats = model.evolve(
                optimizer,
                filter_prune_ratio=rates.filter_prune_ratio,
                connection_prune_ratio=rates.connection_prune_ratio,
                filter_grow_ratio=rates.filter_grow_ratio,
                connection_grow_ratio=rates.connection_grow_ratio,
                use_filter_aware_pruning=args.use_filter_aware,  # 🆕 方案A
                filter_importance_weight=args.filter_importance_weight,  # 🆕 α参数
            )
            evolved = True
            evolution_scheduler.step()
        elif rates.enable_evolution and acc_drop >= 0.10:
            print(f"  ⚠ 准确率下降 {acc_drop:.1%}，暂停进化以保护模型性能")
            
            # 清理显存
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        
        # 获取稀疏度统计
        sparsity_stats = model.get_sparsity_stats() if hasattr(model, 'get_sparsity_stats') else {}
        connection_sparsity = sparsity_stats.get('connection_sparsity', 0.0)
        filter_sparsity = sparsity_stats.get('filter_sparsity', 0.0)
        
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
            current_connections = model.total_connections if hasattr(model, 'total_connections') else 0
            initial_connections = model.max_connections if hasattr(model, 'max_connections') else current_connections
            compression = initial_params / current_params if current_params > 0 else 1.0
            filter_reduction = 1 - current_filters['total'] / initial_filters['total'] if initial_filters['total'] > 0 else 0
            connection_reduction = 1 - current_connections / initial_connections if initial_connections > 0 else 0
            
            # 提取生长统计
            grown_connections = 0
            grown_filters = 0
            if evolution_stats:
                for layer_stats in evolution_stats.values():
                    if isinstance(layer_stats, dict):
                        grown_connections += layer_stats.get('grown_connections', 0)
                        grown_filters += layer_stats.get('mid_channel_grown', 0)
                        # 递归检查子层
                        for key, val in layer_stats.items():
                            if isinstance(val, dict):
                                grown_connections += val.get('grown_connections', 0)
            
            print(f"  参数量: {current_params:,} (压缩比: {compression:.2f}x)")
            print(f"  神经元: 当前{current_filters['total']:,} (累计剪枝: {filter_reduction:.1%}, 本轮生长: +{grown_filters})")
            print(f"  连接: 当前{current_connections:,} (累计剪枝: {connection_reduction:.1%}, 本轮生长: +{grown_connections})")
            print(f"  本轮进化率: Filter剪枝/生长={rates.filter_prune_ratio:.2%}/{rates.filter_grow_ratio:.2%}, "
                  f"连接剪枝/生长={rates.connection_prune_ratio:.2%}/{rates.connection_grow_ratio:.2%}")
        
        # 保存最佳模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_path = save_dir / 'best.pth'
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_val_acc': best_val_acc,
                'model_type': 'unified',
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
        'model_type': 'unified',
    }, final_path)
    
    # 最终统计
    final_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    compression = initial_params / final_params if final_params > 0 else 1.0
    final_sparsity = model.get_sparsity_stats() if hasattr(model, 'get_sparsity_stats') else {}
    
    print("\n" + "=" * 60)
    print("训练完成!")
    print("=" * 60)
    print(f"最佳验证准确率: {best_val_acc:.4f}")
    print(f"初始参数量: {initial_params:,}")
    print(f"最终参数量: {final_params:,}")
    print(f"压缩比: {compression:.2f}x")
    print(f"最终连接稀疏度: {final_sparsity.get('connection_sparsity', 0):.1%}")
    print(f"最终Filter稀疏度: {final_sparsity.get('filter_sparsity', 0):.1%}")
    print(f"最佳模型: {best_model_path}")
    print(f"最终模型: {final_path}")
    print("=" * 60)


if __name__ == '__main__':
    main()

