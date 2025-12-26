#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
LNN ResNet CIFAR-10/100 验证实验

展示统一进化层 (UnifiedLifeXxx) 在 ResNet 架构上的完整训练流程：
- 神经元级进化（Filter 剪枝/生长）
- 连接级进化（Connection 剪枝/生长）
- 余弦退火调度
- 完整的进化日志

Usage:
    python experiments/train_lnn_resnet_cifar.py --dataset cifar10 --model resnet18 --epochs 100
    python experiments/train_lnn_resnet_cifar.py --dataset cifar100 --model resnet50 --epochs 200
"""

import argparse
import os
import sys
import time
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models.lnn_resnet import (
    LNNResNet18_CIFAR, LNNResNet34, LNNResNet50_CIFAR, 
    LNNResNet101, LNNResNet152
)
from src.schedulers.evolution_scheduler import AdaptiveEvolutionScheduler


def get_dataset(dataset_name: str, data_dir: str = './data'):
    """获取 CIFAR 数据集"""
    
    # CIFAR 标准预处理
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    
    if dataset_name == 'cifar10':
        train_dataset = torchvision.datasets.CIFAR10(
            root=data_dir, train=True, download=True, transform=transform_train
        )
        test_dataset = torchvision.datasets.CIFAR10(
            root=data_dir, train=False, download=True, transform=transform_test
        )
        num_classes = 10
    elif dataset_name == 'cifar100':
        train_dataset = torchvision.datasets.CIFAR100(
            root=data_dir, train=True, download=True, transform=transform_train
        )
        test_dataset = torchvision.datasets.CIFAR100(
            root=data_dir, train=False, download=True, transform=transform_test
        )
        num_classes = 100
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    
    return train_dataset, test_dataset, num_classes


def get_model(model_name: str, num_classes: int, device: torch.device):
    """获取 LNN ResNet 模型"""
    
    model_map = {
        'resnet18': LNNResNet18_CIFAR,
        'resnet50': LNNResNet50_CIFAR,
    }
    
    if model_name not in model_map:
        raise ValueError(f"Unknown model: {model_name}. Available: {list(model_map.keys())}")
    
    model = model_map[model_name](num_classes=num_classes)
    return model.to(device)


def train_epoch(model, train_loader, criterion, optimizer, device, epoch):
    """训练一个 epoch"""
    model.train()
    
    running_loss = 0.0
    correct = 0
    total = 0
    
    for batch_idx, (inputs, targets) in enumerate(train_loader):
        inputs, targets = inputs.to(device), targets.to(device)
        
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()
        
        if (batch_idx + 1) % 100 == 0:
            print(f'  Batch [{batch_idx+1}/{len(train_loader)}] '
                  f'Loss: {running_loss/(batch_idx+1):.4f} '
                  f'Acc: {100.*correct/total:.2f}%')
    
    return running_loss / len(train_loader), 100. * correct / total


def evaluate(model, test_loader, criterion, device):
    """评估模型"""
    model.eval()
    
    test_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            test_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
    
    return test_loss / len(test_loader), 100. * correct / total


def evolve_model(model, optimizer, scheduler, epoch):
    """执行模型进化"""
    
    # 获取当前进化率
    rates = scheduler.get_rates(epoch)
    phase = rates.get('phase', 'unknown')
    prune_rate = rates.get('prune_rate', 0.1)
    grow_rate = rates.get('grow_rate', 0.1)
    
    # 连接级和 Filter 级使用相同的基础率，但 Filter 级稍低
    connection_prune = prune_rate
    connection_grow = grow_rate
    filter_prune = prune_rate * 0.5  # Filter 级剪枝更保守
    filter_grow = grow_rate * 0.5    # Filter 级生长更保守
    
    print(f"\n{'='*60}")
    print(f"进化阶段: {phase}")
    print(f"连接剪枝率: {connection_prune:.4f}")
    print(f"连接生长率: {connection_grow:.4f}")
    print(f"Filter剪枝率: {filter_prune:.4f}")
    print(f"Filter生长率: {filter_grow:.4f}")
    print(f"{'='*60}")
    
    # 执行进化
    stats = model.evolve(
        optimizer,
        connection_prune_ratio=connection_prune,
        connection_grow_ratio=connection_grow,
        filter_prune_ratio=filter_prune,
        filter_grow_ratio=filter_grow,
        evolve_internal_dims=True,  # 进化内部维度
        evolve_stem=True,           # 进化 Stem 层
        evolve_classifier=True      # 进化分类器
    )
    
    print(f"\n进化后稀疏度: {model.total_sparsity:.2%}")
    print(f"{'='*60}\n")
    
    return stats


def main():
    parser = argparse.ArgumentParser(description='LNN ResNet CIFAR 训练')
    
    # 数据集参数
    parser.add_argument('--dataset', type=str, default='cifar10',
                        choices=['cifar10', 'cifar100'], help='数据集')
    parser.add_argument('--data-dir', type=str, default='./data', help='数据目录')
    
    # 模型参数
    parser.add_argument('--model', type=str, default='resnet18',
                        choices=['resnet18', 'resnet50'], help='模型架构')
    
    # 训练参数
    parser.add_argument('--epochs', type=int, default=100, help='训练轮数')
    parser.add_argument('--batch-size', type=int, default=128, help='批次大小')
    parser.add_argument('--lr', type=float, default=0.1, help='初始学习率')
    parser.add_argument('--momentum', type=float, default=0.9, help='SGD 动量')
    parser.add_argument('--weight-decay', type=float, default=5e-4, help='权重衰减')
    
    # 进化参数
    parser.add_argument('--evolve-start', type=int, default=10, help='开始进化的 epoch')
    parser.add_argument('--evolve-interval', type=int, default=5, help='进化间隔')
    parser.add_argument('--max-prune-rate', type=float, default=0.1, help='最大剪枝率')
    parser.add_argument('--max-grow-rate', type=float, default=0.5, help='最大生长率')
    
    # 其他参数
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    parser.add_argument('--save-dir', type=str, default='./checkpoints', help='保存目录')
    parser.add_argument('--log-interval', type=int, default=10, help='日志间隔')
    
    args = parser.parse_args()
    
    # 设置随机种子
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
    
    # 设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 创建保存目录
    os.makedirs(args.save_dir, exist_ok=True)
    
    # 加载数据集
    print(f"\n加载数据集: {args.dataset}")
    train_dataset, test_dataset, num_classes = get_dataset(args.dataset, args.data_dir)
    
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, 
        num_workers=4, pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=4, pin_memory=True
    )
    
    print(f"训练集大小: {len(train_dataset)}")
    print(f"测试集大小: {len(test_dataset)}")
    print(f"类别数: {num_classes}")
    
    # 创建模型
    print(f"\n创建模型: LNN-{args.model.upper()}")
    model = get_model(args.model, num_classes, device)
    
    # 挂载重要性钩子
    model.attach_importance_hooks()
    
    print(f"初始参数量: {sum(p.numel() for p in model.parameters()):,}")
    print(f"初始稀疏度: {model.total_sparsity:.2%}")
    
    # 优化器和学习率调度器
    optimizer = optim.SGD(
        model.parameters(), lr=args.lr, 
        momentum=args.momentum, weight_decay=args.weight_decay
    )
    lr_scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    
    # 进化调度器
    evolution_scheduler = AdaptiveEvolutionScheduler(
        total_epochs=args.epochs,
        base_prune_rate=args.max_prune_rate,
        base_grow_rate=args.max_grow_rate,
        explore_phase_ratio=0.3,     # 30% 探索阶段
        finetune_phase_ratio=0.8,    # 80% 开始微调（收敛阶段占 50%）
        min_rate=0.02,               # 收敛期最小手术率
        finetune_rate=0.01           # 精调期手术率
    )
    
    # 损失函数
    criterion = nn.CrossEntropyLoss()
    
    # 训练记录
    best_acc = 0.0
    history = {
        'train_loss': [], 'train_acc': [],
        'test_loss': [], 'test_acc': [],
        'sparsity': [], 'lr': []
    }
    
    print(f"\n{'='*60}")
    print(f"开始训练 - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*60}")
    
    start_time = time.time()
    
    for epoch in range(args.epochs):
        epoch_start = time.time()
        current_lr = optimizer.param_groups[0]['lr']
        
        print(f"\n[Epoch {epoch+1}/{args.epochs}] LR: {current_lr:.6f}")
        
        # 训练
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device, epoch)
        
        # 评估
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)
        
        # 学习率调度
        lr_scheduler.step()
        
        # 进化（在指定 epoch 后，每隔一定间隔执行）
        if epoch >= args.evolve_start and (epoch - args.evolve_start) % args.evolve_interval == 0:
            evolve_model(model, optimizer, evolution_scheduler, epoch)
        
        # 记录
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['test_loss'].append(test_loss)
        history['test_acc'].append(test_acc)
        history['sparsity'].append(model.total_sparsity)
        history['lr'].append(current_lr)
        
        epoch_time = time.time() - epoch_start
        
        print(f"  训练 - Loss: {train_loss:.4f}, Acc: {train_acc:.2f}%")
        print(f"  测试 - Loss: {test_loss:.4f}, Acc: {test_acc:.2f}%")
        print(f"  稀疏度: {model.total_sparsity:.2%}, 耗时: {epoch_time:.1f}s")
        
        # 保存最佳模型
        if test_acc > best_acc:
            best_acc = test_acc
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_acc': best_acc,
                'sparsity': model.total_sparsity,
                'args': vars(args)
            }
            torch.save(checkpoint, os.path.join(args.save_dir, 'best_model.pth'))
            print(f"  ★ 新最佳模型! Acc: {best_acc:.2f}%")
    
    # 训练完成
    total_time = time.time() - start_time
    
    print(f"\n{'='*60}")
    print(f"训练完成!")
    print(f"{'='*60}")
    print(f"总耗时: {total_time/3600:.2f} 小时")
    print(f"最佳准确率: {best_acc:.2f}%")
    print(f"最终稀疏度: {model.total_sparsity:.2%}")
    print(f"最终参数量: {sum(p.numel() for p in model.parameters()):,}")
    
    # 保存最终模型
    final_checkpoint = {
        'epoch': args.epochs,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'best_acc': best_acc,
        'final_acc': test_acc,
        'sparsity': model.total_sparsity,
        'history': history,
        'args': vars(args)
    }
    torch.save(final_checkpoint, os.path.join(args.save_dir, 'final_model.pth'))
    
    # 卸载钩子
    model.detach_importance_hooks()
    
    print(f"\n模型已保存到: {args.save_dir}")


if __name__ == '__main__':
    main()

