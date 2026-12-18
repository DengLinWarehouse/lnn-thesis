#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
LNN 进化策略对比脚本
====================

训练三种进化策略并生成对比分析。

使用方法：
    python scripts/compare_strategies.py --epochs 100

创建日期: 2025-12-25
"""

import os
import sys
import argparse
from pathlib import Path
from datetime import datetime

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import transforms, datasets

from src.models.lnn import (
    LifeResNet50,
    SparseLifeResNet50,
    UnifiedLifeResNet50,
    AdaptiveEvolutionScheduler,
    LNNTrainer,
    LNNVisualizer,
)


def parse_args():
    parser = argparse.ArgumentParser(description='LNN Strategy Comparison')
    
    parser.add_argument('--epochs', type=int, default=50,
                        help='每种策略的训练轮数')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='批大小')
    parser.add_argument('--lr', type=float, default=0.001,
                        help='学习率')
    parser.add_argument('--data_dir', type=str, default='./data',
                        help='数据目录')
    parser.add_argument('--save_dir', type=str, default='./experiments/comparison',
                        help='保存目录')
    parser.add_argument('--device', type=str, default='cuda',
                        help='计算设备')
    parser.add_argument('--strategies', type=str, nargs='+',
                        default=['life', 'sparse', 'unified'],
                        help='要对比的策略')
    
    return parser.parse_args()


class TransformSubset(torch.utils.data.Dataset):
    """带transform的数据子集包装类"""
    def __init__(self, dataset, indices, transform=None):
        self.dataset = dataset
        self.indices = indices
        self.transform = transform
    
    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        from PIL import Image
        img_path, label = self.dataset.samples[self.indices[idx]]
        img = Image.open(img_path).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, label


def create_data_loaders(args, num_classes=2, in_channels=3):
    """创建数据加载器"""
    data_dir = Path(args.data_dir)
    
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])
    
    train_dataset = None
    val_dataset = None
    actual_num_classes = num_classes
    
    # 格式1: train/val 分开
    if (data_dir / 'train').exists() and (data_dir / 'val').exists():
        print(f"找到数据集格式1: {data_dir}/train, {data_dir}/val")
        train_dataset = datasets.ImageFolder(data_dir / 'train', train_transform)
        val_dataset = datasets.ImageFolder(data_dir / 'val', val_transform)
        actual_num_classes = len(train_dataset.classes)
        print(f"发现 {actual_num_classes} 个类别: {train_dataset.classes}")
    
    # 格式2: input_data 目录（COVID-19肺炎数据集格式）
    elif (data_dir / 'input_data').exists():
        input_data_dir = data_dir / 'input_data'
        print(f"找到数据集格式2: {input_data_dir}")
        
        full_dataset = datasets.ImageFolder(input_data_dir)
        actual_num_classes = len(full_dataset.classes)
        print(f"发现 {actual_num_classes} 个类别: {full_dataset.classes}")
        print(f"总样本数: {len(full_dataset)}")
        
        # 按8:2划分
        n_total = len(full_dataset)
        n_train = int(n_total * 0.8)
        
        indices = torch.randperm(n_total, generator=torch.Generator().manual_seed(42)).tolist()
        train_indices = indices[:n_train]
        val_indices = indices[n_train:]
        
        train_dataset = TransformSubset(full_dataset, train_indices, train_transform)
        val_dataset = TransformSubset(full_dataset, val_indices, val_transform)
        
        print(f"训练集: {len(train_dataset)}, 验证集: {len(val_dataset)}")
    
    # 格式3: 直接是类别目录
    elif any((data_dir / d).is_dir() for d in ['COVID', 'NORMAL', 'Viral_Pneumonia']):
        print(f"找到数据集格式3: 类别目录在 {data_dir}")
        full_dataset = datasets.ImageFolder(data_dir)
        actual_num_classes = len(full_dataset.classes)
        print(f"发现 {actual_num_classes} 个类别: {full_dataset.classes}")
        
        n_total = len(full_dataset)
        n_train = int(n_total * 0.8)
        
        indices = torch.randperm(n_total, generator=torch.Generator().manual_seed(42)).tolist()
        train_indices = indices[:n_train]
        val_indices = indices[n_train:]
        
        train_dataset = TransformSubset(full_dataset, train_indices, train_transform)
        val_dataset = TransformSubset(full_dataset, val_indices, val_transform)
    
    # 未找到数据集，使用随机数据
    if train_dataset is None:
        print("警告：未找到数据集，使用随机数据进行测试")
        n_train, n_val = 500, 100
        train_data = torch.randn(n_train, in_channels, 224, 224)
        train_labels = torch.randint(0, num_classes, (n_train,))
        val_data = torch.randn(n_val, in_channels, 224, 224)
        val_labels = torch.randint(0, num_classes, (n_val,))
        
        train_dataset = TensorDataset(train_data, train_labels)
        val_dataset = TensorDataset(val_data, val_labels)
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=args.batch_size, 
        shuffle=True,
        num_workers=0,  # Windows/Linux兼容
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=args.batch_size, 
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )
    
    return train_loader, val_loader, actual_num_classes


def train_strategy(strategy, train_loader, val_loader, args, num_classes=3):
    """训练单个策略"""
    print(f"\n{'='*60}")
    print(f"训练策略: {strategy.upper()}")
    print(f"{'='*60}\n")
    
    # 创建模型
    if strategy == 'life':
        model = LifeResNet50(num_classes=num_classes, in_channels=3)
    elif strategy == 'sparse':
        model = SparseLifeResNet50(num_classes=num_classes, in_channels=3)
    elif strategy == 'unified':
        model = UnifiedLifeResNet50(num_classes=num_classes, in_channels=3)
    
    # 创建优化器
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()
    
    # 创建调度器
    evolution_scheduler = AdaptiveEvolutionScheduler(
        total_epochs=args.epochs,
        exploration_ratio=0.3,
        convergence_ratio=0.5,
        warmup_epochs=3,
    )
    
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs
    )
    
    # 创建训练器
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    experiment_name = f'{strategy}_{timestamp}'
    
    trainer = LNNTrainer(
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        train_loader=train_loader,
        val_loader=val_loader,
        evolution_scheduler=evolution_scheduler,
        lr_scheduler=lr_scheduler,
        model_type=strategy,
        device=args.device,
        save_dir=args.save_dir,
        experiment_name=experiment_name,
    )
    
    # 训练
    summary = trainer.train(num_epochs=args.epochs, save_every=args.epochs)
    
    return summary, trainer.data_collector.experiment_dir


def main():
    args = parse_args()
    
    if args.device == 'cuda' and not torch.cuda.is_available():
        args.device = 'cpu'
    
    # 创建保存目录
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # 创建数据加载器
    train_loader, val_loader, num_classes = create_data_loaders(args)
    
    print(f"\n{'='*60}")
    print(f"数据集加载完成")
    print(f"训练集大小: {len(train_loader.dataset)}")
    print(f"验证集大小: {len(val_loader.dataset)}")
    print(f"类别数: {num_classes}")
    print(f"设备: {args.device}")
    print(f"{'='*60}")
    
    # 训练各策略
    results = {}
    experiment_dirs = []
    
    for strategy in args.strategies:
        summary, exp_dir = train_strategy(strategy, train_loader, val_loader, args, num_classes)
        results[strategy] = summary
        experiment_dirs.append(str(exp_dir))
    
    # 打印对比结果
    print(f"\n{'='*60}")
    print("策略对比结果")
    print(f"{'='*60}")
    
    for strategy, summary in results.items():
        print(f"\n{strategy.upper()}:")
        print(f"  最佳验证准确率: {summary['best_val_acc']:.4f}")
        
        final_sp = summary.get('final_sparsity', {})
        if 'connection_sparsity' in final_sp or 'sparsity' in final_sp:
            sp = final_sp.get('connection_sparsity', final_sp.get('sparsity', 0))
            print(f"  最终连接稀疏度: {sp:.1%}")
        if 'filter_sparsity' in final_sp:
            print(f"  最终Filter稀疏度: {final_sp['filter_sparsity']:.1%}")
    
    # 生成对比可视化
    print("\n生成对比可视化...")
    visualizer = LNNVisualizer()
    visualizer.compare_experiments(
        experiment_dirs,
        labels=[s.upper() for s in args.strategies],
        save_path=save_dir / 'strategy_comparison.png'
    )
    
    print(f"\n对比图已保存至: {save_dir / 'strategy_comparison.png'}")


if __name__ == '__main__':
    main()

