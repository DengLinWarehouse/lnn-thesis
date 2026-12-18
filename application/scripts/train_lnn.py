#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
LNN ResNet-50 训练脚本
=====================

支持三种进化策略的完整训练脚本。

使用方法：
    python scripts/train_lnn.py --model_type unified --epochs 100

创建日期: 2025-12-25
"""

import os
import sys
import argparse
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms, datasets
from PIL import Image

from src.models.lnn import (
    LifeResNet50,
    SparseLifeResNet50,
    UnifiedLifeResNet50,
    AdaptiveEvolutionScheduler,
    LNNTrainer,
    LNNVisualizer,
)


class TransformSubset(Dataset):
    """带transform的数据子集包装类（定义在模块级别以支持多进程pickle）"""
    def __init__(self, dataset, indices, transform=None):
        self.dataset = dataset
        self.indices = indices
        self.transform = transform
    
    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        # 获取原始图像路径和标签
        img_path, label = self.dataset.samples[self.indices[idx]]
        # 加载图像
        img = Image.open(img_path).convert('RGB')
        # 应用transform
        if self.transform:
            img = self.transform(img)
        return img, label


def parse_args():
    parser = argparse.ArgumentParser(description='LNN ResNet-50 Training')
    
    # 模型参数
    parser.add_argument('--model_type', type=str, default='unified',
                        choices=['life', 'sparse', 'unified'],
                        help='进化策略类型')
    parser.add_argument('--num_classes', type=int, default=2,
                        help='分类数量')
    parser.add_argument('--in_channels', type=int, default=3,
                        help='输入通道数')
    
    # 训练参数
    parser.add_argument('--epochs', type=int, default=100,
                        help='训练轮数')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='批大小')
    parser.add_argument('--lr', type=float, default=0.001,
                        help='学习率')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                        help='权重衰减')
    
    # 进化调度参数
    parser.add_argument('--warmup_epochs', type=int, default=5,
                        help='预热轮数')
    parser.add_argument('--exploration_ratio', type=float, default=0.3,
                        help='探索期占比')
    parser.add_argument('--convergence_ratio', type=float, default=0.5,
                        help='收敛期占比')
    parser.add_argument('--exploration_prune', type=float, default=0.15,
                        help='探索期剪枝率')
    parser.add_argument('--exploration_grow', type=float, default=0.08,
                        help='探索期生长率')
    parser.add_argument('--evolution_freq', type=int, default=1,
                        help='进化频率（每隔多少epoch）')
    
    # 数据参数
    parser.add_argument('--data_dir', type=str, default='./data',
                        help='数据目录')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='数据加载线程数')
    
    # 保存参数
    parser.add_argument('--save_dir', type=str, default='./experiments',
                        help='实验保存目录')
    parser.add_argument('--experiment_name', type=str, default=None,
                        help='实验名称')
    parser.add_argument('--save_every', type=int, default=10,
                        help='每隔多少epoch保存')
    
    # 早停
    parser.add_argument('--early_stopping', type=int, default=0,
                        help='早停耐心值（0表示禁用）')
    
    # 其他
    parser.add_argument('--device', type=str, default='cuda',
                        help='计算设备')
    parser.add_argument('--seed', type=int, default=42,
                        help='随机种子')
    parser.add_argument('--visualize', action='store_true',
                        help='训练后生成可视化')
    
    return parser.parse_args()


def create_data_loaders(args):
    """创建数据加载器"""
    
    # 数据增强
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
    
    # 尝试加载数据集
    data_dir = Path(args.data_dir)
    train_dataset = None
    val_dataset = None
    
    # 格式1: train/val 分开
    if (data_dir / 'train').exists() and (data_dir / 'val').exists():
        print(f"找到数据集格式1: {data_dir}/train, {data_dir}/val")
        train_dataset = datasets.ImageFolder(data_dir / 'train', transform=train_transform)
        val_dataset = datasets.ImageFolder(data_dir / 'val', transform=val_transform)
    
    # 格式2: input_data 目录（COVID-19肺炎数据集格式）
    elif (data_dir / 'input_data').exists():
        input_data_dir = data_dir / 'input_data'
        print(f"找到数据集格式2: {input_data_dir}")
        
        # 加载全部数据（不应用transform，后续在TransformSubset中应用）
        full_dataset = datasets.ImageFolder(input_data_dir)
        args.num_classes = len(full_dataset.classes)
        print(f"发现 {args.num_classes} 个类别: {full_dataset.classes}")
        
        # 按8:2划分训练集和验证集
        n_total = len(full_dataset)
        n_train = int(n_total * 0.8)
        n_val = n_total - n_train
        
        # 创建随机索引
        indices = torch.randperm(n_total, generator=torch.Generator().manual_seed(args.seed)).tolist()
        train_indices = indices[:n_train]
        val_indices = indices[n_train:]
        
        # 使用 TransformSubset 创建训练和验证数据集
        train_dataset = TransformSubset(full_dataset, train_indices, train_transform)
        val_dataset = TransformSubset(full_dataset, val_indices, val_transform)
    
    # 格式3: 直接是类别目录
    elif any((data_dir / d).is_dir() for d in ['COVID', 'NORMAL', 'Viral_Pneumonia', 'covid', 'normal']):
        print(f"找到数据集格式3: 类别目录在 {data_dir}")
        full_dataset = datasets.ImageFolder(data_dir)  # 不应用transform，后续在TransformSubset中应用
        args.num_classes = len(full_dataset.classes)
        print(f"发现 {args.num_classes} 个类别: {full_dataset.classes}")
        
        n_total = len(full_dataset)
        n_train = int(n_total * 0.8)
        n_val = n_total - n_train
        
        # 创建随机索引
        indices = torch.randperm(n_total, generator=torch.Generator().manual_seed(args.seed)).tolist()
        train_indices = indices[:n_train]
        val_indices = indices[n_train:]
        
        # 使用 TransformSubset 创建训练和验证数据集
        train_dataset = TransformSubset(full_dataset, train_indices, train_transform)
        val_dataset = TransformSubset(full_dataset, val_indices, val_transform)
    
    # 使用虚拟数据进行测试
    if train_dataset is None:
        print("警告：未找到数据集，使用随机数据进行测试")
        from torch.utils.data import TensorDataset
        
        n_train, n_val = 1000, 200
        train_data = torch.randn(n_train, args.in_channels, 224, 224)
        train_labels = torch.randint(0, args.num_classes, (n_train,))
        val_data = torch.randn(n_val, args.in_channels, 224, 224)
        val_labels = torch.randint(0, args.num_classes, (n_val,))
        
        train_dataset = TensorDataset(train_data, train_labels)
        val_dataset = TensorDataset(val_data, val_labels)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader


def create_model(args):
    """创建模型"""
    if args.model_type == 'life':
        model = LifeResNet50(
            num_classes=args.num_classes,
            in_channels=args.in_channels
        )
    elif args.model_type == 'sparse':
        model = SparseLifeResNet50(
            num_classes=args.num_classes,
            in_channels=args.in_channels
        )
    elif args.model_type == 'unified':
        model = UnifiedLifeResNet50(
            num_classes=args.num_classes,
            in_channels=args.in_channels
        )
    else:
        raise ValueError(f"Unknown model type: {args.model_type}")
    
    return model


def main():
    args = parse_args()
    
    # 设置随机种子
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
    
    # 设置设备
    if args.device == 'cuda' and not torch.cuda.is_available():
        print("CUDA不可用，切换到CPU")
        args.device = 'cpu'
    
    print(f"\n{'='*60}")
    print(f"LNN ResNet-50 训练")
    print(f"{'='*60}")
    print(f"模型类型: {args.model_type}")
    print(f"训练轮数: {args.epochs}")
    print(f"批大小: {args.batch_size}")
    print(f"学习率: {args.lr}")
    print(f"设备: {args.device}")
    print(f"{'='*60}\n")
    
    # 创建数据加载器
    train_loader, val_loader = create_data_loaders(args)
    print(f"训练集大小: {len(train_loader.dataset)}")
    print(f"验证集大小: {len(val_loader.dataset)}")
    
    # 创建模型
    model = create_model(args)
    print(f"\n模型创建成功: {type(model).__name__}")
    
    # 创建优化器
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )
    
    # 创建损失函数
    criterion = nn.CrossEntropyLoss()
    
    # 创建进化调度器
    evolution_scheduler = AdaptiveEvolutionScheduler(
        total_epochs=args.epochs,
        exploration_ratio=args.exploration_ratio,
        convergence_ratio=args.convergence_ratio,
        exploration_prune_ratio=args.exploration_prune,
        exploration_grow_ratio=args.exploration_grow,
        warmup_epochs=args.warmup_epochs,
        evolution_frequency=args.evolution_freq,
    )
    
    # 创建学习率调度器
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.01
    )
    
    # 创建训练器
    trainer = LNNTrainer(
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        train_loader=train_loader,
        val_loader=val_loader,
        evolution_scheduler=evolution_scheduler,
        lr_scheduler=lr_scheduler,
        model_type=args.model_type,
        device=args.device,
        save_dir=args.save_dir,
        experiment_name=args.experiment_name,
        early_stopping_patience=args.early_stopping,
    )
    
    # 训练
    summary = trainer.train(
        num_epochs=args.epochs,
        save_best=True,
        save_every=args.save_every
    )
    
    # 打印摘要
    print(f"\n{'='*60}")
    print("训练完成!")
    print(f"{'='*60}")
    print(f"最佳验证准确率: {summary['best_val_acc']:.4f}")
    print(f"最佳模型路径: {summary['best_model_path']}")
    print(f"实验目录: {summary['experiment_dir']}")
    
    if args.model_type in ['sparse', 'unified']:
        final_sp = summary.get('final_sparsity', {})
        print(f"最终连接稀疏度: {final_sp.get('connection_sparsity', final_sp.get('sparsity', 0)):.1%}")
    if args.model_type in ['life', 'unified']:
        final_sp = summary.get('final_sparsity', {})
        print(f"最终Filter稀疏度: {final_sp.get('filter_sparsity', 0):.1%}")
    
    # 可视化
    if args.visualize:
        print("\n生成可视化...")
        visualizer = LNNVisualizer(summary['experiment_dir'])
        visualizer.save_all_plots()
    
    return summary


if __name__ == '__main__':
    main()

