# -*- coding: utf-8 -*-
"""
MobileNetV3-Small 训练脚本
=========================

用于与物理剪枝ResNet进行对比实验的轻量化模型训练。

MobileNetV3-Small 特点：
- 参数量：约2.5M（原生轻量化设计）
- 使用倒残差结构 + Squeeze-and-Excitation
- 专为移动端设计的高效模型

用法:
    python train_mobilenet.py --epochs 50
    python train_mobilenet.py --epochs 50 --no-pretrained  # 不使用预训练

创建日期: 2026-01-15
"""

import os
import sys
import argparse
import time
import json
import random
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import Adam, SGD
from torch.optim.lr_scheduler import CosineAnnealingLR
from torchvision import models
from tqdm import tqdm
import numpy as np

# 添加路径
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from data import get_loaders


DEFAULT_CLASS_NAMES = ['COVID', 'Normal', 'Viral_Pneumonia']


def setup_seed(seed):
    """设置随机种子，保证多次重复实验可追踪。"""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    if hasattr(torch.backends, 'cudnn'):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def count_parameters(model):
    """统计模型参数量"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {'total': total, 'trainable': trainable}


def get_model_size_mb(model):
    """获取模型大小（MB）"""
    param_size = 0
    buffer_size = 0
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()
    size_mb = (param_size + buffer_size) / 1024 / 1024
    return size_mb


def create_mobilenet_v3_small(num_classes=3, pretrained=True):
    """
    创建 MobileNetV3-Small 模型
    
    Args:
        num_classes: 分类数
        pretrained: 是否使用预训练权重
    
    Returns:
        model: MobileNetV3-Small 模型
    """
    # 使用 torchvision 提供的预训练模型
    if pretrained:
        weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1
        model = models.mobilenet_v3_small(weights=weights)
    else:
        model = models.mobilenet_v3_small(weights=None)
    
    # 修改最后的分类层以适应目标类别数
    # MobileNetV3 的分类器结构: Linear -> Hardswish -> Dropout -> Linear
    in_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(in_features, num_classes)
    
    return model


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
def validate(model, loader, criterion, device, num_classes=3):
    """验证并返回逐类统计信息。"""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    confusion = [[0] * num_classes for _ in range(num_classes)]
    class_total = [0] * num_classes
    class_correct = [0] * num_classes
    
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        total_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

        preds = predicted.cpu().tolist()
        targets = labels.cpu().tolist()
        for target, pred in zip(targets, preds):
            if 0 <= target < num_classes and 0 <= pred < num_classes:
                confusion[target][pred] += 1
                class_total[target] += 1
                if target == pred:
                    class_correct[target] += 1

    per_class_acc = [
        (100.0 * class_correct[i] / class_total[i]) if class_total[i] > 0 else 0.0
        for i in range(num_classes)
    ]

    return total_loss / len(loader), correct / total, per_class_acc, confusion


def compute_class_metrics(confusion, class_names):
    """根据混淆矩阵计算逐类 precision/recall/F1。"""
    metrics = []
    for idx, row in enumerate(confusion):
        tp = row[idx]
        fp = sum(confusion[r][idx] for r in range(len(confusion))) - tp
        fn = sum(row) - tp
        support = sum(row)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        denom = precision + recall
        f1 = (2.0 * precision * recall / denom) if denom > 0 else 0.0
        metrics.append({
            'class': class_names[idx] if idx < len(class_names) else f'class_{idx}',
            'index': idx,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'support': support,
            'tp': tp,
            'fp': fp,
            'fn': fn,
        })
    return metrics


@torch.no_grad()
def measure_inference_time(model, device, input_size=(1, 3, 224, 224), num_runs=100):
    """
    测量模型推理时间
    
    Args:
        model: 模型
        device: 设备
        input_size: 输入大小
        num_runs: 运行次数
    
    Returns:
        dict: 包含平均推理时间、FPS等
    """
    model.eval()
    dummy_input = torch.randn(*input_size, device=device)

    inference_peak_memory_mb = None
    if device.type == 'cuda':
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    
    # 预热
    for _ in range(10):
        _ = model(dummy_input)
    
    # 同步（GPU）
    if device.type == 'cuda':
        torch.cuda.synchronize()
    
    # 计时
    start_time = time.time()
    for _ in range(num_runs):
        _ = model(dummy_input)
        if device.type == 'cuda':
            torch.cuda.synchronize()
    end_time = time.time()
    
    avg_time = (end_time - start_time) / num_runs * 1000  # ms
    fps = 1000 / avg_time
    
    if device.type == 'cuda':
        inference_peak_memory_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)

    return {
        'avg_inference_time_ms': avg_time,
        'fps': fps,
        'num_runs': num_runs,
        'inference_gpu_memory_mb': inference_peak_memory_mb,
    }


def main():
    parser = argparse.ArgumentParser(description='MobileNetV3-Small Training')
    parser.add_argument('--epochs', type=int, default=50, help='训练轮数')
    parser.add_argument('--batch-size', type=int, default=32, help='批大小')
    parser.add_argument('--lr', type=float, default=0.001, help='学习率')
    parser.add_argument('--num-classes', type=int, default=3, help='分类数')
    parser.add_argument('--no-pretrained', action='store_true', default=False, help='不使用预训练（默认使用预训练）')
    parser.add_argument('--optimizer', type=str, default='adam', choices=['adam', 'sgd'], help='优化器')
    parser.add_argument('--name', type=str, default=None, help='实验名称')
    parser.add_argument('--save-dir', type=str, default='experiments/mobilenet', help='保存目录')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    parser.add_argument('--gpu-id', type=int, default=0, help='GPU编号')
    parser.add_argument('--profile-runs', type=int, default=100, help='推理测速迭代次数')
    args = parser.parse_args()

    setup_seed(args.seed)

    # 设备
    if torch.cuda.is_available():
        device = torch.device(f'cuda:{args.gpu_id}')
    else:
        device = torch.device('cpu')
    print(f"使用设备: {device}")
    
    # 实验目录
    exp_name = args.name or f"MobileNetV3Small_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    project_root = Path(SRC_DIR).parent
    save_dir = project_root / args.save_dir / exp_name
    save_dir.mkdir(parents=True, exist_ok=True)
    print(f"实验目录: {save_dir}")
    start_time = time.time()
    if device.type == 'cuda':
        try:
            torch.cuda.reset_peak_memory_stats(device)
        except RuntimeError:
            pass
    
    # 数据加载
    print("\n加载数据...")
    train_loader, test_loader = get_loaders(
        mode='lnn',
        batch_size=args.batch_size,
    )
    if train_loader is None:
        print("数据加载失败！")
        return
    
    # 创建模型
    print("\n创建 MobileNetV3-Small 模型...")
    model = create_mobilenet_v3_small(
        num_classes=args.num_classes,
        pretrained=not args.no_pretrained
    )
    model = model.to(device)
    
    # 模型信息
    params = count_parameters(model)
    model_size = get_model_size_mb(model)
    print(f"参数量: {params['total']:,} ({params['total']/1e6:.2f}M)")
    print(f"模型大小: {model_size:.2f} MB")
    print(f"预训练: {'是' if not args.no_pretrained else '否'}")
    
    # 优化器
    if args.optimizer == 'adam':
        optimizer = Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    else:
        optimizer = SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=1e-4)
    
    # 学习率调度器
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    
    # 损失函数
    criterion = nn.CrossEntropyLoss()
    
    # 训练记录
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': [],
        'lr': []
    }
    
    best_acc = 0.0
    best_epoch = 0
    best_confusion = None
    best_per_class_acc = None
    best_class_metrics = None
    class_names = DEFAULT_CLASS_NAMES[:args.num_classes]
    
    # 保存配置
    config = {
        'model': 'MobileNetV3-Small',
        'num_classes': args.num_classes,
        'pretrained': not args.no_pretrained,
        'epochs': args.epochs,
        'batch_size': args.batch_size,
        'lr': args.lr,
        'optimizer': args.optimizer,
        'seed': args.seed,
        'gpu_id': args.gpu_id if device.type == 'cuda' else None,
        'initial_params': params['total'],
        'model_size_mb': model_size
    }
    with open(save_dir / 'config.json', 'w') as f:
        json.dump(config, f, indent=2)
    
    print(f"\n开始训练 ({args.epochs} epochs)...")
    print("=" * 70)
    
    for epoch in range(args.epochs):
        current_lr = optimizer.param_groups[0]['lr']
        
        # 训练
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        
        # 验证
        val_loss, val_acc, per_class_acc, confusion = validate(
            model, test_loader, criterion, device, num_classes=args.num_classes
        )
        class_metrics = compute_class_metrics(confusion, class_names)
        
        # 更新学习率
        scheduler.step()
        
        # 记录
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['lr'].append(current_lr)
        
        # 打印进度
        print(f"Epoch {epoch+1:3d}/{args.epochs} | "
              f"Train: {train_loss:.4f}/{train_acc:.4f} | "
              f"Val: {val_loss:.4f}/{val_acc:.4f} | "
              f"LR: {current_lr:.6f}")
        
        # 保存最佳模型
        if val_acc > best_acc:
            best_acc = val_acc
            best_epoch = epoch + 1
            best_confusion = [row[:] for row in confusion]
            best_per_class_acc = list(per_class_acc)
            best_class_metrics = [dict(item) for item in class_metrics]
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'val_loss': val_loss,
            }, save_dir / 'best_model.pth')
            print(f"  ★ 新最佳模型已保存 (Acc: {val_acc:.4f})")
    
    print("=" * 70)
    
    # 保存最终模型
    torch.save({
        'epoch': args.epochs,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'val_acc': val_acc,
        'val_loss': val_loss,
    }, save_dir / 'last_model.pth')
    
    # 测量推理时间
    print("\n测量推理性能...")
    inference_stats = measure_inference_time(
        model,
        device,
        input_size=(1, 3, 224, 224),
        num_runs=args.profile_runs,
    )
    print(f"  平均推理时间: {inference_stats['avg_inference_time_ms']:.2f} ms")
    print(f"  FPS: {inference_stats['fps']:.1f}")
    training_time_seconds = round(time.time() - start_time, 1)
    peak_gpu_memory_mb = None
    if device.type == 'cuda':
        try:
            peak_gpu_memory_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2)
        except RuntimeError:
            peak_gpu_memory_mb = None

    final_class_metrics = compute_class_metrics(confusion, class_names)
    if not best_class_metrics:
        best_confusion = [row[:] for row in confusion]
        best_per_class_acc = list(per_class_acc)
        best_class_metrics = [dict(item) for item in final_class_metrics]

    def _macro(metric_key):
        values = [float(item.get(metric_key, 0.0)) for item in best_class_metrics]
        return sum(values) / len(values) if values else 0.0

    best_macro_precision = _macro('precision')
    best_macro_recall = _macro('recall')
    best_macro_f1 = _macro('f1')
    
    # 保存训练历史和最终结果
    summary = {
        'experiment_name': exp_name,
        'best_val_acc': best_acc,
        'best_epoch': best_epoch,
        'final_val_acc': val_acc,
        'final_val_loss': val_loss,
        'total_params': params['total'],
        'model_size_mb': model_size,
        'training_time_seconds': training_time_seconds,
        'peak_gpu_memory_mb': peak_gpu_memory_mb,
        'inference_gpu_memory_mb': inference_stats['inference_gpu_memory_mb'],
        'best_macro_precision': best_macro_precision * 100.0,
        'best_macro_recall': best_macro_recall * 100.0,
        'best_macro_f1': best_macro_f1 * 100.0,
        'best_per_class_acc': {
            class_names[i] if i < len(class_names) else f'class_{i}': round(best_per_class_acc[i], 4)
            for i in range(args.num_classes)
        },
        'final_per_class_acc': {
            class_names[i] if i < len(class_names) else f'class_{i}': round(per_class_acc[i], 4)
            for i in range(args.num_classes)
        },
        'inference_time_ms': inference_stats['avg_inference_time_ms'],
        'fps': inference_stats['fps'],
        'profile_runs': args.profile_runs,
        'history': history
    }
    with open(save_dir / 'summary.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)

    with open(save_dir / 'training_history.json', 'w', encoding='utf-8') as f:
        json.dump({
            'experiment_name': exp_name,
            'total_epochs': args.epochs,
            'actual_epochs': args.epochs,
            'history': history,
        }, f, indent=2)

    final_detail = {
        'class_names': class_names,
        'best_confusion_matrix': best_confusion,
        'final_confusion_matrix': confusion,
        'best_class_metrics': best_class_metrics,
        'final_class_metrics': final_class_metrics,
    }
    with open(save_dir / 'final_detail.json', 'w', encoding='utf-8') as f:
        json.dump(final_detail, f, indent=2)
    
    print("\n" + "=" * 70)
    print("训练完成！")
    print(f"  最佳验证准确率: {best_acc:.4f} (Epoch {best_epoch})")
    print(f"  最终验证准确率: {val_acc:.4f}")
    print(f"  参数量: {params['total']:,} ({params['total']/1e6:.2f}M)")
    print(f"  推理时间: {inference_stats['avg_inference_time_ms']:.2f} ms")
    print(f"  结果保存到: {save_dir}")
    print("=" * 70)


if __name__ == '__main__':
    main()

