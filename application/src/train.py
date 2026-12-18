# -*- coding: utf-8 -*-
"""
统一训练入口
============

基于YAML配置文件的统一训练脚本。

使用方式:
    # 使用配置文件
    python train.py --config configs/experiments/unified_budget_targeted.yaml
    
    # 配置文件 + 命令行覆盖
    python train.py --config configs/experiments/unified_budget_targeted.yaml \
        training.epochs=50 \
        evolution.budget_targeted.target_filter_ratio=0.05
    
    # 不使用配置文件，使用默认配置 + 命令行参数
    python train.py --epochs 50 --lr 0.001

创建日期: 2026-01-27
"""

import os
import sys
import json
import math
import time
import argparse
import csv
import inspect
from pathlib import Path
from datetime import datetime
from statistics import mean
from typing import List, Dict, Any

# Windows 控制台 GBK 编码兼容
if sys.platform == 'win32' and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

# 添加src到路径
sys.path.insert(0, str(Path(__file__).parent))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import transforms

import numpy as np

# 导入配置系统
from configs import (
    ConfigLoader,
    ConfigValidator,
    parse_overrides,
    get_default_config,
    print_config,
    get_experiment_name,
    save_config_snapshot,
)


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description='LNN 统一训练入口',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 使用配置文件
  python train.py --config configs/experiments/unified_budget_targeted.yaml
  
  # 配置文件 + 覆盖参数
  python train.py --config configs/experiments/unified_budget_targeted.yaml training.epochs=50
  
  # 仅使用默认配置 + 命令行参数
  python train.py --epochs 50 --lr 0.001 --target-filter-ratio 0.05
        """
    )
    
    # 配置文件
    parser.add_argument('--config', '-c', type=str, default=None,
                        help='YAML配置文件路径')
    
    # 常用参数（可覆盖配置文件）
    parser.add_argument('--name', type=str, default=None,
                        help='实验名称')
    parser.add_argument('--epochs', type=int, default=None,
                        help='训练轮数')
    parser.add_argument('--lr', type=float, default=None,
                        help='学习率')
    parser.add_argument('--batch-size', type=int, default=None,
                        help='批次大小')
    parser.add_argument('--seed', type=int, default=None,
                        help='随机种子')
    
    # 设备配置
    parser.add_argument('--device', type=str, default=None,
                        choices=['auto', 'cuda', 'cpu'],
                        help='设备类型')
    parser.add_argument('--gpu-id', type=int, default=None,
                        help='GPU编号')
    
    # 进化配置
    parser.add_argument('--no-evolution', action='store_true',
                        help='禁用进化')
    parser.add_argument('--target-filter-ratio', type=float, default=None,
                        help='定向灭活目标Filter比例（0=禁用，0.05=5%%）')
    parser.add_argument('--target-prune-intensity', type=float, default=None,
                        help='目标Filter连接剪枝强度（如0.9=90%%）')
    
    # 输出配置
    parser.add_argument('--output-dir', type=str, default=None,
                        help='输出目录')
    parser.add_argument('--no-record', action='store_true',
                        help='禁用实验记录')
    
    # 调试选项
    parser.add_argument('--dry-run', action='store_true',
                        help='仅打印配置，不实际训练')
    parser.add_argument('--validate-only', action='store_true',
                        help='仅验证配置')
    
    # 覆盖参数（位置参数）
    parser.add_argument('overrides', nargs='*',
                        help='覆盖参数，格式: key1=value1 key2=value2')
    
    return parser.parse_args()


def build_config(args) -> dict:
    """
    构建最终配置
    
    优先级: 命令行参数 > 覆盖参数 > 配置文件 > 默认配置
    """
    loader = ConfigLoader()
    
    # 1. 加载基础配置
    if args.config:
        config = loader.load(args.config)
        print(f"[OK] Loaded config: {args.config}")
    else:
        config = get_default_config()
        print("[INFO] Using default config")
    
    # 2. 应用覆盖参数
    if args.overrides:
        overrides = parse_overrides(args.overrides)
        config = loader._apply_overrides(config, overrides)
        print(f"[OK] Applied {len(overrides)} override params")
    
    # 3. 应用命令行参数
    cli_overrides = {}
    
    if args.name is not None:
        cli_overrides['experiment.name'] = args.name
    if args.epochs is not None:
        cli_overrides['training.epochs'] = args.epochs
    if args.lr is not None:
        cli_overrides['training.optimizer.lr'] = args.lr
    if args.batch_size is not None:
        cli_overrides['data.batch_size'] = args.batch_size
    if args.seed is not None:
        cli_overrides['experiment.seed'] = args.seed
    if args.device is not None:
        cli_overrides['device.type'] = args.device
    if args.gpu_id is not None:
        cli_overrides['device.gpu_id'] = args.gpu_id
    if args.no_evolution:
        cli_overrides['evolution.enabled'] = False
    if args.target_filter_ratio is not None:
        cli_overrides['evolution.budget_targeted.target_filter_ratio'] = args.target_filter_ratio
    if args.target_prune_intensity is not None:
        cli_overrides['evolution.budget_targeted.target_prune_intensity'] = args.target_prune_intensity
    if args.output_dir is not None:
        cli_overrides['output.save_dir'] = args.output_dir
    if args.no_record:
        cli_overrides['recording.enabled'] = False
    
    if cli_overrides:
        config = loader._apply_overrides(config, cli_overrides)
        print(f"[OK] Applied {len(cli_overrides)} CLI params")
    
    # 4. 生成实验名称（如果未指定）
    if not config.get('experiment', {}).get('name'):
        config['experiment']['name'] = get_experiment_name(config)
    
    return config


def validate_config(config: dict, strict: bool = False):
    """验证配置"""
    validator = ConfigValidator(strict=strict)
    results = validator.validate(config)
    validator.print_results(results)
    return len([r for r in results if r.level.value == 'error']) == 0


def setup_device(config: dict):
    """配置设备（自动降级：请求 cuda 但不可用时回退到 cpu）"""
    device_type = config.get('device', {}).get('type', 'auto')
    gpu_id = config.get('device', {}).get('gpu_id', 0)
    use_cuda = False

    if device_type in ('auto', 'cuda'):
        if torch.cuda.is_available():
            use_cuda = True
        elif device_type == 'cuda':
            print("[WARN] Config requests CUDA but it is NOT available (torch+cpu?). Falling back to CPU.")

    if use_cuda:
        device = torch.device(f'cuda:{gpu_id}')
        print(f"[OK] Using GPU: {torch.cuda.get_device_name(gpu_id)}")
    else:
        device = torch.device('cpu')
        print(f"[INFO] Using CPU")

    return device


def setup_seed(config: dict):
    """设置随机种子"""
    seed = config.get('experiment', {}).get('seed', 42)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    import numpy as np
    import random
    np.random.seed(seed)
    random.seed(seed)
    print(f"[OK] Random seed: {seed}")


@torch.no_grad()
def measure_inference_profile(model, device, input_size=(1, 3, 224, 224), num_runs=100):
    """测量推理延迟与推理峰值显存，供论文表格回填使用。"""
    model.eval()
    dummy_input = torch.randn(*input_size, device=device)

    inference_gpu_memory_mb = None
    if device.type == 'cuda':
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    for _ in range(10):
        _ = model(dummy_input)

    if device.type == 'cuda':
        torch.cuda.synchronize()

    start_time = time.time()
    for _ in range(num_runs):
        _ = model(dummy_input)
        if device.type == 'cuda':
            torch.cuda.synchronize()
    elapsed = time.time() - start_time

    if device.type == 'cuda':
        inference_gpu_memory_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2)

    avg_latency_ms = elapsed / num_runs * 1000.0
    return {
        'avg_inference_time_ms': avg_latency_ms,
        'fps': 1000.0 / avg_latency_ms if avg_latency_ms > 0 else None,
        'num_runs': num_runs,
        'inference_gpu_memory_mb': inference_gpu_memory_mb,
    }


def build_model(config: dict, device):
    """构建模型"""
    model_type = config.get('model', {}).get('type', 'UnifiedLifeResNet50')
    num_classes = config.get('data', {}).get('num_classes', 3)
    in_channels = config.get('model', {}).get('in_channels', 3)
    
    print(f"正在构建模型: {model_type}")
    
    def _parse_depth(type_name: str) -> int:
        if '101' in type_name:
            return 101
        if '50' in type_name:
            return 50
        # CT 项目当前默认对齐 ResNet-50/101
        return 50

    depth = _parse_depth(model_type)

    # 根据模型类型导入和构建
    if 'Unified' in model_type:
        from models.lnn.networks import UnifiedLifeResNet50, UnifiedLifeResNet101
        ModelClass = UnifiedLifeResNet101 if depth == 101 else UnifiedLifeResNet50
        model = ModelClass(num_classes=num_classes, in_channels=in_channels)
    elif 'Connection' in model_type:
        # 配置系统中的 “ConnectionLifeResNetXX” 对齐到 SparseLifeResNetXX（连接级进化）
        from models.lnn.networks import SparseLifeResNet50, SparseLifeResNet101
        ModelClass = SparseLifeResNet101 if depth == 101 else SparseLifeResNet50
        model = ModelClass(num_classes=num_classes, in_channels=in_channels)
    elif 'Filter' in model_type:
        # 配置系统中的 “FilterLifeResNetXX” 对齐到 LifeResNetXX（Filter/神经元级进化）
        from models.lnn.networks import LifeResNet50, LifeResNet101
        ModelClass = LifeResNet101 if depth == 101 else LifeResNet50
        model = ModelClass(num_classes=num_classes, in_channels=in_channels)
    elif 'BaseResNet' in model_type or model_type.startswith('ResNet'):
        from models.resnet import ResNet
        model = ResNet(in_channels=in_channels, n_classes=num_classes, depth=depth)
    else:
        raise ValueError(
            f"未知的模型类型: {model_type}. "
            f"请使用 BaseResNet50、UnifiedLifeResNet50/101、ConnectionLifeResNet50/101、FilterLifeResNet50/101 等配置名。"
        )
    
    model = model.to(device)
    print(f"[OK] Model loaded to {device}")
    
    return model


def build_optimizer(model, config: dict):
    """构建优化器"""
    opt_config = config.get('training', {}).get('optimizer', {})
    opt_type = opt_config.get('type', 'Adam')
    lr = opt_config.get('lr', 0.001)
    weight_decay = opt_config.get('weight_decay', 0.0001)
    
    if opt_type == 'Adam':
        betas = tuple(opt_config.get('betas', [0.9, 0.999]))
        optimizer = optim.Adam(model.parameters(), lr=lr, 
                              weight_decay=weight_decay, betas=betas)
    elif opt_type == 'AdamW':
        betas = tuple(opt_config.get('betas', [0.9, 0.999]))
        optimizer = optim.AdamW(model.parameters(), lr=lr,
                               weight_decay=weight_decay, betas=betas)
    elif opt_type == 'SGD':
        momentum = opt_config.get('momentum', 0.9)
        nesterov = opt_config.get('nesterov', True)
        optimizer = optim.SGD(model.parameters(), lr=lr,
                             weight_decay=weight_decay, momentum=momentum,
                             nesterov=nesterov)
    else:
        raise ValueError(f"未知的优化器类型: {opt_type}")
    
    print(f"[OK] Optimizer: {opt_type}, lr={lr}, weight_decay={weight_decay}")
    return optimizer


def build_scheduler(optimizer, config: dict):
    """构建学习率调度器"""
    sched_config = config.get('training', {}).get('scheduler', {})
    sched_type = sched_config.get('type', 'cosine')
    epochs = config.get('training', {}).get('epochs', 100)
    
    if sched_type == 'cosine':
        T_max = sched_config.get('T_max') or epochs
        eta_min = sched_config.get('eta_min', 1e-5)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=T_max, eta_min=eta_min
        )
    elif sched_type == 'step':
        step_size = sched_config.get('step_size', 30)
        gamma = sched_config.get('gamma', 0.1)
        scheduler = optim.lr_scheduler.StepLR(
            optimizer, step_size=step_size, gamma=gamma
        )
    elif sched_type == 'plateau':
        patience = sched_config.get('patience', 5)
        factor = sched_config.get('factor', 0.5)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='max', patience=patience, factor=factor
        )
    elif sched_type == 'none':
        scheduler = None
    else:
        raise ValueError(f"未知的调度器类型: {sched_type}")
    
    print(f"[OK] LR Scheduler: {sched_type}")
    return scheduler


def _download_file(url: str, dest: Path):
    """下载文件（带进度条）"""
    import urllib.request
    import shutil

    print(f"[DOWNLOAD] {url}")
    print(f"       ->  {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)

    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=30) as resp:
            total = int(resp.headers.get('Content-Length', 0))
            downloaded = 0
            chunk_size = 1024 * 1024
            with open(dest, 'wb') as f:
                while True:
                    chunk = resp.read(chunk_size)
                    if not chunk:
                        break
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total > 0:
                        pct = downloaded * 100 / total
                        mb = downloaded / 1024 / 1024
                        total_mb = total / 1024 / 1024
                        print(f"\r  [{pct:5.1f}%] {mb:.1f}/{total_mb:.1f} MB", end='', flush=True)
                    else:
                        mb = downloaded / 1024 / 1024
                        print(f"\r  {mb:.1f} MB downloaded", end='', flush=True)
            print()
        print(f"[OK] Download complete: {dest}")
        return True
    except Exception as e:
        print(f"[ERROR] Download failed: {e}")
        if dest.exists():
            dest.unlink()
        return False


def _extract_zip(zip_path: Path, extract_to: Path) -> bool:
    """解压 zip 文件"""
    import zipfile
    print(f"[EXTRACT] {zip_path} -> {extract_to}")
    try:
        with zipfile.ZipFile(str(zip_path), 'r') as zf:
            zf.extractall(str(extract_to))
        print(f"[OK] Extraction complete")
        return True
    except Exception as e:
        print(f"[ERROR] Extraction failed: {e}")
        return False


def prepare_data(data_config: dict) -> str:
    """
    数据准备：按优先级查找 → 解压 → 下载。
    
    查找顺序:
      1. data_root 目录已存在（cwd 相对 或 绝对路径）
      2. 项目根目录下的 data_root（如 project_root/data/input_data）
      3. 本地 zip 文件（data_root.zip 或 data/data84451/input_data.zip）→ 自动解压
      4. 从 download_url 下载 zip → 解压
    
    Returns:
        解析后的 data_root 绝对路径
    """
    data_root_raw = data_config.get('data_root', './data/input_data')
    auto_download = data_config.get('auto_download', True)
    download_url = data_config.get('download_url', '')
    project_root = Path(__file__).resolve().parent.parent

    # --- 1. 直接存在 ---
    for candidate in [Path(data_root_raw), project_root / data_root_raw]:
        resolved = candidate.resolve()
        if resolved.is_dir() and any(resolved.iterdir()):
            print(f"[OK] Data found: {resolved}")
            return str(resolved)

    # --- 2. 本地 zip 解压 ---
    target_dir = (project_root / data_root_raw).resolve()
    zip_candidates = [
        target_dir.with_suffix('.zip'),
        project_root / 'data' / 'data84451' / 'input_data.zip',  # 原始 AI Studio 路径
        Path(data_root_raw).resolve().with_suffix('.zip'),
    ]
    for zp in zip_candidates:
        if zp.is_file():
            if _extract_zip(zp, target_dir.parent):
                if target_dir.is_dir():
                    return str(target_dir)

    # --- 3. 自动下载 ---
    if auto_download and download_url:
        zip_dest = target_dir.with_suffix('.zip')
        print(f"\n{'='*50}")
        print(f"  数据集不存在，开始自动下载...")
        print(f"{'='*50}")
        if _download_file(download_url, zip_dest):
            if _extract_zip(zip_dest, target_dir.parent):
                if target_dir.is_dir():
                    return str(target_dir)

    # --- 4. 全部失败 ---
    print(f"\n{'='*50}")
    print(f"  [ERROR] 数据集未找到")
    print(f"{'='*50}")
    print(f"  期望路径: {target_dir}")
    print(f"  需要包含子目录: COVID/ NORMAL/ Viral_Pneumonia/")
    print(f"")
    print(f"  解决方法（任选一）:")
    print(f"    1. 手动放置: 将数据解压到 {target_dir}")
    print(f"    2. 放置 zip: 将 input_data.zip 放到 {target_dir.parent}")
    print(f"    3. 运行脚本: python scripts/download_data.py")
    if download_url:
        print(f"    4. 手动下载: {download_url}")
    print(f"{'='*50}\n")
    return str(target_dir)


def build_dataloader(config: dict):
    """构建数据加载器"""
    import platform
    
    data_config = config.get('data', {})
    batch_size = data_config.get('batch_size', 32)
    data_root = prepare_data(data_config)
    train_ratio = data_config.get('train_ratio', 0.9)
    input_size = data_config.get('input_size', 224)
    num_workers = config.get('device', {}).get('num_workers', -1)
    
    # num_workers 自动推断：-1 表示自动
    if num_workers < 0:
        if platform.system() == 'Windows':
            num_workers = 0   # Windows 多进程数据加载兼容性差
        else:
            # Linux/Mac：使用 CPU 核心数的一半（至少 2，最多 8）
            cpu_count = os.cpu_count() or 4
            num_workers = min(max(cpu_count // 2, 2), 8)
    
    # 数据增强
    train_transform = transforms.Compose([
        transforms.Resize((input_size, input_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((input_size, input_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])
    
    # 加载数据集
    from torchvision.datasets import ImageFolder
    
    # 检查数据目录
    if not os.path.exists(data_root):
        print(f"[WARN] Data directory not found: {data_root}")
        return None, None
    
    dataset = ImageFolder(data_root, transform=train_transform)
    
    # 划分训练集和验证集
    train_size = int(len(dataset) * train_ratio)
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    
    # 验证集使用不同的transform
    val_dataset.dataset = ImageFolder(data_root, transform=val_transform)
    
    # DataLoader 参数：num_workers > 0 时启用 persistent_workers 和 prefetch
    loader_kwargs = {
        'pin_memory': True,
        'num_workers': num_workers,
    }
    if num_workers > 0:
        loader_kwargs['persistent_workers'] = True   # 避免每个 epoch 重建 worker
        loader_kwargs['prefetch_factor'] = 2          # 每个 worker 预取 2 个批次
    
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        **loader_kwargs
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        **loader_kwargs
    )
    
    print(f"[OK] Dataset: {len(train_dataset)} train / {len(val_dataset)} val")
    print(f"   批次大小: {batch_size}, 数据加载线程: {num_workers}")
    
    return train_loader, val_loader


def train_epoch(model, train_loader, criterion, optimizer, device, config):
    """训练一个epoch"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    log_interval = config.get('output', {}).get('logging', {}).get('log_interval', 20)
    grad_accum_steps = max(1, config.get('training', {}).get('grad_accum_steps', 1))
    optimizer.zero_grad()
    
    for batch_idx, (inputs, targets) in enumerate(train_loader):
        inputs, targets = inputs.to(device), targets.to(device)
        
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        scaled_loss = loss / grad_accum_steps
        scaled_loss.backward()
        if ((batch_idx + 1) % grad_accum_steps == 0) or (batch_idx + 1 == len(train_loader)):
            optimizer.step()
            optimizer.zero_grad()
        
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()
        
        if (batch_idx + 1) % log_interval == 0:
            print(f'  Batch [{batch_idx + 1}/{len(train_loader)}] '
                  f'Loss: {running_loss / (batch_idx + 1):.4f} '
                  f'Acc: {100. * correct / total:.2f}%')
    
    return running_loss / len(train_loader), 100. * correct / total


def validate(model, val_loader, criterion, device, num_classes=3):
    """验证，返回 (loss, acc, per_class_acc, confusion_matrix)"""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    class_correct = [0] * num_classes
    class_total = [0] * num_classes
    confusion = [[0] * num_classes for _ in range(num_classes)]
    
    with torch.no_grad():
        for inputs, targets in val_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
            
            for t, p in zip(targets, predicted):
                t_idx, p_idx = t.item(), p.item()
                if t_idx < num_classes and p_idx < num_classes:
                    confusion[t_idx][p_idx] += 1
                    class_total[t_idx] += 1
                    if t_idx == p_idx:
                        class_correct[t_idx] += 1
    
    per_class_acc = [
        100.0 * class_correct[i] / class_total[i] if class_total[i] > 0 else 0.0
        for i in range(num_classes)
    ]
    
    return running_loss / len(val_loader), 100. * correct / total, per_class_acc, confusion


def _compute_class_metrics(confusion: list, class_names: list) -> list:
    """根据混淆矩阵计算 precision/recall/support 等指标"""
    num_classes = len(confusion)
    metrics = []
    for idx in range(num_classes):
        tp = confusion[idx][idx]
        fp = sum(confusion[row][idx] for row in range(num_classes)) - tp
        fn = sum(confusion[idx][col] for col in range(num_classes)) - tp
        support = sum(confusion[idx])
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        metrics.append({
            'class': class_names[idx] if idx < len(class_names) else f'class_{idx}',
            'index': idx,
            'precision': precision,
            'recall': recall,
            'support': support,
            'tp': tp,
            'fp': fp,
            'fn': fn,
        })
    return metrics


def _compute_macro_metrics(class_metrics: list) -> Dict[str, float]:
    """由逐类 precision/recall 计算宏平均指标。"""
    if not class_metrics:
        return {
            'macro_precision': 0.0,
            'macro_recall': 0.0,
            'macro_f1': 0.0,
        }

    precisions = [float(item.get('precision', 0.0)) for item in class_metrics]
    recalls = [float(item.get('recall', 0.0)) for item in class_metrics]
    f1_scores = []
    for precision, recall in zip(precisions, recalls):
        denom = precision + recall
        f1_scores.append((2.0 * precision * recall / denom) if denom > 0 else 0.0)

    return {
        'macro_precision': sum(precisions) / len(precisions),
        'macro_recall': sum(recalls) / len(recalls),
        'macro_f1': sum(f1_scores) / len(f1_scores),
    }


def _count_trainable_params(model) -> int:
    """统计当前模型可训练参数量。"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _append_class_metrics(csv_path: Path, epoch: int, stage: str, metrics: list):
    if not metrics:
        return
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists()
    with open(csv_path, 'a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(['epoch', 'stage', 'class', 'index', 'precision', 'recall', 'support', 'tp', 'fp', 'fn'])
        for item in metrics:
            writer.writerow([
                epoch, stage, item['class'], item['index'],
                f"{item['precision']:.6f}", f"{item['recall']:.6f}",
                item['support'], item['tp'], item['fp'], item['fn']
            ])


def _collect_importance_snapshot(model) -> list:
    """收集每层的过滤器/连接重要性用于热力图"""
    snapshot = []
    for name, module in model.named_modules():
        entry = {'layer': name, 'type': module.__class__.__name__}
        has_data = False
        if hasattr(module, 'get_filter_importance'):
            try:
                filt_imp = module.get_filter_importance().detach().cpu().tolist()
                entry['filter_importance'] = filt_imp
                has_data = True
            except Exception:
                pass
        if hasattr(module, 'get_connection_importance'):
            try:
                conn_imp = module.get_connection_importance().detach().cpu()
                # 为避免过大，只记录每个输出通道的均值
                if (
                    conn_imp.numel() > 0
                    and hasattr(module, 'connection_indices')
                    and hasattr(module, 'out_channels')
                ):
                    out_idx = module.connection_indices[0]
                    device = conn_imp.device
                    counts = torch.zeros(int(module.out_channels), device=device)
                    counts.scatter_add_(0, out_idx, torch.ones_like(out_idx, dtype=conn_imp.dtype))
                    sums = torch.zeros(int(module.out_channels), device=device)
                    sums.scatter_add_(0, out_idx, conn_imp.to(device))
                    channel_mean = torch.where(
                        counts > 0,
                        sums / counts.clamp(min=1),
                        torch.zeros_like(sums),
                    )
                    entry['connection_importance_mean'] = channel_mean.detach().cpu().tolist()
                else:
                    entry['connection_importance'] = conn_imp.cpu().tolist()
                has_data = True
            except Exception:
                pass
        if has_data:
            snapshot.append(entry)
    return snapshot


def _save_importance_snapshot(directory: Path, epoch: int, snapshot: list):
    if not snapshot:
        return
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f'epoch_{epoch:03d}.json'
    with open(path, 'w', encoding='utf-8') as f:
        json.dump({'epoch': epoch, 'layers': snapshot}, f, ensure_ascii=False, indent=2)


def _log_prune_event(path: Path, record: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'a', encoding='utf-8') as f:
        f.write(json.dumps(record, ensure_ascii=False) + '\n')


def _evaluate_preview_batch(model, criterion, batch, device, num_classes):
    inputs, targets = batch
    inputs = inputs.to(device)
    targets = targets.to(device)
    model.eval()
    with torch.no_grad():
        outputs = model(inputs)
        loss = criterion(outputs, targets).item()
        _, preds = outputs.max(1)
        confusion = [[0] * num_classes for _ in range(num_classes)]
        for t, p in zip(targets, preds):
            ti, pi = int(t.item()), int(p.item())
            if ti < num_classes and pi < num_classes:
                confusion[ti][pi] += 1
    model.train()
    return loss, confusion


def _summarize_evolution_stats(evo_stats: dict) -> dict:
    if not evo_stats:
        return {}
    summary = {
        'before_connection_sparsity': evo_stats.get('before_connection_sparsity'),
        'after_connection_sparsity': evo_stats.get('after_connection_sparsity'),
        'before_filter_sparsity': evo_stats.get('before_filter_sparsity'),
        'after_filter_sparsity': evo_stats.get('after_filter_sparsity'),
        'total_passive_deaths': evo_stats.get('total_passive_deaths'),
        'blocks': [],
    }
    for layer_name in ['layer1', 'layer2', 'layer3', 'layer4']:
        layer_stats = evo_stats.get(layer_name, [])
        for idx, block_stats in enumerate(layer_stats):
            entry = {
                'layer': layer_name,
                'block': idx,
                'passive_deaths': block_stats.get('passive_deaths', 0),
                'death_indices': block_stats.get('death_stats', {}).get('dead_filter_indices') if block_stats.get('death_stats') else [],
            }
            for conv_key in ['conv1_stats', 'conv2_stats', 'conv3_stats']:
                conv_stats = block_stats.get(conv_key, {}) or {}
                prune_summary = conv_stats.get('prune_summary') or {}
                entry[conv_key] = {
                    'total_pruned': conv_stats.get('total_pruned'),
                    'target_filters': conv_stats.get('target_filters'),
                    'target_indices': conv_stats.get('target_indices'),
                    'filter_pruned_counts': prune_summary.get('pruned_filter_counts'),
                }
            summary['blocks'].append(entry)
    return summary


def get_architecture_snapshot(model):
    """获取模型架构快照：每层的 filter 数、连接数、稀疏度"""
    snapshot = []
    for name, module in model.named_modules():
        if hasattr(module, 'out_channels') and hasattr(module, 'weight'):
            info = {
                'name': name,
                'type': module.__class__.__name__,
                'in_channels': getattr(module, 'in_channels', 0),
                'out_channels': getattr(module, 'out_channels', 0),
            }
            if hasattr(module, 'get_mask'):
                try:
                    mask = module.get_mask()
                    total = mask.numel()
                    active = mask.sum().item()
                    info['total_connections'] = total
                    info['active_connections'] = int(active)
                    info['sparsity'] = round(1.0 - active / total, 4) if total > 0 else 0.0
                except Exception:
                    pass
            snapshot.append(info)
    return snapshot


def evolve_model(model, optimizer, config, epoch, val_acc=None, best_acc=None,
                 evolution_paused_until=-1, evolution_stopped=False,
                 epochs_since_best=0):
    """执行模型进化（含安全保护机制）
    
    安全保护：
    1. 稀疏度上限：connection_sparsity > max 时自动停止剪枝
    2. 准确率骤降保护：val_acc 相比 best_acc 下降超阈值时暂停进化
    3. 稀疏度感知力度衰减：接近上限时自动降低进化力度
    4. 进化停滞检测：val_acc 长期不提升时永久停止进化，防止后期退化
    
    Returns:
        (stats, new_evolution_paused_until, new_evolution_stopped)
    """
    evo_config = config.get('evolution', {})
    data_cfg = config.get('data', {})
    steps_per_epoch = max(1, data_cfg.get('steps_per_epoch', 1))
    reference_steps = max(1, data_cfg.get('reference_steps', steps_per_epoch))
    step_scale = reference_steps / steps_per_epoch
    # 避免极端数据导致倍率爆炸
    step_scale = max(0.25, min(step_scale, 4.0))
    batch_scale = data_cfg.get('batch_scale', 1.0)
    
    if not evo_config.get('enabled', True):
        return {}, evolution_paused_until, evolution_stopped
    
    # 保护4: 进化停滞检测——永久停止
    if evolution_stopped:
        print(f"  [进化] 进化已永久停止（停滞检测触发）")
        return {}, evolution_paused_until, True
    
    # 检查warmup/cooldown期
    epochs = config.get('training', {}).get('epochs', 100)
    warmup_epochs = config.get('training', {}).get('warmup', {}).get('epochs', 5)
    cooldown_epochs = config.get('training', {}).get('cooldown', {}).get('epochs', 5)
    
    if epoch < warmup_epochs:
        print(f"  [进化] Warmup期 ({epoch + 1}/{warmup_epochs})，跳过进化")
        return {}, evolution_paused_until, evolution_stopped
    if epoch >= epochs - cooldown_epochs:
        print(f"  [进化] Cooldown期，跳过进化")
        return {}, evolution_paused_until, evolution_stopped
    
    # === 保护机制 ===
    protection = evo_config.get('protection', {})
    max_conn_sparsity = protection.get('max_connection_sparsity', 0.80)
    max_filter_sparsity = protection.get('max_filter_sparsity', 0.50)
    acc_drop_threshold = protection.get('acc_drop_threshold', 0.10)
    acc_drop_pause_epochs = protection.get('acc_drop_pause_epochs', 5)
    use_sparsity_cooldown = protection.get('sparsity_cooldown_factor', True)
    scheduler_config = evo_config.get('scheduler', {})
    scheduler_type = str(scheduler_config.get('type', 'adaptive')).lower()
    if scheduler_type == 'none':
        print(f"  [进化] 调度器类型为 none，跳过进化")
        return {}, evolution_paused_until, evolution_stopped
    if scheduler_type == 'fixed':
        use_sparsity_cooldown = False
    evolution_patience = protection.get('evolution_patience', 0)
    
    # 保护4: 进化停滞检测
    scaled_patience = evolution_patience
    if evolution_patience > 0:
        scaled_patience = max(1, math.ceil(evolution_patience * step_scale))
    if evolution_patience > 0 and epochs_since_best >= scaled_patience:
        print(f"  [进化] ⛔ 最佳 val_acc 已 {epochs_since_best} 轮未提升 "
              f"(scaled patience={scaled_patience})，永久停止进化")
        return {}, evolution_paused_until, True
    
    # 获取当前稀疏度
    current_conn_sparsity = getattr(model, 'connection_sparsity', 0.0)
    current_filter_sparsity = getattr(model, 'filter_sparsity', 0.0)
    
    # 保护1: 稀疏度上限硬停
    if current_conn_sparsity >= max_conn_sparsity:
        print(f"  [进化] ⛔ 连接稀疏度已达上限 ({current_conn_sparsity:.1%} >= {max_conn_sparsity:.0%})，停止进化")
        return {}, evolution_paused_until, evolution_stopped
    
    if current_filter_sparsity >= max_filter_sparsity:
        print(f"  [进化] ⛔ Filter稀疏度已达上限 ({current_filter_sparsity:.1%} >= {max_filter_sparsity:.0%})，停止进化")
        return {}, evolution_paused_until, evolution_stopped
    
    # 保护2: 准确率骤降暂停
    if val_acc is not None and best_acc is not None and best_acc > 0:
        acc_drop = (best_acc - val_acc) / best_acc
        if acc_drop > acc_drop_threshold:
            new_pause_until = epoch + acc_drop_pause_epochs
            print(f"  [进化] ⚠️ 准确率骤降 ({val_acc:.2f}% vs best {best_acc:.2f}%, "
                  f"降幅{acc_drop:.1%})，暂停进化至 epoch {new_pause_until}")
            return {}, new_pause_until, evolution_stopped
    
    if epoch < evolution_paused_until:
        print(f"  [进化] ⏸️ 进化暂停中 (恢复于 epoch {evolution_paused_until})")
        return {}, evolution_paused_until, evolution_stopped
    
    # 获取进化参数
    prune_config = evo_config.get('pruning', {})
    grow_config = evo_config.get('growth', {})
    budget_targeted_config = evo_config.get('budget_targeted', {})
    
    conn_prune = prune_config.get('connection_ratio', 0.1)
    conn_grow = grow_config.get('connection_ratio', 0.05)
    filter_prune = prune_config.get('filter_ratio', 0.0)
    filter_grow = grow_config.get('filter_ratio', 0.05)
    
    target_filter_ratio = budget_targeted_config.get('target_filter_ratio', 0.05)
    target_prune_intensity = budget_targeted_config.get('target_prune_intensity', 0.9)
    max_deaths = budget_targeted_config.get('max_deaths', -1)

    def _scale_ratio(value, cap=0.95):
        return max(0.0, min(value * step_scale, cap))

    conn_prune = _scale_ratio(conn_prune, cap=0.95)
    conn_grow = _scale_ratio(conn_grow, cap=0.95)
    filter_prune = _scale_ratio(filter_prune, cap=0.5)
    filter_grow = _scale_ratio(filter_grow, cap=0.5)
    target_filter_ratio = _scale_ratio(target_filter_ratio, cap=0.5)
    complement = max(1e-4, 1.0 - target_prune_intensity)
    target_prune_intensity = 1.0 - min(0.999, complement ** step_scale)
    
    # 保护3: 稀疏度感知力度衰减
    sparsity_scale = 1.0
    if use_sparsity_cooldown and max_conn_sparsity > 0:
        remaining_budget = max(0.0, 1.0 - current_conn_sparsity / max_conn_sparsity)
        sparsity_scale = max(0.1, remaining_budget)
        if sparsity_scale < 1.0:
            conn_prune *= sparsity_scale
            target_filter_ratio *= sparsity_scale
            filter_prune *= sparsity_scale
            filter_grow *= sparsity_scale
            target_prune_intensity = 1.0 - (1.0 - target_prune_intensity) / sparsity_scale
            target_prune_intensity = min(target_prune_intensity, 0.95)
    
    # 日志打印
    print(f"  [进化] 连接稀疏度={current_conn_sparsity:.1%}, Filter稀疏度={current_filter_sparsity:.1%}")
    if abs(step_scale - 1.0) > 1e-3 or abs(batch_scale - 1.0) > 1e-3:
        print(f"         步长归一化: step_scale={step_scale:.2f}, batch_scale={batch_scale:.2f}")
    if sparsity_scale < 1.0:
        print(f"         力度衰减系数={sparsity_scale:.2f}")
    print(f"         连接剪枝率={conn_prune:.4f}, 连接生长率={conn_grow:.4f}")
    if filter_prune > 0:
        print(f"         Filter剪枝率={filter_prune:.4f}")
    print(f"         Filter生长率={filter_grow:.4f}")
    if target_filter_ratio > 0:
        print(f"         定向灭活: target_ratio={target_filter_ratio:.4f}, "
              f"intensity={target_prune_intensity:.4f}")
    else:
        print(f"         纯连接重要性剪枝（定向灭活已禁用）")
    
    # 调用模型的进化方法
    if hasattr(model, 'evolve'):
        structured_prune = filter_prune if filter_prune > 0 else conn_prune
        structured_grow = filter_grow if filter_grow > 0 else conn_grow

        evolve_kwargs = {
            'optimizer': optimizer,
        }
        candidate_kwargs = {
            'connection_prune_ratio': conn_prune,
            'connection_grow_ratio': conn_grow,
            'filter_grow_ratio': filter_grow,
            'target_filter_ratio': target_filter_ratio,
            'target_prune_intensity': target_prune_intensity,
            'max_deaths': max_deaths,
            'prune_ratio': structured_prune,
            'grow_ratio': structured_grow,
        }
        evolve_sig = inspect.signature(model.evolve)
        for key, value in candidate_kwargs.items():
            if key in evolve_sig.parameters:
                evolve_kwargs[key] = value

        stats = model.evolve(**evolve_kwargs)

        optimizer_reset_cfg = evo_config.get('optimizer', {})
        if stats and optimizer_reset_cfg.get('reset_on_evolve', False):
            optimizer.state.clear()
            stats['optimizer_state_reset'] = True
        else:
            stats['optimizer_state_reset'] = False
        
        passive_deaths = stats.get('total_passive_deaths', 0)
        if passive_deaths > 0:
            print(f"         被动死亡 Filter 数: {passive_deaths}")
        
        return stats, evolution_paused_until, evolution_stopped
    
    return {}, evolution_paused_until, evolution_stopped


def run_training(config: dict) -> dict:
    """
    执行一次完整训练，返回结果摘要。
    
    可被 main() 调用，也可被 auto_hpo.py 等外部工具调用。
    
    Args:
        config: 完整的实验配置字典
    
    Returns:
        结果摘要字典，包含：
        - best_val_acc: 最佳验证准确率
        - final_val_acc: 最终验证准确率
        - best_val_loss: 最佳验证损失
        - best_epoch: 最佳 epoch 编号
        - final_connection_sparsity: 最终连接稀疏度
        - final_filter_sparsity: 最终 Filter 稀疏度
        - total_passive_deaths: 总被动死亡 Filter 数
        - total_epochs: 实际训练轮数
        - training_time_seconds: 训练耗时（秒）
        - save_dir: 实验保存目录
    """
    start_time = time.time()
    
    # 1. 设置
    setup_seed(config)
    device = setup_device(config)
    
    # 2. 构建组件
    print("\n构建组件:")
    model = build_model(config, device)
    initial_params = _count_trainable_params(model)
    if device.type == 'cuda':
        try:
            torch.cuda.reset_peak_memory_stats(device)
        except RuntimeError:
            pass
    
    # 挂载重要性评估梯度钩子（必须在训练开始前调用）
    # 钩子在反向传播时更新 connection_importance（Taylor一阶）和 fisher_accumulator（Filter级Fisher信息）
    # 不挂载则所有重要性评估失效，剪枝决策退化为基于初始|w|的静态排序
    if hasattr(model, 'attach_importance_hooks'):
        model.attach_importance_hooks()
        print("[OK] Importance hooks attached")
    
    optimizer = build_optimizer(model, config)
    train_loader, val_loader = build_dataloader(config)
    
    if train_loader is None:
        raise RuntimeError("Data loading failed, check data path")

    # 记录批次与数据统计，供进化/AutoHPO自适应使用
    data_cfg = config.setdefault('data', {})
    batch_size = data_cfg.get('batch_size', 32)
    grad_accum = max(1, config.get('training', {}).get('grad_accum_steps', 1))
    effective_batch = batch_size * grad_accum
    reference_batch = data_cfg.get('reference_batch', 32) or 32
    train_size = len(train_loader.dataset)
    val_size = len(val_loader.dataset)
    batches_per_epoch = len(train_loader)
    steps_per_epoch = math.ceil(batches_per_epoch / grad_accum) if grad_accum > 0 else batches_per_epoch
    reference_steps = math.ceil(train_size / reference_batch) if reference_batch > 0 else steps_per_epoch
    batch_scale = effective_batch / reference_batch if reference_batch > 0 else 1.0
    data_cfg.update({
        'train_size': train_size,
        'val_size': val_size,
        'batches_per_epoch': batches_per_epoch,
        'steps_per_epoch': steps_per_epoch,
        'reference_steps': reference_steps,
        'effective_batch': effective_batch,
        'batch_scale': batch_scale,
    })
    # 按批次缩放学习率（线性/平方根等）保持梯度噪声一致
    batch_scaling_cfg = config.get('training', {}).get('batch_scaling', {})
    if batch_scaling_cfg.get('enabled', True):
        lr_power = batch_scaling_cfg.get('lr_power', 0.5)
        base_lr = config.get('training', {}).get('optimizer', {}).get('lr', optimizer.param_groups[0]['lr'])
        scaled_lr = base_lr * (batch_scale ** lr_power)
        for group in optimizer.param_groups:
            group['lr'] = scaled_lr
        config.setdefault('training', {}).setdefault('optimizer', {})['lr'] = scaled_lr
        if abs(scaled_lr - base_lr) > 1e-9:
            print(f"[INFO] Batch-aware LR scaling: base_lr={base_lr:.6f} -> scaled_lr={scaled_lr:.6f} (batch_scale={batch_scale:.2f}, power={lr_power})")

    scheduler = build_scheduler(optimizer, config)
    
    criterion = nn.CrossEntropyLoss()
    
    # 3. 保存配置快照
    exp_name = config.get('experiment', {}).get('name')
    save_dir = Path(config.get('output', {}).get('save_dir', './experiments')) / exp_name
    save_dir.mkdir(parents=True, exist_ok=True)
    save_config_snapshot(config, save_dir)
    print(f"\n[OK] Experiment dir: {save_dir}")

    analysis_dir = save_dir / 'analytics'
    importance_dir = analysis_dir / 'importance_snapshots'
    class_metrics_path = analysis_dir / 'class_metrics.csv'
    prune_log_path = analysis_dir / 'prune_events.jsonl'
    metadata_path = analysis_dir / 'metadata.json'
    analysis_dir.mkdir(parents=True, exist_ok=True)
    seeds_meta = {
        'config_seed': config.get('experiment', {}).get('seed', 42),
        'torch_initial_seed': torch.initial_seed(),
        'numpy_seed_head': int(np.random.get_state()[1][0]) if hasattr(np.random, 'get_state') else None,
        'time': datetime.now().isoformat(),
    }
    with open(metadata_path, 'w', encoding='utf-8') as f:
        json.dump(seeds_meta, f, ensure_ascii=False, indent=2)
    
    # 4. 训练循环
    epochs = config.get('training', {}).get('epochs', 100)
    best_acc = 0.0
    best_loss = float('inf')
    best_epoch = 0
    best_confusion = None
    best_per_class_acc = None
    best_class_metrics = None
    total_passive_deaths = 0
    optimizer_reset_events = 0
    final_val_acc = 0.0
    final_val_loss = 0.0
    nan_terminated = False
    evolution_paused_until = -1
    evolution_stopped = False
    epochs_since_best = 0
    training_history = []
    num_classes = config.get('data', {}).get('num_classes', 3)
    class_names = config.get('data', {}).get('class_names', ['COVID', 'Normal', 'Viral_Pneumonia'])
    per_class_acc = [0.0] * num_classes
    confusion = [[0] * num_classes for _ in range(num_classes)]
    preview_loss_deltas: List[float] = []
    
    # 保护机制配置
    nan_early_stop = config.get('evolution', {}).get('protection', {}).get('nan_early_stop', True)
    
    print("\n" + "=" * 60)
    print("  开始训练")
    print("=" * 60)
    
    for epoch in range(epochs):
        print(f"\n{'='*20} Epoch {epoch + 1}/{epochs} {'='*20}")
        
        # 训练
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, device, config
        )
        
        # NaN 检测（训练阶段）
        if math.isnan(train_loss) or math.isinf(train_loss):
            print(f"  [FATAL] ⛔ 训练 loss 出现 NaN/Inf！")
            if nan_early_stop:
                print(f"  [STOP] 检测到数值爆炸，提前终止训练。最佳模型保存在 epoch {best_epoch}")
                nan_terminated = True
                break
        
        # 验证
        val_loss, val_acc, per_class_acc, confusion = validate(
            model, val_loader, criterion, device, num_classes)
        final_val_acc = val_acc
        final_val_loss = val_loss

        class_metrics = _compute_class_metrics(confusion, class_names)
        _append_class_metrics(class_metrics_path, epoch, 'pre_evolution_full', class_metrics)

        importance_snapshot = _collect_importance_snapshot(model)
        _save_importance_snapshot(importance_dir, epoch, importance_snapshot)
        
        # NaN 检测（验证阶段）
        if math.isnan(val_loss) or math.isinf(val_loss):
            print(f"  [FATAL] ⛔ 验证 loss 出现 NaN/Inf！")
            if nan_early_stop:
                print(f"  [STOP] 检测到数值爆炸，提前终止训练。最佳模型保存在 epoch {best_epoch}")
                nan_terminated = True
                break
        
        # 学习率调度
        if scheduler:
            if isinstance(scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_acc)
            else:
                scheduler.step()
        
        current_lr = optimizer.param_groups[0]['lr']
        
        print(f"  训练 - Loss: {train_loss:.4f}, Acc: {train_acc:.2f}%")
        print(f"  验证 - Loss: {val_loss:.4f}, Acc: {val_acc:.2f}%")
        print(f"  学习率: {current_lr:.6f}")

        if config.get('evolution', {}).get('enabled', True):
            try:
                preview_batch = next(iter(val_loader))
                preview_loss_before, preview_conf_before = _evaluate_preview_batch(
                    model, criterion, preview_batch, device, num_classes
                )
                preview_metrics_before = _compute_class_metrics(preview_conf_before, class_names)
                _append_class_metrics(class_metrics_path, epoch, 'preview_pre_evolution', preview_metrics_before)
            except StopIteration:
                preview_batch = None
                preview_loss_before = None
                preview_conf_before = None
        else:
            preview_batch = None
            preview_loss_before = None
            preview_conf_before = None
    
        # 进化（含安全保护）
        evo_stats, evolution_paused_until, evolution_stopped = evolve_model(
            model, optimizer, config, epoch,
            val_acc=val_acc, best_acc=best_acc,
            evolution_paused_until=evolution_paused_until,
            evolution_stopped=evolution_stopped,
            epochs_since_best=epochs_since_best,
        )
        epoch_passive_deaths = 0
        if evo_stats:
            epoch_passive_deaths = evo_stats.get('total_passive_deaths', 0)
            total_passive_deaths += epoch_passive_deaths
            if evo_stats.get('optimizer_state_reset', False):
                optimizer_reset_events += 1

            preview_loss_after = None
            preview_conf_after = None
            if preview_batch is not None:
                preview_loss_after, preview_conf_after = _evaluate_preview_batch(
                    model, criterion, preview_batch, device, num_classes
                )
                delta_loss = preview_loss_after - preview_loss_before if preview_loss_before is not None else None
                if delta_loss is not None:
                    preview_loss_deltas.append(delta_loss)
                preview_metrics_after = _compute_class_metrics(preview_conf_after, class_names)
                _append_class_metrics(class_metrics_path, epoch, 'preview_post_evolution', preview_metrics_after)
                event_record = {
                    'epoch': epoch,
                    'val_acc': val_acc,
                    'val_loss': val_loss,
                    'preview_loss_before': preview_loss_before,
                    'preview_loss_after': preview_loss_after,
                    'delta_preview_loss': delta_loss,
                    'class_metrics_before': preview_metrics_before,
                    'class_metrics_after': preview_metrics_after,
                    'evolution_summary': _summarize_evolution_stats(evo_stats),
                }
            else:
                event_record = {
                    'epoch': epoch,
                    'val_acc': val_acc,
                    'val_loss': val_loss,
                    'evolution_summary': _summarize_evolution_stats(evo_stats),
                }
            _log_prune_event(prune_log_path, event_record)
        
        # 记录 epoch 级训练历史
        conn_sp = getattr(model, 'connection_sparsity', 0.0)
        filt_sp = getattr(model, 'filter_sparsity', 0.0)
        epoch_record = {
            'epoch': epoch,
            'train_loss': round(train_loss, 6),
            'train_acc': round(train_acc, 4),
            'val_loss': round(val_loss, 6),
            'val_acc': round(val_acc, 4),
            'lr': current_lr,
            'connection_sparsity': round(conn_sp, 6),
            'filter_sparsity': round(filt_sp, 6),
            'passive_deaths': epoch_passive_deaths,
            'evolution_stopped': evolution_stopped,
            'per_class_acc': {
                class_names[i] if i < len(class_names) else f'class_{i}':
                round(per_class_acc[i], 4)
                for i in range(num_classes)
            },
        }
        training_history.append(epoch_record)
        
        # 保存最佳模型 + 跟踪停滞计数
        if val_acc > best_acc:
            best_acc = val_acc
            best_loss = val_loss
            best_epoch = epoch
            best_confusion = [row[:] for row in confusion]
            best_per_class_acc = list(per_class_acc)
            best_class_metrics = [dict(item) for item in class_metrics]
            epochs_since_best = 0
            if config.get('output', {}).get('save_best', True):
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_acc': val_acc,
                    'config': config,
                }, save_dir / 'best_model.pth')
                print(f"  [SAVED] Best model (Acc: {val_acc:.2f}%)")
        else:
            epochs_since_best += 1
    
    # 5. 保存最终模型
    if config.get('output', {}).get('save_last', True):
        torch.save({
            'epoch': epochs,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_acc': final_val_acc,
            'config': config,
        }, save_dir / 'last_model.pth')
    
    training_time = time.time() - start_time
    
    # 6. 获取最终稀疏度
    def _clamp_sparsity(value: Any, default: float = 0.0) -> float:
        try:
            return max(0.0, min(1.0, float(value)))
        except (TypeError, ValueError):
            return default
    
    def _resolve_sparsity(attr_name: str) -> float:
        if hasattr(model, attr_name):
            return _clamp_sparsity(getattr(model, attr_name))
        if hasattr(model, 'get_sparsity_stats'):
            stats = model.get_sparsity_stats()
            value = stats.get(attr_name, stats.get('sparsity', 0.0))
            return _clamp_sparsity(value)
        return 0.0
    
    final_conn_sparsity = _resolve_sparsity('connection_sparsity')
    final_filter_sparsity = _resolve_sparsity('filter_sparsity')
    final_params = _count_trainable_params(model)
    compression_ratio = (initial_params / final_params) if final_params > 0 else 1.0
    parameter_reduction_pct = (1.0 - final_params / max(initial_params, 1)) * 100.0
    final_class_metrics = _compute_class_metrics(confusion, class_names)
    final_macro_metrics = _compute_macro_metrics(final_class_metrics)
    if not best_class_metrics:
        best_confusion = [row[:] for row in confusion]
        best_per_class_acc = list(per_class_acc)
        best_class_metrics = [dict(item) for item in final_class_metrics]
    best_macro_metrics = _compute_macro_metrics(best_class_metrics)
    peak_gpu_memory_mb = None
    if device.type == 'cuda':
        try:
            peak_gpu_memory_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2)
        except RuntimeError:
            peak_gpu_memory_mb = None

    input_size = int(config.get('data', {}).get('input_size', 224))
    inference_runs = int(config.get('recording', {}).get('profiling', {}).get('inference_runs', 100))
    inference_profile = measure_inference_profile(
        model,
        device,
        input_size=(1, 3, input_size, input_size),
        num_runs=inference_runs,
    )
    
    # 7. 构建结果摘要
    actual_epochs = epoch + 1 if not nan_terminated else epoch
    salvage_info = {
        'samples': len(preview_loss_deltas),
        'mean_delta_loss': mean(preview_loss_deltas) if preview_loss_deltas else 0.0,
        'max_delta_loss': max(preview_loss_deltas) if preview_loss_deltas else 0.0,
        'min_delta_loss': min(preview_loss_deltas) if preview_loss_deltas else 0.0,
    }

    summary = {
        'experiment_name': exp_name,
        'best_val_acc': best_acc,
        'best_val_loss': best_loss,
        'best_epoch': best_epoch,
        'final_val_acc': final_val_acc,
        'final_val_loss': final_val_loss if not (math.isnan(final_val_loss) or math.isinf(final_val_loss)) else None,
        'final_connection_sparsity': final_conn_sparsity,
        'final_filter_sparsity': final_filter_sparsity,
        'total_passive_deaths': total_passive_deaths,
        'total_epochs': epochs,
        'actual_epochs': actual_epochs,
        'nan_terminated': nan_terminated,
        'training_time_seconds': round(training_time, 1),
        'initial_params': initial_params,
        'final_params': final_params,
        'compression_ratio': round(compression_ratio, 6),
        'parameter_reduction_pct': round(parameter_reduction_pct, 4),
        'save_dir': str(save_dir),
        'target_filter_ratio': config.get('evolution', {}).get('budget_targeted', {}).get('target_filter_ratio', 0),
        'target_prune_intensity': config.get('evolution', {}).get('budget_targeted', {}).get('target_prune_intensity', 0),
        'connection_prune_ratio': config.get('evolution', {}).get('pruning', {}).get('connection_ratio', 0),
        'learning_rate': config.get('training', {}).get('optimizer', {}).get('lr', 0),
        'train_size': config.get('data', {}).get('train_size', None),
        'val_size': config.get('data', {}).get('val_size', None),
        'batch_size': config.get('data', {}).get('batch_size', None),
        'effective_batch': config.get('data', {}).get('effective_batch', None),
        'steps_per_epoch': config.get('data', {}).get('steps_per_epoch', None),
        'batch_scale': config.get('data', {}).get('batch_scale', None),
        'salvage_test': salvage_info,
        'peak_gpu_memory_mb': peak_gpu_memory_mb,
        'inference_time_ms': round(inference_profile['avg_inference_time_ms'], 6),
        'inference_gpu_memory_mb': inference_profile['inference_gpu_memory_mb'],
        'profile_runs': inference_profile['num_runs'],
        'fps': round(inference_profile['fps'], 4) if inference_profile['fps'] is not None else None,
        'best_macro_precision': round(best_macro_metrics['macro_precision'] * 100.0, 4),
        'best_macro_recall': round(best_macro_metrics['macro_recall'] * 100.0, 4),
        'best_macro_f1': round(best_macro_metrics['macro_f1'] * 100.0, 4),
        'final_macro_precision': round(final_macro_metrics['macro_precision'] * 100.0, 4),
        'final_macro_recall': round(final_macro_metrics['macro_recall'] * 100.0, 4),
        'final_macro_f1': round(final_macro_metrics['macro_f1'] * 100.0, 4),
        'best_per_class_acc': {
            class_names[i] if i < len(class_names) else f'class_{i}':
            round(best_per_class_acc[i], 4)
            for i in range(num_classes)
        },
        'final_per_class_acc': {
            class_names[i] if i < len(class_names) else f'class_{i}':
            round(per_class_acc[i], 4)
            for i in range(num_classes)
        },
        'evolution_stopped_early': evolution_stopped,
        'evolution_scheduler_type': config.get('evolution', {}).get('scheduler', {}).get('type', 'adaptive'),
        'optimizer_reset_on_evolve': config.get('evolution', {}).get('optimizer', {}).get('reset_on_evolve', False),
        'optimizer_reset_events': optimizer_reset_events,
    }
    
    # 8. 写入 summary.json
    summary_path = save_dir / 'summary.json'
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    
    # 9. 写入 training_history.json（epoch 级训练记录）
    history_path = save_dir / 'training_history.json'
    with open(history_path, 'w', encoding='utf-8') as f:
        json.dump({
            'experiment_name': exp_name,
            'class_names': class_names[:num_classes],
            'total_epochs': epochs,
            'actual_epochs': actual_epochs,
            'history': training_history,
        }, f, ensure_ascii=False, indent=2)
    
    # 10. 写入最终混淆矩阵和架构快照
    try:
        analysis_refs = {
            'class_metrics_csv': str(class_metrics_path.relative_to(save_dir)) if class_metrics_path.exists() else None,
            'prune_events': str(prune_log_path.relative_to(save_dir)) if prune_log_path.exists() else None,
            'importance_dir': str(importance_dir.relative_to(save_dir)) if importance_dir.exists() else None,
        }
        final_detail = {
            'confusion_matrix': confusion,
            'class_names': class_names[:num_classes],
            'best_confusion_matrix': best_confusion,
            'best_class_metrics': best_class_metrics,
            'final_class_metrics': final_class_metrics,
            'architecture_snapshot': get_architecture_snapshot(model),
            'salvage_test': salvage_info,
            'analytics': analysis_refs,
        }
        detail_path = save_dir / 'final_detail.json'
        with open(detail_path, 'w', encoding='utf-8') as f:
            json.dump(final_detail, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"  [WARN] 保存 final_detail.json 失败: {e}")
    print(f"  [SAVED] Summary: {summary_path}")
    
    print("\n" + "=" * 60)
    print(f"  训练完成！最佳验证准确率: {best_acc:.2f}%")
    print(f"  实验保存在: {save_dir}")
    print("=" * 60)
    
    return summary


def main():
    """主函数"""
    args = parse_args()
    
    print("\n" + "=" * 60)
    print("  LNN 统一训练系统")
    print("=" * 60)
    
    # 1. 构建配置
    config = build_config(args)
    
    # 2. 验证配置
    print("\n配置验证:")
    if not validate_config(config):
        print("[ERROR] Config validation failed")
        return
    
    # 3. 打印配置
    print_config(config)
    
    # 仅验证模式
    if args.validate_only:
        print("\n[OK] Config validation passed (validate-only mode)")
        return
    
    # Dry run 模式
    if args.dry_run:
        print("\n[OK] Dry run completed (no actual training)")
        return
    
    # 4. 执行训练
    result = run_training(config)
    
    return result


if __name__ == '__main__':
    main()
