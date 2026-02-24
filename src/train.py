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
import time
import argparse
from pathlib import Path
from datetime import datetime

# 添加src到路径
sys.path.insert(0, str(Path(__file__).parent))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import transforms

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
    """配置设备"""
    device_type = config.get('device', {}).get('type', 'auto')
    gpu_id = config.get('device', {}).get('gpu_id', 0)
    
    if device_type == 'auto':
        if torch.cuda.is_available():
            device = torch.device(f'cuda:{gpu_id}')
            print(f"[OK] Using GPU: {torch.cuda.get_device_name(gpu_id)}")
        else:
            device = torch.device('cpu')
            print("[INFO] CUDA not available, using CPU")
    elif device_type == 'cuda':
        device = torch.device(f'cuda:{gpu_id}')
        print(f"[OK] Using GPU: {torch.cuda.get_device_name(gpu_id)}")
    else:
        device = torch.device('cpu')
        print("[INFO] Using CPU")
    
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
    else:
        raise ValueError(
            f"未知的模型类型: {model_type}. "
            f"请使用 UnifiedLifeResNet50/101、ConnectionLifeResNet50/101、FilterLifeResNet50/101 等配置名。"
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


def build_dataloader(config: dict):
    """构建数据加载器"""
    import platform
    
    data_config = config.get('data', {})
    batch_size = data_config.get('batch_size', 32)
    data_root = data_config.get('data_root', './data/input_data')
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
        
        if (batch_idx + 1) % log_interval == 0:
            print(f'  Batch [{batch_idx + 1}/{len(train_loader)}] '
                  f'Loss: {running_loss / (batch_idx + 1):.4f} '
                  f'Acc: {100. * correct / total:.2f}%')
    
    return running_loss / len(train_loader), 100. * correct / total


def validate(model, val_loader, criterion, device):
    """验证"""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for inputs, targets in val_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
    
    return running_loss / len(val_loader), 100. * correct / total


def evolve_model(model, optimizer, config, epoch):
    """执行模型进化
    
    连接剪枝策略由 target_filter_ratio 控制：
    - target_filter_ratio > 0：预算化定向灭活（对弱Filter施加硬配额）
    - target_filter_ratio = 0：纯连接重要性剪枝
    """
    evo_config = config.get('evolution', {})
    
    if not evo_config.get('enabled', True):
        return {}
    
    # 检查warmup/cooldown期
    epochs = config.get('training', {}).get('epochs', 100)
    warmup_epochs = config.get('training', {}).get('warmup', {}).get('epochs', 5)
    cooldown_epochs = config.get('training', {}).get('cooldown', {}).get('epochs', 5)
    
    if epoch < warmup_epochs:
        print(f"  [进化] Warmup期 ({epoch + 1}/{warmup_epochs})，跳过进化")
        return {}
    if epoch >= epochs - cooldown_epochs:
        print(f"  [进化] Cooldown期，跳过进化")
        return {}
    
    # 获取进化参数
    prune_config = evo_config.get('pruning', {})
    grow_config = evo_config.get('growth', {})
    budget_targeted_config = evo_config.get('budget_targeted', {})
    
    conn_prune = prune_config.get('connection_ratio', 0.1)
    conn_grow = grow_config.get('connection_ratio', 0.05)
    filter_grow = grow_config.get('filter_ratio', 0.05)
    
    # 定向灭活参数（target_filter_ratio=0 表示禁用）
    target_filter_ratio = budget_targeted_config.get('target_filter_ratio', 0.05)
    target_prune_intensity = budget_targeted_config.get('target_prune_intensity', 0.9)
    max_deaths = budget_targeted_config.get('max_deaths', -1)
    
    # 日志打印
    print(f"  [进化] 连接剪枝率={conn_prune}, 连接生长率={conn_grow}")
    print(f"         Filter生长率={filter_grow}")
    if target_filter_ratio > 0:
        print(f"         定向灭活: target_ratio={target_filter_ratio}, "
              f"intensity={target_prune_intensity}")
    else:
        print(f"         纯连接重要性剪枝（定向灭活已禁用）")
    
    # 调用模型的进化方法
    if hasattr(model, 'evolve'):
        stats = model.evolve(
            optimizer=optimizer,
            connection_prune_ratio=conn_prune,
            connection_grow_ratio=conn_grow,
            filter_grow_ratio=filter_grow,
            target_filter_ratio=target_filter_ratio,
            target_prune_intensity=target_prune_intensity,
            max_deaths=max_deaths,
        )
        
        # 打印被动死亡统计（A' 的核心观测指标）
        passive_deaths = stats.get('total_passive_deaths', 0)
        if passive_deaths > 0:
            print(f"         被动死亡 Filter 数: {passive_deaths}")
        
        return stats
    
    return {}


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
    
    # 挂载重要性评估梯度钩子（必须在训练开始前调用）
    # 钩子在反向传播时更新 connection_importance（Taylor一阶）和 fisher_accumulator（Filter级Fisher信息）
    # 不挂载则所有重要性评估失效，剪枝决策退化为基于初始|w|的静态排序
    if hasattr(model, 'attach_importance_hooks'):
        model.attach_importance_hooks()
        print("[OK] Importance hooks attached")
    
    optimizer = build_optimizer(model, config)
    scheduler = build_scheduler(optimizer, config)
    train_loader, val_loader = build_dataloader(config)
    
    if train_loader is None:
        raise RuntimeError("Data loading failed, check data path")
    
    criterion = nn.CrossEntropyLoss()
    
    # 3. 保存配置快照
    exp_name = config.get('experiment', {}).get('name')
    save_dir = Path(config.get('output', {}).get('save_dir', './experiments')) / exp_name
    save_dir.mkdir(parents=True, exist_ok=True)
    save_config_snapshot(config, save_dir)
    print(f"\n[OK] Experiment dir: {save_dir}")
    
    # 4. 训练循环
    epochs = config.get('training', {}).get('epochs', 100)
    best_acc = 0.0
    best_loss = float('inf')
    best_epoch = 0
    total_passive_deaths = 0
    final_val_acc = 0.0
    final_val_loss = 0.0
    
    print("\n" + "=" * 60)
    print("  开始训练")
    print("=" * 60)
    
    for epoch in range(epochs):
        print(f"\n{'='*20} Epoch {epoch + 1}/{epochs} {'='*20}")
        
        # 训练
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, device, config
        )
        
        # 验证
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        final_val_acc = val_acc
        final_val_loss = val_loss
        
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
        
        # 进化
        evo_stats = evolve_model(model, optimizer, config, epoch)
        if evo_stats:
            passive_deaths = evo_stats.get('total_passive_deaths', 0)
            total_passive_deaths += passive_deaths
            print(f"  进化统计: {evo_stats}")
        
        # 保存最佳模型
        if val_acc > best_acc:
            best_acc = val_acc
            best_loss = val_loss
            best_epoch = epoch
            if config.get('output', {}).get('save_best', True):
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_acc': val_acc,
                    'config': config,
                }, save_dir / 'best_model.pth')
                print(f"  [SAVED] Best model (Acc: {val_acc:.2f}%)")
    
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
    final_conn_sparsity = 0.0
    final_filter_sparsity = 0.0
    if hasattr(model, 'connection_sparsity'):
        final_conn_sparsity = model.connection_sparsity
    if hasattr(model, 'filter_sparsity'):
        final_filter_sparsity = model.filter_sparsity
    
    # 7. 构建结果摘要
    summary = {
        'experiment_name': exp_name,
        'best_val_acc': best_acc,
        'best_val_loss': best_loss,
        'best_epoch': best_epoch,
        'final_val_acc': final_val_acc,
        'final_val_loss': final_val_loss,
        'final_connection_sparsity': final_conn_sparsity,
        'final_filter_sparsity': final_filter_sparsity,
        'total_passive_deaths': total_passive_deaths,
        'total_epochs': epochs,
        'training_time_seconds': round(training_time, 1),
        'save_dir': str(save_dir),
        'target_filter_ratio': config.get('evolution', {}).get('budget_targeted', {}).get('target_filter_ratio', 0),
        'target_prune_intensity': config.get('evolution', {}).get('budget_targeted', {}).get('target_prune_intensity', 0),
        'connection_prune_ratio': config.get('evolution', {}).get('pruning', {}).get('connection_ratio', 0),
        'learning_rate': config.get('training', {}).get('optimizer', {}).get('lr', 0),
    }
    
    # 8. 写入 summary.json
    summary_path = save_dir / 'summary.json'
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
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

