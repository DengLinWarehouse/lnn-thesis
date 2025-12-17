"""
CIFAR-10 Training with Dynamic Sparse ResNet.

This example demonstrates how to train a LifeResNet on CIFAR-10 with
physical pruning and growth during training.

Features Demonstrated:
    - LifeResNet-18 architecture
    - Dependency chain construction for cascade synchronization
    - Periodic pruning and growth with parameter cap
    - Training logging and checkpoint management

Usage:
    python cifar_resnet.py

Requirements:
    - PyTorch
    - torchvision (for CIFAR-10)
    - tqdm (for progress bars)
"""

import os
import sys
import csv
import torch
import torch.nn as nn
import torch.optim as optim
from datetime import datetime
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

# Import LNN modules
from lnn.models import LifeResNet
from lnn.training import EvolutionaryOptimizer


# ============================================================================
# Configuration
# ============================================================================

# 获取脚本所在目录的父目录（项目根目录）
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

# 实验输出目录结构
EXPERIMENT_DIR = os.path.join(PROJECT_ROOT, 'experiments', 'cifar_resnet')
CHECKPOINT_DIR = os.path.join(EXPERIMENT_DIR, 'checkpoints')
LOG_DIR = os.path.join(EXPERIMENT_DIR, 'logs')
RESULT_DIR = os.path.join(EXPERIMENT_DIR, 'results')

# 确保目录存在
for dir_path in [CHECKPOINT_DIR, LOG_DIR, RESULT_DIR]:
    os.makedirs(dir_path, exist_ok=True)

# 生成带时间戳的实验名称
EXPERIMENT_TIMESTAMP = datetime.now().strftime('%Y%m%d_%H%M%S')

CONFIG = {
    # Training
    'epochs': 50,
    'batch_size': 128,
    'lr': 0.01,  # FIX: 从 0.1 降到 0.01，防止梯度爆炸导致 NaN
    'momentum': 0.9,
    'weight_decay': 5e-4,
    
    # Architecture
    'depth': 18,
    'num_classes': 10,
    
    # Evolution schedule
    'warmup_epochs': 5,  # FIX: 增加 warmup 周期，让 Fisher 分数有足够时间积累
    'cooldown_epochs': 5,
    'surgery_interval_steps': 200,
    'prune_rate': 0.1,
    'grow_rate': 0.05,
    'max_neurons': 512,
    
    # System
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    'data_dir': os.path.join(PROJECT_ROOT, 'data'),
    
    # Output paths (organized structure)
    'checkpoint_dir': CHECKPOINT_DIR,
    'log_dir': LOG_DIR,
    'result_dir': RESULT_DIR,
    'log_file': os.path.join(LOG_DIR, f'training_log_{EXPERIMENT_TIMESTAMP}.csv'),
    'best_model_path': os.path.join(CHECKPOINT_DIR, 'best_model.pt'),
    'final_model_path': os.path.join(CHECKPOINT_DIR, f'final_model_{EXPERIMENT_TIMESTAMP}.pt'),
}


# ============================================================================
# Data Loading
# ============================================================================

def get_cifar_loaders(batch_size: int, data_dir: str):
    """Create CIFAR-10 data loaders with standard augmentation."""
    
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(
            (0.4914, 0.4822, 0.4465),
            (0.2023, 0.1994, 0.2010)
        ),
    ])
    
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            (0.4914, 0.4822, 0.4465),
            (0.2023, 0.1994, 0.2010)
        ),
    ])
    
    trainset = datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=transform_train
    )
    trainloader = DataLoader(
        trainset, batch_size=batch_size, shuffle=True, num_workers=2
    )
    
    testset = datasets.CIFAR10(
        root=data_dir, train=False, download=True, transform=transform_test
    )
    testloader = DataLoader(
        testset, batch_size=batch_size, shuffle=False, num_workers=2
    )
    
    return trainloader, testloader


# ============================================================================
# Training Functions
# ============================================================================

def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_one_epoch(
    epoch: int,
    model: nn.Module,
    evo_wrapper: EvolutionaryOptimizer,
    trainloader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    config: dict,
    csv_writer
):
    """Train for one epoch with optional surgery."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    # Determine training phase
    is_warmup = epoch < config['warmup_epochs']
    is_cooldown = epoch >= (config['epochs'] - config['cooldown_epochs'])
    
    pbar = tqdm(trainloader, desc=f"Epoch {epoch:3d}")
    
    for i, (inputs, labels) in enumerate(pbar):
        inputs = inputs.to(config['device'])
        labels = labels.to(config['device'])
        
        # Forward and backward
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        
        # FIX: 检查 Loss 是否为 NaN，防止 NaN 传播
        if torch.isnan(loss) or torch.isinf(loss):
            print(f"[Warning] Epoch {epoch} Step {i}: Loss is NaN/Inf, skipping this batch")
            continue
            
        loss.backward()
        
        # FIX: 梯度裁剪，防止梯度爆炸
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        # Surgery decision
        is_surgery_time = (
            not is_warmup and
            not is_cooldown and
            i > 0 and
            i % config['surgery_interval_steps'] == 0
        )
        
        pruned_count = 0
        grown_count = 0
        
        if is_surgery_time:
            # Prune
            prune_stats = evo_wrapper.prune_global(
                prune_ratio=config['prune_rate']
            )
            pruned_count = prune_stats.get('total_pruned', 0)
            
            # Grow (with cap)
            grow_stats = evo_wrapper.grow_global(
                grow_ratio=config['grow_rate'],
                max_neurons=config['max_neurons']
            )
            grown_count = grow_stats.get('total_grown', 0)
            
            if pruned_count > 0 or grown_count > 0:
                tqdm.write(
                    f"[Surgery] Step {i}: Pruned {pruned_count}, "
                    f"Grown {grown_count}, Params: {count_parameters(model):,}"
                )
        
        # Statistics
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        # Progress bar
        pbar.set_postfix({
            'Loss': f"{running_loss/(i+1):.3f}",
            'Acc': f"{100.*correct/total:.2f}%",
            'Params': f"{count_parameters(model):,}"
        })
        
        # Logging
        if is_surgery_time or i % 100 == 0:
            csv_writer.writerow([
                epoch, i, loss.item(),
                count_parameters(model),
                pruned_count, grown_count
            ])
    
    train_loss = running_loss / len(trainloader)
    train_acc = 100. * correct / total
    
    return train_loss, train_acc


def evaluate(
    model: nn.Module,
    testloader: DataLoader,
    device: str
) -> float:
    """Evaluate model on test set."""
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for inputs, labels in testloader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    
    return 100. * correct / total


# ============================================================================
# Main
# ============================================================================

def main():
    print("=" * 60)
    print("CIFAR-10 Training with Dynamic Sparse ResNet")
    print("=" * 60)
    print(f"Device: {CONFIG['device']}")
    print(f"ResNet Depth: {CONFIG['depth']}")
    print(f"Epochs: {CONFIG['epochs']}")
    print()
    print(f"Output Directories:")
    print(f"  Checkpoints: {CONFIG['checkpoint_dir']}")
    print(f"  Logs: {CONFIG['log_dir']}")
    print(f"  Results: {CONFIG['result_dir']}")
    print()
    
    # Setup logging
    log_file = open(CONFIG['log_file'], 'w', newline='')
    writer = csv.writer(log_file)
    writer.writerow(['Epoch', 'Step', 'Loss', 'Params', 'Pruned', 'Grown'])
    
    # Data
    print("Loading CIFAR-10 dataset...")
    trainloader, testloader = get_cifar_loaders(
        CONFIG['batch_size'], CONFIG['data_dir']
    )
    
    # Model
    print(f"Creating LifeResNet-{CONFIG['depth']}...")
    model = LifeResNet(
        num_classes=CONFIG['num_classes'],
        depth=CONFIG['depth']
    ).to(CONFIG['device'])
    
    initial_params = count_parameters(model)
    print(f"Initial Parameters: {initial_params:,}")
    print(model.get_architecture_summary())
    print()
    
    # Optimizer
    optimizer = optim.SGD(
        model.parameters(),
        lr=CONFIG['lr'],
        momentum=CONFIG['momentum'],
        weight_decay=CONFIG['weight_decay']
    )
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=CONFIG['epochs']
    )
    
    # Loss function
    criterion = nn.CrossEntropyLoss()
    
    # Evolutionary optimizer wrapper
    evo_wrapper = EvolutionaryOptimizer(optimizer, model)
    
    # CRITICAL: Build dependency chain for ResNet
    print("Building dependency chain for cascade synchronization...")
    model.build_chain(evo_wrapper)
    
    # Attach Fisher hooks
    evo_wrapper.attach_hooks()
    
    # Training loop
    print("\nStarting training...")
    print("-" * 60)
    
    best_acc = 0.0
    
    for epoch in range(CONFIG['epochs']):
        # Train
        train_loss, train_acc = train_one_epoch(
            epoch, model, evo_wrapper, trainloader,
            criterion, optimizer, CONFIG, writer
        )
        
        # Evaluate
        test_acc = evaluate(model, testloader, CONFIG['device'])
        
        # LR scheduler
        scheduler.step()
        
        # Summary
        current_params = count_parameters(model)
        compression = initial_params / current_params
        
        print(
            f"Epoch {epoch:3d} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.2f}% | "
            f"Test Acc: {test_acc:.2f}% | "
            f"Params: {current_params:,} ({compression:.2f}x)"
        )
        
        # Track best
        if test_acc > best_acc:
            best_acc = test_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_acc': best_acc,
                'config': CONFIG,
            }, CONFIG['best_model_path'])
    
    # Cleanup
    evo_wrapper.detach_hooks()
    log_file.close()
    
    # Save final model
    torch.save({
        'epoch': CONFIG['epochs'] - 1,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'final_acc': test_acc,
        'best_acc': best_acc,
        'initial_params': initial_params,
        'final_params': count_parameters(model),
        'config': CONFIG,
    }, CONFIG['final_model_path'])
    
    # Final summary
    print()
    print("=" * 60)
    print("Training Complete!")
    print("=" * 60)
    print(f"Best Test Accuracy: {best_acc:.2f}%")
    print(f"Initial Parameters: {initial_params:,}")
    print(f"Final Parameters: {count_parameters(model):,}")
    print(f"Compression Ratio: {initial_params/count_parameters(model):.2f}x")
    print()
    print("Output Files:")
    print(f"  Training Log: {CONFIG['log_file']}")
    print(f"  Best Model: {CONFIG['best_model_path']}")
    print(f"  Final Model: {CONFIG['final_model_path']}")


if __name__ == '__main__':
    main()
