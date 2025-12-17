"""
Baseline Comparison
===================

Compares three training approaches on CIFAR-10:
1. Static: Standard ResNet without pruning/growth
2. Mask Pruning: Traditional L1 unstructured pruning (masking)
3. LNN: Dynamic physical sparsity

Generates comparison plots for paper/presentation.
"""

import os
import sys
import time
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.utils.prune as prune
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import pandas as pd
import matplotlib.pyplot as plt

from lnn import LifeResNet, LifeConv2d, LifeLinear


def get_cifar_loaders(batch_size=128):
    """Get CIFAR-10 data loaders."""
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
    
    trainset = datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_train)
    trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=0)
    
    testset = datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)
    testloader = DataLoader(testset, batch_size=100, shuffle=False, num_workers=0)
    
    return trainloader, testloader


def count_parameters(model):
    """Count total trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_active_parameters(model):
    """Count active (non-pruned) parameters for mask-based pruning."""
    total_active = 0
    for module in model.modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            if hasattr(module, 'weight_mask'):
                total_active += int(torch.sum(module.weight_mask).item())
                if module.bias is not None:
                    total_active += module.bias.numel()
            else:
                total_active += module.weight.numel()
                if module.bias is not None:
                    total_active += module.bias.numel()
    return total_active


def train_epoch(model, loader, optimizer, criterion, device):
    """Train for one epoch."""
    model.train()
    train_loss = 0
    correct = 0
    total = 0
    
    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        
        train_loss += loss.item()
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()
    
    return train_loss / len(loader), 100. * correct / total


def validate(model, loader, criterion, device):
    """Validate the model."""
    model.eval()
    val_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            val_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
    
    return val_loss / len(loader), 100. * correct / total


def run_baseline(mode='static', epochs=30, output_dir='experiments/baseline'):
    """
    Run a baseline experiment.
    
    Args:
        mode: 'static' (no pruning) or 'pruning' (L1 mask pruning)
        epochs: Number of training epochs
        output_dir: Directory to save logs
    
    Returns:
        Training history dictionary
    """
    print(f"\n{'='*60}")
    print(f"Running Baseline: {mode.upper()}")
    print(f"{'='*60}")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, test_loader = get_cifar_loaders()
    
    # Initialize model (same architecture as LNN)
    model = LifeResNet(num_classes=10, depth=18, base_channels=64).to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    history = {
        'Epoch': [],
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': [],
        'params': [],
        'time': []
    }
    
    # Pruning parameters (for 'pruning' mode)
    pruning_amount = 0.02  # 2% per epoch -> ~55% remaining after 30 epochs
    
    for epoch in range(epochs):
        t0 = time.time()
        
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc = validate(model, test_loader, criterion, device)
        scheduler.step()
        
        # Apply L1 pruning if in pruning mode
        if mode == 'pruning':
            for name, module in model.named_modules():
                if isinstance(module, (LifeConv2d, LifeLinear)):
                    try:
                        prune.l1_unstructured(module, name='weight', amount=pruning_amount)
                    except Exception:
                        pass  # Skip if already pruned
            
            curr_params = count_active_parameters(model)
        else:
            curr_params = count_parameters(model)
        
        epoch_time = time.time() - t0
        
        history['Epoch'].append(epoch)
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['params'].append(curr_params)
        history['time'].append(epoch_time)
        
        print(f"Epoch {epoch}: Train Loss={train_loss:.3f}, Acc={train_acc:.2f}% | "
              f"Val Acc={val_acc:.2f}% | Params={curr_params:,} | Time={epoch_time:.1f}s")
    
    # Save log
    os.makedirs(output_dir, exist_ok=True)
    pd.DataFrame(history).to_csv(os.path.join(output_dir, f'{mode}_log.csv'), index=False)
    
    # Make pruning permanent (cleanup)
    if mode == 'pruning':
        for module in model.modules():
            if isinstance(module, (LifeConv2d, LifeLinear)):
                if prune.is_pruned(module):
                    try:
                        prune.remove(module, 'weight')
                    except Exception:
                        pass
    
    return history


def plot_comparison(lnn_log_path, baseline_dir, output_path):
    """
    Generate comparison plots.
    
    Args:
        lnn_log_path: Path to LNN training log
        baseline_dir: Directory containing baseline logs
        output_path: Path to save comparison figure
    """
    print("\nGenerating Comparison Plots...")
    
    # Load logs
    try:
        lnn_df = pd.read_csv(lnn_log_path)
        static_df = pd.read_csv(os.path.join(baseline_dir, 'static_log.csv'))
        pruning_df = pd.read_csv(os.path.join(baseline_dir, 'pruning_log.csv'))
    except FileNotFoundError as e:
        print(f"Error loading logs: {e}")
        print("Run the LNN experiment first (e.g., rcc_analysis_demo.py)")
        return
    
    # Normalize column names
    def get_col(df, options):
        for opt in options:
            if opt in df.columns:
                return df[opt]
        return None
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # 1. Validation Accuracy vs Epoch
    ax1 = axes[0]
    ax1.plot(lnn_df['Epoch'], get_col(lnn_df, ['val_acc', 'ValAcc']), 
             label='LNN (Dynamic)', color='green', linewidth=2)
    ax1.plot(static_df['Epoch'], get_col(static_df, ['val_acc', 'ValAcc']), 
             label='Static Baseline', color='blue', linestyle='--')
    ax1.plot(pruning_df['Epoch'], get_col(pruning_df, ['val_acc', 'ValAcc']), 
             label='L1 Pruning (Mask)', color='red', linestyle='-.')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Validation Accuracy (%)')
    ax1.set_title('Accuracy Evolution')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Parameter Count vs Epoch
    ax2 = axes[1]
    lnn_params = get_col(lnn_df, ['params', 'Params'])
    static_params = get_col(static_df, ['params', 'Params'])
    pruning_params = get_col(pruning_df, ['params', 'Params'])
    
    ax2.plot(lnn_df['Epoch'], lnn_params / 1e6, 
             label='LNN (Physical)', color='green', linewidth=2)
    ax2.plot(static_df['Epoch'], static_params / 1e6, 
             label='Static', color='blue', linestyle='--')
    ax2.plot(pruning_df['Epoch'], pruning_params / 1e6, 
             label='L1 Pruning (Active)', color='red', linestyle='-.')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Parameters (Millions)')
    ax2.set_title('Parameter Efficiency')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. Accuracy vs Parameters (Pareto Frontier)
    ax3 = axes[2]
    lnn_acc = get_col(lnn_df, ['val_acc', 'ValAcc'])
    static_acc = get_col(static_df, ['val_acc', 'ValAcc'])
    pruning_acc = get_col(pruning_df, ['val_acc', 'ValAcc'])
    
    scatter1 = ax3.scatter(lnn_params / 1e6, lnn_acc, 
                           c=lnn_df['Epoch'], cmap='Greens', label='LNN', alpha=0.8, s=50)
    ax3.plot(static_params.iloc[-1] / 1e6, static_acc.iloc[-1], 
             'b*', markersize=15, label='Static Final')
    ax3.scatter(pruning_params / 1e6, pruning_acc, 
                c=pruning_df['Epoch'], cmap='Reds', label='Pruning', marker='x', alpha=0.6, s=50)
    
    ax3.set_xlabel('Parameters (Millions)')
    ax3.set_ylabel('Validation Accuracy (%)')
    ax3.set_title('Accuracy vs Parameters')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    plt.colorbar(scatter1, ax=ax3, label='Epoch')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Comparison plot saved to: {output_path}")
    plt.close()


def main():
    """Main entry point."""
    output_dir = 'experiments/baseline'
    os.makedirs(output_dir, exist_ok=True)
    
    print("="*60)
    print("LNN Baseline Comparison Experiment")
    print("="*60)
    print("\nThis script runs two baseline methods and compares with LNN:")
    print("  1. Static: No pruning/growth")
    print("  2. L1 Pruning: Traditional mask-based pruning")
    print("  3. LNN: Run separately via rcc_analysis_demo.py")
    print()
    
    # 1. Run Static Baseline
    run_baseline('static', epochs=30, output_dir=output_dir)
    
    # 2. Run Pruning Baseline  
    run_baseline('pruning', epochs=30, output_dir=output_dir)
    
    # 3. Compare with LNN (if log exists)
    lnn_log_paths = [
        'experiments/rcc_analysis_demo/training_log.csv',
        'experiments/RCC_Analysis_Demo_*/training_log.csv',
    ]
    
    lnn_log = None
    for path in lnn_log_paths:
        if '*' in path:
            import glob
            matches = glob.glob(path)
            if matches:
                lnn_log = sorted(matches)[-1]  # Latest
                break
        elif os.path.exists(path):
            lnn_log = path
            break
    
    if lnn_log and os.path.exists(lnn_log):
        plot_comparison(lnn_log, output_dir, os.path.join(output_dir, 'comparison_result.png'))
    else:
        print(f"\nLNN log not found. Run rcc_analysis_demo.py first, then re-run this script.")
        print("Skipping comparison plot generation.")
    
    print("\n" + "="*60)
    print("Baseline experiments complete!")
    print(f"Results saved to: {output_dir}/")
    print("="*60)


if __name__ == '__main__':
    main()
