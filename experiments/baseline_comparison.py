import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import torch.nn.utils.prune as prune
import pandas as pd
import matplotlib.pyplot as plt
import time

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models.life_resnet import LifeResNet
from src.core.life_conv import LifeConv2d
from src.core.life_linear import LifeLinear

def get_cifar_loaders(batch_size=128):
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
    
    trainset = datasets.CIFAR10(root='./dataset', train=True, download=True, transform=transform_train)
    trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=0)
    
    testset = datasets.CIFAR10(root='./dataset', train=False, download=True, transform=transform_test)
    testloader = DataLoader(testset, batch_size=100, shuffle=False, num_workers=0)
    
    return trainloader, testloader

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def count_active_parameters(model):
    """
    Count parameters considering pruned weights (zeroed out by torch.nn.utils.prune)
    """
    total_active = 0
    for module in model.modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            # If pruned, it has weight_mask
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
    return train_loss/len(loader), 100.*correct/total

def validate(model, loader, criterion, device):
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
    return val_loss/len(loader), 100.*correct/total

def run_baseline(mode='static', epochs=30, output_dir='experiments/baseline'):
    print(f"\nRunning Baseline: {mode.upper()}")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, test_loader = get_cifar_loaders()
    
    # Initialize Model (Same architecture as LNN)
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
        'params': []
    }
    
    # Parameters for iterative pruning
    pruning_amount = 0.02 # 2% per epoch -> ~55% remaining after 30 epochs
    
    for epoch in range(epochs):
        t0 = time.time()
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc = validate(model, test_loader, criterion, device)
        scheduler.step()
        
        # Apply Pruning if mode is 'pruning'
        if mode == 'pruning':
            # Prune all Conv and Linear layers
            for name, module in model.named_modules():
                if isinstance(module, (LifeConv2d, LifeLinear)):
                    # Check if standard pruning can be applied to Life layers (they inherit from nn.Conv2d/Linear)
                    # Yes, LifeConv2d inherits nn.Conv2d
                    try:
                        prune.l1_unstructured(module, name='weight', amount=pruning_amount)
                    except:
                        pass # Skip if already pruned or issue
            
            curr_params = count_active_parameters(model)
        else:
            curr_params = count_parameters(model)
            
        history['Epoch'].append(epoch)
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['params'].append(curr_params)
        
        print(f"Epoch {epoch}: Train Loss={train_loss:.3f}, Acc={train_acc:.2f}% | Val Acc={val_acc:.2f}% | Params={curr_params:,} | Time={time.time()-t0:.1f}s")

    # Save Log
    os.makedirs(output_dir, exist_ok=True)
    pd.DataFrame(history).to_csv(os.path.join(output_dir, f'{mode}_log.csv'), index=False)
    
    # Make pruning permanent at the end to clean up
    if mode == 'pruning':
        for module in model.modules():
            if isinstance(module, (LifeConv2d, LifeLinear)):
                 if prune.is_pruned(module):
                    prune.remove(module, 'weight')
    
    return history

def plot_comparison(lnn_log_path, baseline_dir, output_path):
    print("\nGenerating Comparison Plots...")
    
    # Load Logs
    try:
        lnn_df = pd.read_csv(lnn_log_path)
        static_df = pd.read_csv(os.path.join(baseline_dir, 'static_log.csv'))
        pruning_df = pd.read_csv(os.path.join(baseline_dir, 'pruning_log.csv'))
    except FileNotFoundError as e:
        print(f"Error loading logs: {e}")
        return

    plt.figure(figsize=(15, 5))
    
    # 1. Validation Accuracy vs Epoch
    plt.subplot(1, 3, 1)
    plt.plot(lnn_df['Epoch'], lnn_df['val_acc'], label='LNN (Dynamic)', color='green', linewidth=2)
    plt.plot(static_df['Epoch'], static_df['val_acc'], label='Static Baseline', color='blue', linestyle='--')
    plt.plot(pruning_df['Epoch'], pruning_df['val_acc'], label='L1 Pruning', color='red', linestyle='-.')
    plt.xlabel('Epoch')
    plt.ylabel('Validation Accuracy (%)')
    plt.title('Accuracy Evolution')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 2. Parameter Count vs Epoch
    plt.subplot(1, 3, 2)
    plt.plot(lnn_df['Epoch'], lnn_df['params'] / 1e6, label='LNN (Dynamic)', color='green', linewidth=2)
    plt.plot(static_df['Epoch'], static_df['params'] / 1e6, label='Static Baseline', color='blue', linestyle='--')
    plt.plot(pruning_df['Epoch'], pruning_df['params'] / 1e6, label='L1 Pruning', color='red', linestyle='-.')
    plt.xlabel('Epoch')
    plt.ylabel('Parameters (Millions)')
    plt.title('Parameter Efficiency')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 3. Accuracy vs Parameters (Pareto Frontier)
    plt.subplot(1, 3, 3)
    plt.scatter(lnn_df['params'] / 1e6, lnn_df['val_acc'], c=lnn_df['Epoch'], cmap='Greens', label='LNN', alpha=0.8)
    plt.plot(static_df['params'].iloc[-1] / 1e6, static_df['val_acc'].iloc[-1], 'b*', markersize=15, label='Static Final')
    plt.scatter(pruning_df['params'] / 1e6, pruning_df['val_acc'], c=pruning_df['Epoch'], cmap='Reds', label='Pruning', marker='x', alpha=0.6)
    plt.xlabel('Parameters (Millions)')
    plt.ylabel('Validation Accuracy (%)')
    plt.title('Accuracy vs Parameters')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.gca().invert_xaxis() # Fewer params (right to left) is better? No, standard is left to right.
    # Usually we want High Acc (Up) and Low Params (Left).
    # Let's keep normal axis but remember goal is Top-Left.
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    print(f"Comparison plot saved to {output_path}")

def main():
    output_dir = 'experiments/baseline'
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Run Static Baseline
    run_baseline('static', epochs=30, output_dir=output_dir)
    
    # 2. Run Pruning Baseline
    run_baseline('pruning', epochs=30, output_dir=output_dir)
    
    # 3. Compare with LNN (Assuming LNN log exists)
    lnn_log = 'experiments/phase3_rcc_test/training_log.csv'
    if os.path.exists(lnn_log):
        plot_comparison(lnn_log, output_dir, os.path.join(output_dir, 'comparison_result.png'))
    else:
        print(f"LNN Log not found at {lnn_log}. Comparison skipped.")

if __name__ == '__main__':
    main()

