"""
MNIST Basic Example
===================

A minimal example demonstrating dynamic physical sparsity on MNIST.

This script shows how to:
1. Create a sparse-capable MLP using LifeLinear layers
2. Set up layer dependencies for cascade synchronization
3. Perform periodic pruning during training
4. Observe memory savings from physical sparsity

Usage:
    python mnist_basic.py

Requirements:
    pip install torch torchvision
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import time

# Import from LNN package
from lnn import LifeLinear, EvolutionaryOptimizer


# ============ Configuration ============
BATCH_SIZE = 128
LEARNING_RATE = 0.01
MOMENTUM = 0.9
EPOCHS = 15
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Evolution schedule
WARMUP_EPOCHS = 2      # Train without pruning initially
PRUNE_INTERVAL = 3     # Prune every N epochs after warmup
PRUNE_RATIO = 0.15     # Remove 15% of neurons each surgery


# ============ Model Definition ============
class SparseMLP(nn.Module):
    """
    A simple MLP using LifeLinear layers for dynamic sparsity.
    
    Architecture: 784 -> 512 -> 256 -> 10
    """
    
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        
        # Use LifeLinear instead of nn.Linear
        self.layer1 = LifeLinear(784, 512)
        self.act1 = nn.ReLU()
        
        self.layer2 = LifeLinear(512, 256)
        self.act2 = nn.ReLU()
        
        self.layer3 = LifeLinear(256, 10)
    
    def forward(self, x):
        x = self.flatten(x)
        x = self.act1(self.layer1(x))
        x = self.act2(self.layer2(x))
        x = self.layer3(x)
        return x


def count_neurons(model: nn.Module) -> int:
    """Count total neurons in all LifeLinear layers."""
    count = 0
    for m in model.modules():
        if isinstance(m, LifeLinear):
            count += m.out_features
    return count


def count_parameters(model: nn.Module) -> int:
    """Count total trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_epoch(model, loader, optimizer, criterion, device):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for data, target in loader:
        data, target = data.to(device), target.to(device)
        
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        pred = output.argmax(dim=1)
        correct += pred.eq(target).sum().item()
        total += target.size(0)
    
    return total_loss / len(loader), 100. * correct / total


def evaluate(model, loader, criterion, device):
    """Evaluate model on test set."""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for data, target in loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            total_loss += criterion(output, target).item()
            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()
            total += target.size(0)
    
    return total_loss / len(loader), 100. * correct / total


def main():
    print("=" * 60)
    print("LNN MNIST Example - Dynamic Physical Sparsity")
    print("=" * 60)
    print(f"Device: {DEVICE}")
    print()
    
    # Data loading
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST('./data', train=False, transform=transform)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE)
    
    # Model setup
    model = SparseMLP().to(DEVICE)
    print(f"Initial neurons: {count_neurons(model)}")
    print(f"Initial parameters: {count_parameters(model):,}")
    print()
    
    # Optimizer setup
    base_optimizer = optim.SGD(model.parameters(), lr=LEARNING_RATE, momentum=MOMENTUM)
    evo_optimizer = EvolutionaryOptimizer(base_optimizer, model)
    
    # IMPORTANT: Set up layer dependencies for cascade sync
    # When layer1 is pruned, layer2's input dimension must sync
    evo_optimizer.chain_layers(model.layer1, model.layer2)
    evo_optimizer.chain_layers(model.layer2, model.layer3)
    
    criterion = nn.CrossEntropyLoss()
    
    # Training loop
    print("Training:")
    print("-" * 60)
    
    for epoch in range(EPOCHS):
        start_time = time.time()
        
        # Check if this is an evolution epoch
        is_evolution_epoch = (
            epoch >= WARMUP_EPOCHS and 
            (epoch - WARMUP_EPOCHS) % PRUNE_INTERVAL == 0
        )
        
        # Attach hooks to collect Fisher scores before pruning
        if is_evolution_epoch:
            evo_optimizer.attach_hooks()
        
        # Train one epoch
        train_loss, train_acc = train_epoch(
            model, train_loader, evo_optimizer, criterion, DEVICE
        )
        
        # Perform surgery if this is an evolution epoch
        surgery_info = ""
        if is_evolution_epoch and epoch > WARMUP_EPOCHS:
            # Prune low-importance neurons
            stats = evo_optimizer.prune_global(prune_ratio=PRUNE_RATIO)
            evo_optimizer.detach_hooks()
            evo_optimizer.reset_fisher_stats()
            surgery_info = f" | Pruned: {stats['total_pruned']}"
        elif is_evolution_epoch:
            evo_optimizer.detach_hooks()
        
        # Evaluate
        test_loss, test_acc = evaluate(model, test_loader, criterion, DEVICE)
        
        # Log progress
        elapsed = time.time() - start_time
        neurons = count_neurons(model)
        params = count_parameters(model)
        
        print(f"Epoch {epoch:2d} | "
              f"Train: {train_acc:.1f}% | "
              f"Test: {test_acc:.1f}% | "
              f"Neurons: {neurons:4d} | "
              f"Params: {params:,} | "
              f"Time: {elapsed:.1f}s{surgery_info}")
    
    print("-" * 60)
    print()
    
    # Final summary
    print("=" * 60)
    print("Training Complete!")
    print("=" * 60)
    print(f"Final test accuracy: {test_acc:.2f}%")
    print(f"Final neurons: {count_neurons(model)} (started with 778)")
    print(f"Final parameters: {count_parameters(model):,}")
    print()
    
    # Show layer shapes
    print("Final layer shapes:")
    for name, module in model.named_modules():
        if isinstance(module, LifeLinear):
            print(f"  {name}: [{module.in_features}, {module.out_features}]")


if __name__ == '__main__':
    main()
