"""
MNIST with Growth Example
=========================

Demonstrates both pruning AND growth (mitosis) during training.

This example shows:
1. Periodic pruning to remove unimportant neurons
2. Periodic growth to add new neurons via mitosis
3. Adaptive balance between pruning and growth

Usage:
    python mnist_with_growth.py
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import time

from lnn import LifeLinear, EvolutionaryOptimizer


# ============ Configuration ============
BATCH_SIZE = 128
LEARNING_RATE = 0.01
EPOCHS = 20
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Evolution schedule
WARMUP_EPOCHS = 3
EVOLUTION_INTERVAL = 2
PRUNE_RATIO = 0.10
GROW_RATIO = 0.05
MAX_NEURONS = 800


class SparseMLP(nn.Module):
    """MLP with dynamic sparsity."""
    
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.layer1 = LifeLinear(784, 400)
        self.act1 = nn.ReLU()
        self.layer2 = LifeLinear(400, 200)
        self.act2 = nn.ReLU()
        self.layer3 = LifeLinear(200, 10)
    
    def forward(self, x):
        x = self.flatten(x)
        x = self.act1(self.layer1(x))
        x = self.act2(self.layer2(x))
        return self.layer3(x)


def count_neurons(model):
    return sum(m.out_features for m in model.modules() if isinstance(m, LifeLinear))


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss, correct, total = 0, 0, 0
    
    for data, target in loader:
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        correct += output.argmax(1).eq(target).sum().item()
        total += target.size(0)
    
    return total_loss / len(loader), 100. * correct / total


def evaluate(model, loader, device):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for data, target in loader:
            data, target = data.to(device), target.to(device)
            correct += model(data).argmax(1).eq(target).sum().item()
            total += target.size(0)
    return 100. * correct / total


def main():
    print("=" * 60)
    print("LNN MNIST Example - Pruning + Growth")
    print("=" * 60)
    print(f"Device: {DEVICE}\n")
    
    # Data
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    train_loader = DataLoader(
        datasets.MNIST('./data', train=True, download=True, transform=transform),
        batch_size=BATCH_SIZE, shuffle=True
    )
    test_loader = DataLoader(
        datasets.MNIST('./data', train=False, transform=transform),
        batch_size=BATCH_SIZE
    )
    
    # Model
    model = SparseMLP().to(DEVICE)
    initial_neurons = count_neurons(model)
    print(f"Initial: {initial_neurons} neurons, {count_params(model):,} params\n")
    
    # Optimizer
    base_optimizer = optim.SGD(model.parameters(), lr=LEARNING_RATE, momentum=0.9)
    evo = EvolutionaryOptimizer(base_optimizer, model)
    evo.chain_layers(model.layer1, model.layer2)
    evo.chain_layers(model.layer2, model.layer3)
    
    criterion = nn.CrossEntropyLoss()
    
    print("Training with Pruning + Growth:")
    print("-" * 60)
    
    for epoch in range(EPOCHS):
        start = time.time()
        
        # Check evolution
        is_evo_epoch = epoch >= WARMUP_EPOCHS and (epoch - WARMUP_EPOCHS) % EVOLUTION_INTERVAL == 0
        
        if is_evo_epoch:
            evo.attach_hooks()
        
        train_loss, train_acc = train_epoch(model, train_loader, evo, criterion, DEVICE)
        
        # Surgery
        surgery_info = ""
        if is_evo_epoch and epoch > WARMUP_EPOCHS:
            # First prune
            prune_stats = evo.prune_global(prune_ratio=PRUNE_RATIO)
            
            # Then grow (if below cap)
            grow_stats = evo.grow_global(grow_ratio=GROW_RATIO, max_neurons=MAX_NEURONS)
            
            evo.reset_fisher_stats()
            surgery_info = f" | P:-{prune_stats['total_pruned']} G:+{grow_stats['total_grown']}"
        
        if is_evo_epoch:
            evo.detach_hooks()
        
        test_acc = evaluate(model, test_loader, DEVICE)
        elapsed = time.time() - start
        neurons = count_neurons(model)
        
        print(f"Epoch {epoch:2d} | Train: {train_acc:.1f}% | Test: {test_acc:.1f}% | "
              f"Neurons: {neurons:4d} | Time: {elapsed:.1f}s{surgery_info}")
    
    print("-" * 60)
    print(f"\nFinal: {count_neurons(model)} neurons, {count_params(model):,} params")
    print(f"Test accuracy: {test_acc:.2f}%")
    
    # Layer shapes
    print("\nFinal layer shapes:")
    for name, m in model.named_modules():
        if isinstance(m, LifeLinear):
            print(f"  {name}: [{m.in_features}, {m.out_features}]")


if __name__ == '__main__':
    main()
