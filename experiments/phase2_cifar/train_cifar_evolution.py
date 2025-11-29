import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import sys
import os
import time
import csv

# Add project root
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from src.core.layers import LifeLinear
from src.core.optimizer_wrapper import EvolutionaryOptimizerWrapper

# --- Configuration for CIFAR-10 ---
BATCH_SIZE = 128
LR = 0.01 # Start with smaller LR for stability
MOMENTUM = 0.9
EPOCHS = 40 # Longer training
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Evolution Schedule (SET-like)
WARMUP_EPOCHS = 5
EVO_INTERVAL = 2
PRUNE_RATIO = 0.2
GROWTH_RATIO = 0.2 # Maintain roughly same size, just shift topology
MAX_NEURONS_LIMIT = 3000 # Prevent explosion

class LifeCIFARNet(nn.Module):
    def __init__(self):
        super().__init__()
        # Simple MLP for CIFAR is hard, but good for testing topology evolution
        # 3072 (32*32*3) -> 2048 -> 1024 -> 512 -> 10
        self.flatten = nn.Flatten()
        self.layer1 = LifeLinear(3072, 2048)
        self.act1 = nn.ReLU()
        self.layer2 = LifeLinear(2048, 1024)
        self.act2 = nn.ReLU()
        self.layer3 = LifeLinear(1024, 512)
        self.act3 = nn.ReLU()
        self.layer4 = LifeLinear(512, 10)

    def forward(self, x):
        x = self.flatten(x)
        x = self.act1(self.layer1(x))
        x = self.act2(self.layer2(x))
        x = self.act3(self.layer3(x))
        x = self.layer4(x)
        return x

def get_total_neurons(model):
    count = 0
    for m in model.modules():
        if isinstance(m, LifeLinear):
            count += m.out_features
    return count

def train():
    print(f"Starting CIFAR-10 Evolution on {DEVICE}")
    
    # 1. Data (Augmentation is crucial for CIFAR)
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

    train_dataset = datasets.CIFAR10('./dataset', train=True, download=True, transform=transform_train)
    test_dataset = datasets.CIFAR10('./dataset', train=False, download=True, transform=transform_test)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    # 2. Model
    model = LifeCIFARNet().to(DEVICE)
    base_optimizer = optim.SGD(model.parameters(), lr=LR, momentum=MOMENTUM, weight_decay=5e-4)
    evo_opt = EvolutionaryOptimizerWrapper(base_optimizer, model)
    
    # Chain layers for cascade pruning
    evo_opt.chain_layers(model.layer1, model.layer2)
    evo_opt.chain_layers(model.layer2, model.layer3)
    evo_opt.chain_layers(model.layer3, model.layer4)
    
    criterion = nn.CrossEntropyLoss()
    scheduler = optim.lr_scheduler.CosineAnnealingLR(base_optimizer, T_max=EPOCHS)

    # Logging
    log_file = open('experiments/phase2_cifar/cifar_evolution_log.csv', 'w', newline='')
    writer = csv.writer(log_file)
    writer.writerow(['Epoch', 'Loss', 'Accuracy', 'TotalNeurons', 'Pruned', 'Grown', 'Time'])

    # 3. Loop
    for epoch in range(EPOCHS):
        model.train()
        start_time = time.time()
        
        # Evolution Phase logic
        is_evo_phase = (epoch > WARMUP_EPOCHS) and ((epoch - WARMUP_EPOCHS) % EVO_INTERVAL == 0)
        
        if is_evo_phase:
            print(f"\n[Epoch {epoch}] Collecting Fisher Info...")
            evo_opt.attach_hooks()
        else:
            evo_opt.detach_hooks()

        total_loss = 0
        correct = 0
        total = 0
        
        for data, target in train_loader:
            data, target = data.to(DEVICE), target.to(DEVICE)
            
            evo_opt.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            evo_opt.step()
            
            total_loss += loss.item()
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()
            total += target.size(0)
            
        scheduler.step()

        # --- Surgery: Prune AND Grow ---
        pruned_count = 0
        grown_count = 0
        
        if is_evo_phase:
            print(f"[Epoch {epoch}] Performing Evolution Surgery...")
            
            # 1. Prune Weak
            p_stats = evo_opt.prune_global(prune_ratio=PRUNE_RATIO)
            pruned_count = p_stats.get('total_pruned', 0)
            
            # 2. Grow Strong (or Exploration)
            # For v1, let's just maintain size or grow slightly
            # We grow roughly the same amount we pruned to test "Plasticity"
            # Or a fixed ratio
            g_stats = evo_opt.grow_global(grow_ratio=GROWTH_RATIO, max_neurons=MAX_NEURONS_LIMIT)
            grown_count = g_stats.get('total_grown', 0)
            
            evo_opt.detach_hooks()
            evo_opt.reset_fisher_stats()
            print(f"  >> Pruned: {pruned_count}, Grown: {grown_count}. Net Change: {grown_count - pruned_count}")

        # Stats
        avg_loss = total_loss / len(train_loader)
        acc = 100. * correct / total
        duration = time.time() - start_time
        current_neurons = get_total_neurons(model)
        
        print(f"Epoch {epoch}: Loss={avg_loss:.4f}, Acc={acc:.2f}%, Neurons={current_neurons}")
        writer.writerow([epoch, avg_loss, acc, current_neurons, pruned_count, grown_count, duration])
        log_file.flush()
        
        if epoch % 2 == 0:
            test(model, test_loader)

def test(model, test_loader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(DEVICE), target.to(DEVICE)
            output = model(data)
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()
            total += target.size(0)
    acc = 100. * correct / total
    print(f"  Test Acc: {acc:.2f}%")

if __name__ == '__main__':
    train()
