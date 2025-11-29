import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import sys
import os
import time

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from src.core.layers import LifeLinear
from src.core.optimizer_wrapper import EvolutionaryOptimizerWrapper

# --- Configuration ---
BATCH_SIZE = 100
LR = 0.01
MOMENTUM = 0.9
EPOCHS = 15
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Evolution Schedule
WARMUP_EPOCHS = 2
PRUNE_INTERVAL = 2
PRUNE_RATIO = 0.2

class LifeMLP(nn.Module):
    def __init__(self):
        super().__init__()
        # 显式定义层以便访问
        self.flatten = nn.Flatten()
        self.layer1 = LifeLinear(784, 1000)
        self.act1 = nn.ReLU()
        self.layer2 = LifeLinear(1000, 500)
        self.act2 = nn.ReLU()
        self.layer3 = LifeLinear(500, 10)

    def forward(self, x):
        x = self.flatten(x)
        x = self.act1(self.layer1(x))
        x = self.act2(self.layer2(x))
        x = self.layer3(x)
        return x

def get_total_neurons(model):
    count = 0
    for m in model.modules():
        if isinstance(m, LifeLinear):
            count += m.out_features
    return count

def train():
    print(f"Using device: {DEVICE}")
    
    # 1. Data
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST('./data', train=False, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # 2. Model & Optimizer
    model = LifeMLP().to(DEVICE)
    print(f"Initial structure: {get_total_neurons(model)} neurons.")
    
    base_optimizer = optim.SGD(model.parameters(), lr=LR, momentum=MOMENTUM)
    evo_opt = EvolutionaryOptimizerWrapper(base_optimizer, model)
    
    # --- 关键修复：建立层级依赖 ---
    # layer1.output -> layer2.input
    # layer2.output -> layer3.input
    evo_opt.chain_layers(model.layer1, model.layer2)
    evo_opt.chain_layers(model.layer2, model.layer3)
    
    criterion = nn.CrossEntropyLoss()

    # 3. Training Loop
    for epoch in range(EPOCHS):
        model.train()
        
        is_eval_phase = (epoch > WARMUP_EPOCHS) and ((epoch - WARMUP_EPOCHS) % PRUNE_INTERVAL == 0)
        
        if is_eval_phase:
            print(f"\n[Epoch {epoch}] Evolution Phase: Collecting Fisher Info...")
            evo_opt.attach_hooks()
        else:
            evo_opt.detach_hooks()
            
        total_loss = 0
        correct = 0
        total = 0
        
        start_time = time.time()
        
        for batch_idx, (data, target) in enumerate(train_loader):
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

        # --- Surgery Phase ---
        if is_eval_phase:
            print(f"[Epoch {epoch}] Performing Surgery...")
            stats = evo_opt.prune_global(prune_ratio=PRUNE_RATIO)
            evo_opt.detach_hooks()
            evo_opt.reset_fisher_stats()
            print(f"  >> Pruned {stats.get('total_pruned', 0)} neurons. New Count: {get_total_neurons(model)}")

        avg_loss = total_loss / len(train_loader)
        acc = 100. * correct / total
        duration = time.time() - start_time
        
        print(f"Epoch {epoch}: Loss={avg_loss:.4f}, Acc={acc:.2f}%, Time={duration:.2f}s, Neurons={get_total_neurons(model)}")

        test(model, test_loader)

def test(model, test_loader):
    model.eval()
    test_loss = 0
    correct = 0
    criterion = nn.CrossEntropyLoss(reduction='sum')
    
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(DEVICE), target.to(DEVICE)
            output = model(data)
            test_loss += criterion(output, target).item()
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()

    test_loss /= len(test_loader.dataset)
    acc = 100. * correct / len(test_loader.dataset)
    print(f"  Test Set: Average loss: {test_loss:.4f}, Accuracy: {acc:.2f}%\n")

if __name__ == '__main__':
    train()
