import os
import sys
import time
import csv
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

# Add project root to path
sys.path.append(os.path.join(os.path.dirname(__file__), '../../'))

from src.models.life_resnet import LifeResNet
from src.core.optimizer_wrapper import EvolutionaryOptimizerWrapper

# --- Configuration ---
CONFIG = {
    'epochs': 5,
    'batch_size': 64,
    'lr': 0.01,
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    'depth': 18,
    
    # Evolution Schedule (Modified to prevent explosion)
    'warmup_epochs': 1,
    'surgery_interval_steps': 100, # Increase interval (slower evolution)
    'prune_rate': 0.15,           # Increase prune rate (more aggressive cleanup)
    'grow_rate': 0.05,            # Decrease grow rate (conservative growth)
    'max_neurons': 1024,          # Global Hard Cap per layer
    'cooldown_epochs': 1
}

def get_cifar_loaders(batch_size):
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

    data_root = os.path.join(os.path.dirname(__file__), '../../dataset')
    
    trainset = datasets.CIFAR10(root=data_root, train=True, download=True, transform=transform_train)
    trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=0)

    testset = datasets.CIFAR10(root=data_root, train=False, download=True, transform=transform_test)
    testloader = DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=0)

    return trainloader, testloader

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def train_one_epoch(epoch, model, evo_wrapper, trainloader, criterion, optimizer, config, csv_writer):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(trainloader, desc=f"Epoch {epoch}")
    
    for i, (inputs, labels) in enumerate(pbar):
        inputs, labels = inputs.to(config['device']), labels.to(config['device'])
        
        # Lifecycle Control
        is_warmup = epoch < config['warmup_epochs']
        is_cooldown = epoch >= (config['epochs'] - config['cooldown_epochs'])
        is_surgery_time = (not is_warmup) and (not is_cooldown) and (i % config['surgery_interval_steps'] == 0) and (i > 0)
        
        # Forward & Backward
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward() 
        optimizer.step() 
        
        # Surgery
        pruned_count = 0
        grown_count = 0
        if is_surgery_time:
            # 1. Prune (Aggressive)
            prune_stats = evo_wrapper.prune_global(prune_ratio=config['prune_rate'])
            pruned_count = prune_stats.get('total_pruned', 0)
            
            # 2. Grow (Conservative & Capped)
            grow_stats = evo_wrapper.grow_global(grow_ratio=config['grow_rate'], max_neurons=config['max_neurons'])
            grown_count = grow_stats.get('total_grown', 0)
            
            if pruned_count > 0 or grown_count > 0:
                tqdm.write(f"[Surgery] Step {i}: Pruned {pruned_count}, Grown {grown_count}. Params: {count_parameters(model)}")

        # Stats
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        pbar.set_postfix({
            'Loss': f"{running_loss/(i+1):.3f}",
            'Acc': f"{100.*correct/total:.2f}%",
            'Params': f"{count_parameters(model)}"
        })
        
        if is_surgery_time or i % 50 == 0:
            csv_writer.writerow([
                epoch, i, loss.item(), count_parameters(model), pruned_count, grown_count
            ])

    return running_loss / len(trainloader), 100. * correct / total

def evaluate(model, testloader, device):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in testloader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    return 100. * correct / total

def main():
    log_file = open('resnet_evolution_log.csv', 'w', newline='')
    writer = csv.writer(log_file)
    writer.writerow(['Epoch', 'Step', 'Loss', 'Params', 'Pruned', 'Grown'])
    
    trainloader, testloader = get_cifar_loaders(CONFIG['batch_size'])
    
    print(f"Initializing LifeResNet-{CONFIG['depth']}...")
    model = LifeResNet(num_classes=10, in_channels=3, depth=CONFIG['depth']).to(CONFIG['device'])
    print(f"Initial Parameters: {count_parameters(model)}")
    
    # Using SGD as standard for ResNet
    optimizer = optim.SGD(model.parameters(), lr=CONFIG['lr'], momentum=0.9, weight_decay=5e-4)
    criterion = nn.CrossEntropyLoss()
    
    evo_wrapper = EvolutionaryOptimizerWrapper(optimizer, model)
    
    # CRITICAL: Build the dependency chain for ResNet
    model.build_chain(evo_wrapper)
    
    print("Starting Training...")
    
    for epoch in range(CONFIG['epochs']):
        train_loss, train_acc = train_one_epoch(epoch, model, evo_wrapper, trainloader, criterion, optimizer, CONFIG, writer)
        test_acc = evaluate(model, testloader, CONFIG['device'])
        
        print(f"Epoch {epoch} | Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | Test Acc: {test_acc:.2f}%")
        
    log_file.close()
    print("Done.")

if __name__ == '__main__':
    main()
