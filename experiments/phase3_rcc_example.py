import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import time
import pandas as pd

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.core.life_conv import LifeConv2d
from src.core.life_linear import LifeLinear
from src.models.life_resnet import LifeResNet
from src.models.life_resnet_block import LifeResNetBlock
from src.core.optimizer_wrapper import EvolutionaryOptimizerWrapper
from src.monitoring.topology_metrics import TopologyMetricsCalculator
from src.monitoring.gradient_flow import GradientFlowMonitor
from src.monitoring.mitosis_tracker import MitosisTracker
from src.monitoring.rcc_analyzer import LayerCouplingAnalyzer
from src.schedulers.evolution_scheduler import AdaptiveEvolutionScheduler
from src.schedulers.checkpoint_manager import CheckpointManager
from src.utils.fisher import compute_fisher_score_for_model
from src.analysis.visualization import LNNVisualizer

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
    
    # Set num_workers=0 to avoid Windows multiprocessing issues
    trainset = datasets.CIFAR10(root='./dataset', train=True, download=True, transform=transform_train)
    trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=0)
    
    testset = datasets.CIFAR10(root='./dataset', train=False, download=True, transform=transform_test)
    testloader = DataLoader(testset, batch_size=100, shuffle=False, num_workers=0)
    
    return trainloader, testloader

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 1. Initialize LifeResNet
    print("初始化 LifeResNet...")
    model = LifeResNet(num_classes=10, depth=18, base_channels=64).to(device)
    
    # 2. Setup Optimizer and Wrapper
    base_optimizer = optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
    wrapper = EvolutionaryOptimizerWrapper(base_optimizer, model)
    model.build_chain(wrapper) # IMPORTANT: Build dependency chain
    
    # Exclude Final Classification Layer from Pruning
    if hasattr(model, 'fc'):
        if model.fc in wrapper.life_layers:
            wrapper.life_layers.remove(model.fc)
            print("已将分类层 LifeLinear() 从主动进化列表中移除 (保留被动输入调整)")
    
    # 3. Setup Monitoring & Scheduling
    topology_metrics = TopologyMetricsCalculator(wrapper.life_layers)
    gradient_monitor = GradientFlowMonitor(model)
    # Phase 3: Add RCC Analyzer
    rcc_analyzer = LayerCouplingAnalyzer(model)
    rcc_analyzer.register_hooks(target_types=(LifeResNetBlock, LifeConv2d, LifeLinear))

    # Data Loaders
    train_loader, test_loader = get_cifar_loaders()
    
    # Training Loop
    epochs = 30
    global_step = 0
    
    scheduler = AdaptiveEvolutionScheduler(
        total_epochs=epochs, 
        base_prune_rate=0.05, 
        base_grow_rate=0.04,  # 略低于剪枝率，促进模型轻量化
        min_rate=0.01         # 显式设置最低率，启用余弦退火 (0.05 -> 0.01)
    )
    
    # Checkpoint Manager
    checkpoint_dir = "experiments/phase3_rcc_test"
    checkpoint_manager = CheckpointManager(checkpoint_dir)
    
    # Visualizer
    visualizer = LNNVisualizer()

    # Initialize history
    history = {
        'Epoch': [],
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': [],
        'params': [],
        'ths': [],
        'fisher_entropy': [],
        'pruned': [],
        'grown': []
    }
    
    print("\n" + "="*60)
    print("开始训练 - Phase 3 RCC 层间耦合分析验证")
    print("="*60)

    for epoch in range(epochs):
        model.train()
        train_loss = 0
        correct = 0
        total = 0
        
        # Initialize stats for this epoch
        prune_stats = {'total_pruned': 0}
        grow_stats = {'total_grown': 0}
        current_entropy = 0.0

        # --- RCC Analysis (Sample once per epoch) ---
        # Enable hooks for one batch to collect stats
        rcc_analyzer.enabled = True
        
        for batch_idx, (inputs, targets) in enumerate(train_loader):
            inputs, targets = inputs.to(device), targets.to(device)
            global_step += 1
            
            # Forward
            wrapper.zero_grad()
            outputs = model(inputs)
            loss = nn.CrossEntropyLoss()(outputs, targets)
            
            # Backward
            loss.backward()
            
            # Update Gradient Monitor
            if batch_idx == 0:
                gradient_monitor.update(global_step)
            
            # Update Weights
            wrapper.step()
            
            # Disable RCC hooks after first batch to save performance
            if batch_idx == 0:
                rcc_analyzer.enabled = False
            
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
            
            # --- Surgery Logic ---
            should_surgery = True # Simplify: Try surgery every epoch based on scheduler
            
            if should_surgery and batch_idx == len(train_loader) - 1: # Perform surgery at end of epoch
                print(f"\n[Epoch {epoch}] 执行手术 ({scheduler.current_phase})")
                
                # 1. Compute Fisher Scores
                # fisher_scores = compute_fisher_score_for_model(model, inputs, targets, nn.CrossEntropyLoss())
                topology_metrics.update_multiscale_fisher()
                
                # 2. Get Dynamic Rates
                current_entropy = topology_metrics.compute_fisher_entropy()
                config = scheduler.get_rates(epoch, current_entropy)
                prune_rate = config['prune_rate']
                grow_rate = config['grow_rate']
                
                # 3. Execute Surgery
                prune_stats = wrapper.prune_global(prune_rate)
                grow_stats = wrapper.grow_global(grow_rate)
                
                # 4. Log
                print(f"  剪枝: {prune_stats.get('total_pruned', 0)} | 生长: {grow_stats.get('total_grown', 0)}")
                
                # 5. RCC Report (Analysis of coupling)
                if epoch % 5 == 0:
                   rcc_analyzer.print_report()

        # Validation
        val_loss, val_acc = validate(model, test_loader, device)
        total_params = sum(p.numel() for p in model.parameters())
        
        print(f"Epoch {epoch}/{epochs-1} Train: Loss={train_loss/len(train_loader):.4f}, Acc={100.*correct/total:.2f}% Val: Loss={val_loss:.4f}, Acc={val_acc:.2f}% Params: {total_params:,}")
        
        # Checkpointing
        ths = topology_metrics.compute_topology_health_score(gradient_monitor.get_min_gradient_flow())
        checkpoint_manager.save_checkpoint(epoch, model, wrapper.optimizer, {
            'val_acc': val_acc,
            'param_efficiency': 1.0 / (total_params + 1e-5),
            'ths': ths,
            'train_loss': train_loss/len(train_loader),
            'train_acc': 100.*correct/total,
            'val_loss': val_loss,
            'total_params': total_params,
            'fisher_entropy': current_entropy
        })
        
        # Visualization Data (Accumulate in history)
        history['Epoch'].append(epoch)
        history['train_loss'].append(train_loss/len(train_loader))
        history['train_acc'].append(100.*correct/total)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['params'].append(total_params)
        history['ths'].append(ths)
        history['fisher_entropy'].append(current_entropy)
        history['pruned'].append(prune_stats['total_pruned'])
        history['grown'].append(grow_stats['total_grown'])

    print("\n训练完成!")
    rcc_analyzer.print_report()
    
    # Save Log
    log_file = os.path.join(checkpoint_dir, 'training_log.csv')
    pd.DataFrame(history).to_csv(log_file, index=False)
    
    # Generate Final Plots
    visualizer.plot_triple_metrics(log_file, save_path=os.path.join(checkpoint_dir, 'triple_metrics.png'))
    visualizer.plot_parameter_evolution(log_file, save_path=os.path.join(checkpoint_dir, 'param_evolution.png'))
    # visualizer.plot_topology_health_dashboard(log_file, save_path=os.path.join(checkpoint_dir, 'dashboard.png'))

def validate(model, loader, device):
    model.eval()
    test_loss = 0
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = nn.CrossEntropyLoss()(outputs, targets)
            test_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
    return test_loss/len(loader), 100.*correct/total

if __name__ == '__main__':
    main()

