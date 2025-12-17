"""
RCC Analysis Demo (Phase 3)
===========================

Complete training example demonstrating:
1. LifeResNet on CIFAR-10
2. Layer Coupling Analysis (RCC - FSR/BSR/IO-Corr)
3. Mitosis tracking with EDHI
4. Full monitoring integration

This is the most comprehensive example showing all LNN features working together.
"""

import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import pandas as pd

# Import from LNN package
from lnn import (
    LifeResNet,
    LifeConv2d,
    LifeLinear,
    EvolutionaryOptimizer,
    AdaptiveEvolutionScheduler,
    CheckpointManager,
    TopologyMetricsCalculator,
    GradientFlowMonitor,
    MitosisTracker,
    LayerCouplingAnalyzer,
    LNNVisualizer,
)
from lnn.utils.experiment_logger import ExperimentLogger


def get_cifar_loaders(batch_size=128):
    """Get CIFAR-10 data loaders with standard augmentation."""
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
    
    # num_workers=0 for Windows compatibility
    trainset = datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_train)
    trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=0)
    
    testset = datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)
    testloader = DataLoader(testset, batch_size=100, shuffle=False, num_workers=0)
    
    return trainloader, testloader


def validate(model, loader, device):
    """Evaluate model on validation set."""
    model.eval()
    test_loss = 0
    correct = 0
    total = 0
    criterion = nn.CrossEntropyLoss()
    
    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            test_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
    
    return test_loss / len(loader), 100. * correct / total


def main():
    # ==================== Configuration ====================
    config = {
        'epochs': 30,
        'batch_size': 128,
        'lr': 0.1,
        'momentum': 0.9,
        'weight_decay': 5e-4,
        'healing_steps': 200,
        'base_prune_rate': 0.05,
        'base_grow_rate': 0.04,
        'min_rate': 0.01,
    }
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # ==================== 1. Model Initialization ====================
    print("\n[Step 1] Initializing LifeResNet-18...")
    model = LifeResNet(num_classes=10, depth=18, base_channels=64).to(device)
    
    initial_params = sum(p.numel() for p in model.parameters())
    print(f"Initial parameters: {initial_params:,}")
    
    # ==================== 2. Optimizer & Wrapper ====================
    print("\n[Step 2] Setting up optimizer and wrapper...")
    base_optimizer = optim.SGD(
        model.parameters(), 
        lr=config['lr'], 
        momentum=config['momentum'], 
        weight_decay=config['weight_decay']
    )
    
    wrapper = EvolutionaryOptimizer(base_optimizer, model)
    model.build_chain(wrapper)  # CRITICAL: Build dependency chain
    
    # Exclude final classification layer from pruning
    if hasattr(model, 'fc') and model.fc in wrapper.life_layers:
        wrapper.life_layers.remove(model.fc)
        print("Excluded fc layer from evolution (kept as passive input sync)")
    
    # ==================== 3. Monitoring Components ====================
    print("\n[Step 3] Setting up monitoring components...")
    
    # Topology metrics
    topology_metrics = TopologyMetricsCalculator(wrapper.life_layers, enable_multiscale=True)
    
    # Gradient flow monitor
    gradient_monitor = GradientFlowMonitor(model)
    
    # RCC Analyzer - Layer coupling analysis
    rcc_analyzer = LayerCouplingAnalyzer(model)
    rcc_analyzer.register_hooks(target_types=(LifeConv2d, LifeLinear))
    
    # Mitosis tracker - DHI/EDHI monitoring
    mitosis_tracker = MitosisTracker(dhi_threshold_fail=0.4, track_duration=200)
    mitosis_tracker.register_hooks(model)
    wrapper.set_mitosis_tracker(mitosis_tracker)
    
    # ==================== 4. Scheduler & Checkpoint ====================
    print("\n[Step 4] Setting up scheduler and checkpoint manager...")
    
    scheduler = AdaptiveEvolutionScheduler(
        total_epochs=config['epochs'],
        base_prune_rate=config['base_prune_rate'],
        base_grow_rate=config['base_grow_rate'],
        min_rate=config['min_rate']
    )
    
    checkpoint_dir = "experiments/rcc_analysis_demo"
    checkpoint_manager = CheckpointManager(checkpoint_dir)
    
    # Experiment logger
    logger = ExperimentLogger("RCC_Analysis_Demo", save_dir="experiments", config=config)
    logger.set_initial_params(initial_params)
    logger.integrate_monitoring(
        gradient_monitor=gradient_monitor,
        mitosis_tracker=mitosis_tracker,
        topology_calculator=topology_metrics
    )
    
    # Visualizer
    visualizer = LNNVisualizer()
    
    # ==================== 5. Data ====================
    print("\n[Step 5] Loading data...")
    train_loader, test_loader = get_cifar_loaders(config['batch_size'])
    
    # ==================== 6. Training Loop ====================
    print("\n" + "="*60)
    print("Starting Training - RCC Analysis Demo")
    print("="*60)
    
    logger.start_experiment()
    
    global_step = 0
    steps_since_surgery = 0
    criterion = nn.CrossEntropyLoss()
    
    for epoch in range(config['epochs']):
        model.train()
        train_loss = 0
        correct = 0
        total = 0
        
        epoch_pruned = 0
        epoch_grown = 0
        current_entropy = 0.0
        
        logger.start_epoch(epoch)
        
        # Enable RCC hooks for first batch to collect stats
        rcc_analyzer.enabled = True
        
        for batch_idx, (inputs, targets) in enumerate(train_loader):
            inputs, targets = inputs.to(device), targets.to(device)
            global_step += 1
            steps_since_surgery += 1
            
            # Forward
            wrapper.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            # Backward
            loss.backward()
            
            # Update gradient monitor (first batch only)
            if batch_idx == 0:
                gradient_monitor.update(global_step)
            
            # Update weights
            wrapper.step()
            
            # Disable RCC hooks after first batch for performance
            if batch_idx == 0:
                rcc_analyzer.enabled = False
            
            # Track metrics
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
            
            # ========== Surgery Logic ==========
            is_epoch_end = (batch_idx == len(train_loader) - 1)
            is_healed = (steps_since_surgery >= config['healing_steps'])
            
            if is_epoch_end and is_healed:
                print(f"\n[Epoch {epoch}] Surgery check (Step {global_step})...")
                
                # Update multi-scale Fisher
                topology_metrics.update_multiscale_fisher()
                
                # Get dynamic rates
                current_entropy = topology_metrics.compute_fisher_entropy()
                rate_config = scheduler.get_rates(epoch, current_entropy)
                prune_rate = rate_config['prune_rate']
                grow_rate = rate_config['grow_rate']
                
                params_before = sum(p.numel() for p in model.parameters())
                
                if prune_rate > 0 or grow_rate > 0:
                    print(f"  Planned: prune_rate={prune_rate:.3f}, grow_rate={grow_rate:.3f}")
                    
                    prune_stats = wrapper.prune_global(prune_rate)
                    grow_stats = wrapper.grow_global(grow_rate)
                    
                    epoch_pruned = prune_stats.get('total_pruned', 0)
                    epoch_grown = grow_stats.get('total_grown', 0)
                    
                    if epoch_pruned + epoch_grown > 0:
                        steps_since_surgery = 0
                        params_after = sum(p.numel() for p in model.parameters())
                        
                        logger.log_surgery(
                            epoch, global_step, epoch_pruned, epoch_grown,
                            params_before, params_after
                        )
                        
                        print(f"  Surgery complete. Entering {config['healing_steps']}-step healing.")
                    else:
                        print(f"  No actual changes (hard cap or protection).")
                else:
                    print(f"  Scheduler suggests silence (rate=0).")
                
                print(f"  Pruned: {epoch_pruned} | Grown: {epoch_grown}")
                
                # RCC report every 5 epochs
                if epoch % 5 == 0:
                    print("\n--- RCC Analysis Report ---")
                    rcc_analyzer.print_report()
                    
            elif is_epoch_end and not is_healed:
                print(f"\n[Epoch {epoch}] Skipping surgery: in healing phase ({steps_since_surgery}/{config['healing_steps']})")
        
        # ========== Validation ==========
        val_loss, val_acc = validate(model, test_loader, device)
        total_params = sum(p.numel() for p in model.parameters())
        train_acc = 100. * correct / total
        
        # ========== EDHI Update ==========
        if len(mitosis_tracker.pairs) > 0:
            mitosis_tracker.enable_caching()
            sample_inputs, _ = next(iter(test_loader))
            with torch.no_grad():
                model(sample_inputs.to(device))
            mitosis_tracker.update(model, wrapper.life_layers, layer_evaluators=wrapper.evaluators)
            mitosis_tracker.disable_caching()
            
            if epoch % 5 == 0:
                print("\n--- Mitosis Tracker Report ---")
                mitosis_tracker.print_report()
        
        # ========== Compute THS ==========
        min_grad = gradient_monitor.get_min_gradient_flow()
        ths = topology_metrics.compute_topology_health_score(min_grad)
        
        # ========== Logging ==========
        logger.end_epoch(
            epoch=epoch,
            train_loss=train_loss / len(train_loader),
            train_acc=train_acc,
            val_loss=val_loss,
            val_acc=val_acc,
            params=total_params,
            phase=scheduler.get_rates(epoch, current_entropy)['phase'],
            fisher_entropy=current_entropy,
            ths=ths,
            epoch_pruned=epoch_pruned,
            epoch_grown=epoch_grown
        )
        
        print(f"Epoch {epoch}/{config['epochs']-1} | "
              f"Train: Loss={train_loss/len(train_loader):.4f}, Acc={train_acc:.2f}% | "
              f"Val: Loss={val_loss:.4f}, Acc={val_acc:.2f}% | "
              f"Params: {total_params:,} | THS: {ths:.3f}")
        
        # ========== Checkpoint ==========
        checkpoint_manager.save_checkpoint(epoch, model, wrapper.optimizer, {
            'val_acc': val_acc,
            'param_efficiency': 1.0 / (total_params + 1e-5),
            'ths': ths,
            'total_params': total_params,
            'fisher_entropy': current_entropy
        })
    
    # ==================== Training Complete ====================
    print("\n" + "="*60)
    print("Training Complete!")
    print("="*60)
    
    # Final RCC report
    print("\n--- Final RCC Analysis ---")
    rcc_analyzer.print_report()
    
    # Remove hooks
    rcc_analyzer.remove_hooks()
    mitosis_tracker.remove_hooks()
    
    # Save experiment report
    logger.save_final_report()
    
    # Generate visualizations
    log_file = str(logger.training_log_path)
    try:
        visualizer.plot_triple_metrics(log_file, save_path=os.path.join(checkpoint_dir, 'triple_metrics.png'))
        visualizer.plot_parameter_evolution(log_file, save_path=os.path.join(checkpoint_dir, 'param_evolution.png'))
        print(f"\nVisualizations saved to {checkpoint_dir}/")
    except Exception as e:
        print(f"Warning: Could not generate plots: {e}")
    
    # Select best checkpoint
    best = checkpoint_manager.select_best_checkpoint('composite', top_k=1)
    if best:
        print(f"\nBest checkpoint: Epoch {best[0]['epoch']}, Score: {best[0].get('composite_score', 'N/A')}")


if __name__ == '__main__':
    main()
