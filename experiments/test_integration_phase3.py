import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import shutil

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

def get_dummy_loaders(batch_size=16):
    # Create dummy data (3 channels, 32x32 images)
    # 100 samples for training, 20 for testing
    train_x = torch.randn(100, 3, 32, 32)
    train_y = torch.randint(0, 10, (100,))
    
    test_x = torch.randn(20, 3, 32, 32)
    test_y = torch.randint(0, 10, (20,))
    
    trainset = TensorDataset(train_x, train_y)
    testset = TensorDataset(test_x, test_y)
    
    trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True)
    testloader = DataLoader(testset, batch_size=batch_size, shuffle=False)
    
    return trainloader, testloader

def main():
    print("\n" + "="*60)
    print("TEST: Phase 3 Integration (EDHI + Healing + Adam Fix)")
    print("="*60)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Clean up previous test results
    test_dir = "experiments/test_integration_result"
    if os.path.exists(test_dir):
        shutil.rmtree(test_dir)
    os.makedirs(test_dir)
    
    # 1. Initialize LifeResNet (Smaller version for speed)
    print("Initializing LifeResNet18...")
    model = LifeResNet(num_classes=10, depth=18, base_channels=16).to(device) # Reduced channels
    
    # 2. Setup Optimizer and Wrapper
    base_optimizer = optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
    wrapper = EvolutionaryOptimizerWrapper(base_optimizer, model)
    model.build_chain(wrapper)
    
    # Exclude FC
    if hasattr(model, 'fc') and model.fc in wrapper.life_layers:
        wrapper.life_layers.remove(model.fc)

    # 3. Setup Monitoring
    topology_metrics = TopologyMetricsCalculator(wrapper.life_layers)
    gradient_monitor = GradientFlowMonitor(model)
    rcc_analyzer = LayerCouplingAnalyzer(model)
    rcc_analyzer.register_hooks(target_types=(LifeResNetBlock, LifeConv2d, LifeLinear))
    
    mitosis_tracker = MitosisTracker(track_duration=50) # Short tracking
    mitosis_tracker.register_hooks(model)
    wrapper.set_mitosis_tracker(mitosis_tracker)

    # Data Loaders
    train_loader, test_loader = get_dummy_loaders()
    
    # 4. Scheduler Setup
    # Force surgery every epoch for testing
    epochs = 5
    global_step = 0
    steps_since_last_surgery = 1000 # Start fully healed
    HEALING_STEPS = 5 # Very short healing for test
    
    scheduler = AdaptiveEvolutionScheduler(
        total_epochs=epochs, 
        base_prune_rate=0.1, 
        base_grow_rate=0.1
    )
    
    print("\nStarting Training Loop...")
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        
        # Initialize stats
        prune_stats = {'total_pruned': 0}
        grow_stats = {'total_grown': 0}
        
        for batch_idx, (inputs, targets) in enumerate(train_loader):
            inputs, targets = inputs.to(device), targets.to(device)
            global_step += 1
            steps_since_last_surgery += 1
            
            wrapper.zero_grad()
            outputs = model(inputs)
            loss = nn.CrossEntropyLoss()(outputs, targets)
            loss.backward()
            wrapper.step()
            
            train_loss += loss.item()
            
            # --- Surgery Logic ---
            is_epoch_end = (batch_idx == len(train_loader) - 1)
            is_healed = (steps_since_last_surgery >= HEALING_STEPS)
            
            if is_epoch_end and is_healed:
                print(f"\n[Epoch {epoch}] Surgery Check (Step {global_step})")
                
                topology_metrics.update_multiscale_fisher()
                current_entropy = topology_metrics.compute_fisher_entropy()
                config = scheduler.get_rates(epoch, current_entropy)
                
                # Force action for test
                prune_rate = 0.1
                grow_rate = 0.1
                
                print(f"  > Executing Surgery (P={prune_rate}, G={grow_rate})...")
                prune_stats = wrapper.prune_global(prune_rate)
                grow_stats = wrapper.grow_global(grow_rate)
                
                total_changed = prune_stats.get('total_pruned', 0) + grow_stats.get('total_grown', 0)
                
                if total_changed > 0:
                    steps_since_last_surgery = 0
                    print(f"  > Surgery Done. Changed {total_changed} neurons.")
                    print(f"  > Entering Healing Phase ({HEALING_STEPS} steps).")
                else:
                    print("  > No changes (Cap reached?).")

        # Validation & EDHI Check
        print(f"Epoch {epoch} Loss: {train_loss/len(train_loader):.4f}")
        
        if len(mitosis_tracker.pairs) > 0:
            print("  > Updating EDHI...")
            mitosis_tracker.enable_caching()
            inputs, _ = next(iter(test_loader))
            inputs = inputs.to(device)
            with torch.no_grad():
                model(inputs)
            mitosis_tracker.update(model, wrapper.life_layers, layer_evaluators=wrapper.evaluators)
            mitosis_tracker.disable_caching()
            mitosis_tracker.print_report()
            
    print("\nTest Completed Successfully.")

if __name__ == '__main__':
    main()

