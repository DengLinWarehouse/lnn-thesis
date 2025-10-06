#!/usr/bin/env python3
"""
Life Neural Network Layer Death Function Test Script
Specifically designed to verify that layer deletion functionality works correctly
"""

import torch
import torch.nn as nn
from life_NN.models.layers.life_linear import LifeLinear
from life_NN.models.layers.life_sequential import LifeSequential
from life_NN.utils.surgery.enhanced_depth_adjustment.depth_coordinator.adjustment_executor.adjustment_executor import AdjustmentExecutor
from life_NN.utils.surgery.enhanced_depth_adjustment.depth_coordinator.enhanced_coordinator import EnhancedDepthCoordinator

def create_test_network():
    """Create a simple test network"""
    # Create multi-layer network with some layers having low health
    layers = [
        LifeLinear(10, 8, life_init=0.5, death_threshold=1.5),  # Low life, easy to die
        nn.ReLU(),
        LifeLinear(8, 6, life_init=2.0, death_threshold=2.0),   # Normal life
        nn.ReLU(),
        LifeLinear(6, 4, life_init=0.3, death_threshold=1.2),   # Very low life, easiest to die
        nn.ReLU(),
        LifeLinear(4, 2, life_init=1.8, death_threshold=2.0),   # Normal life
    ]
    
    network = LifeSequential(layers)
    return network

def simulate_unhealthy_layers(network):
    """Simulate unhealthy layer states"""
    life_layers = [layer for layer in network.modules() if isinstance(layer, LifeLinear)]
    
    for i, layer in enumerate(life_layers):
        # Simulate life decay
        if hasattr(layer, 'life'):
            # Make certain layers very unhealthy
            if i in [0, 2]:  # Layer 0 and 2 become unhealthy
                layer.life.fill_(0.1)  # Extremely low life
            elif i == 1:
                layer.life.fill_(0.8)  # Medium life
            else:
                layer.life.fill_(1.5)  # Relatively healthy
        
        # Simulate survival rate decline
        if hasattr(layer, 'alive_mask'):
            if i in [0, 2]:  # Layer 0 and 2 have very low survival rate
                alive_count = int(layer.alive_mask.numel() * 0.05)  # Only 5% survive
                layer.alive_mask.fill_(False)
                layer.alive_mask.view(-1)[:alive_count] = True
            elif i == 1:
                alive_count = int(layer.alive_mask.numel() * 0.3)  # 30% survive
                layer.alive_mask.fill_(False)
                layer.alive_mask.view(-1)[:alive_count] = True
        
        # Simulate gradient issues
        if hasattr(layer, 'weight'):
            layer.weight.grad = torch.randn_like(layer.weight) * (0.001 if i in [0, 2] else 0.1)

def test_layer_death():
    """Test layer death functionality"""
    print("=" * 60)
    print("Life Neural Network Layer Death Function Test")
    print("=" * 60)
    
    # Create test network
    network = create_test_network()
    print(f"Initial network depth: {len(list(network.children()))} layers")
    print(f"Initial LifeLinear layers: {len([l for l in network.modules() if isinstance(l, LifeLinear)])}")
    
    # Show initial network structure
    print("\nInitial network structure:")
    for i, (name, layer) in enumerate(network.named_children()):
        print(f"  {i}: {name} -> {type(layer).__name__}")
    
    # Simulate unhealthy states
    print("\nSimulating layer health decline...")
    simulate_unhealthy_layers(network)
    
    # Create enhanced depth coordinator
    coordinator = EnhancedDepthCoordinator(
        network=network,
        task_info={'task_type': 'classification', 'num_classes': 2},
        use_improved_executor=True
    )
    
    # Simulate training step and performance analysis
    print("\nExecuting health assessment...")
    layer_health = coordinator._evaluate_layers_health()
    
    print("\nLayer health report:")
    for layer_id, health in layer_health.items():
        print(f"  Layer {layer_id}: "
              f"overall={health.get('overall_health', 0):.3f}, "
              f"activity={health.get('activity_health', 0):.3f}, "
              f"stability={health.get('stability_health', 0):.3f}")
    
    # Simulate performance analysis
    performance_analysis = {
        'trend_analysis': {
            'accuracy': {'direction': 'declining', 'magnitude': 0.15}
        },
        'improvement_analysis': {
            'improvement': -0.12  # Performance decline 12%
        }
    }
    
    # Check if adjustment is needed
    print("\nChecking if layer adjustment is needed...")
    need_adjustment, reasons = coordinator._check_adjustment_necessity(
        performance_analysis, layer_health
    )
    
    print(f"Need adjustment: {need_adjustment}")
    print(f"Adjustment reasons: {reasons}")
    
    if need_adjustment:
        # Execute layer adjustment (including possible deletion)
        print("\nExecuting layer adjustment...")
        adjustment_result = coordinator.adjustment_executor.execute_layer_adjustment(
            reasons, layer_health
        )
        
        print(f"Adjustment result: {adjustment_result}")
        
        # Show post-adjustment network structure
        print(f"\nPost-adjustment network depth: {len(list(network.children()))} layers")
        print(f"Post-adjustment LifeLinear layers: {len([l for l in network.modules() if isinstance(l, LifeLinear)])}")
        
        print("\nPost-adjustment network structure:")
        for i, (name, layer) in enumerate(network.named_children()):
            print(f"  {i}: {name} -> {type(layer).__name__}")
    
    print("\nLayer death function test completed!")

if __name__ == "__main__":
    test_layer_death()
