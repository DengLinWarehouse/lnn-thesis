import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np
import sys
import os

# Ensure src is in path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.core.life_linear import LifeLinear
from src.core.optimizer_wrapper import EvolutionaryOptimizerWrapper

def test_adam_variance_stability():
    print("\n" + "="*60)
    print("TEST: Adam Variance Stability Check (The Variance Trap Fix)")
    print("="*60)

    # 1. Setup Environment
    torch.manual_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # 2. Create a simple model: Input -> LifeLinear -> ReLU -> Output
    # Using a small size to easily inspect values
    in_features = 10
    out_features = 5 # Start small
    target_out = 1   # Regression target
    
    layer = LifeLinear(in_features, out_features).to(device)
    
    # Initialize with non-zero weights to ensure gradients flow
    nn.init.xavier_normal_(layer.weight)
    
    # 3. Setup Adam Optimizer
    # Using standard Adam parameters
    lr = 0.01
    optimizer = optim.Adam(layer.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8)
    wrapper = EvolutionaryOptimizerWrapper(optimizer, layer) # Wrapping is conceptual here, we call methods on layer directly but need wrapper for global context if needed. 
    # Actually LifeLinear methods need 'optimizer', wrapper is higher level.
    # We will call layer.grow_out_dim(optimizer, ...) directly.

    # 4. Training Loop - Phase 1: Burn-in
    print("\n[Phase 1] Burn-in (100 steps) to accumulate Adam variance...")
    
    inputs = torch.randn(32, in_features, device=device)
    targets = torch.randn(32, target_out, device=device)
    
    # We need a second fixed layer to map LifeLinear output to target, or just sum it up
    # Let's just sum the output to get a scalar loss for simplicity: L = (sum(y) - target)^2
    # Wait, better: Linear(5 -> 1) fixed.
    final_layer = nn.Linear(out_features, target_out).to(device)
    
    losses = []
    
    for step in range(100):
        optimizer.zero_grad()
        
        # Forward
        x = layer(inputs) # [32, 5]
        # Dynamically adjust final layer if we were doing full chain, but here we just want to test the LifeLayer itself.
        # To avoid shape mismatch errors with a fixed final layer during growth, let's just use a reduction loss directly on LifeLayer output.
        # Loss = MSE(Mean(LifeLayer_Output), Target)
        
        output_mean = x.mean(dim=1, keepdim=True) # [32, 1]
        loss = nn.MSELoss()(output_mean, targets)
        
        loss.backward()
        optimizer.step()
        
        losses.append(loss.item())

    print(f"Final Loss before growth: {losses[-1]:.6f}")
    
    # Check Optimizer State
    print("\n[Check] Inspecting Optimizer State before Growth:")
    param_key = layer.weight
    if param_key in optimizer.state:
        state = optimizer.state[param_key]
        exp_avg_sq = state['exp_avg_sq']
        mean_var = exp_avg_sq.mean().item()
        min_var = exp_avg_sq.min().item()
        max_var = exp_avg_sq.max().item()
        print(f"  > exp_avg_sq (Variance) Stats: Mean={mean_var:.6f}, Min={min_var:.6f}, Max={max_var:.6f}")
        
        if mean_var < 1e-6:
            print("  ! WARNING: Variance is extremely low. Did we train enough?")
    else:
        print("  ! ERROR: No optimizer state found!")
        return

    # 5. Execute Growth (Surgery)
    print("\n[Phase 2] Executing Growth (Adding 5 neurons)...")
    
    n_new = 5
    # Grow
    layer.grow_out_dim(optimizer, n_new, strategy='noise')
    
    print(f"  > New shape: {layer.weight.shape}")
    
    # 6. Verify Variance Inheritance
    print("\n[Check] Inspecting Optimizer State AFTER Growth:")
    # Note: layer.weight is a NEW Parameter object now
    new_param_key = layer.weight
    
    if new_param_key in optimizer.state:
        state = optimizer.state[new_param_key]
        exp_avg_sq = state['exp_avg_sq']
        
        # The new rows are appended at the end.
        # Old part: indices 0-4. New part: indices 5-9.
        old_part_var = exp_avg_sq[:out_features].mean().item()
        new_part_var = exp_avg_sq[out_features:].mean().item()
        
        print(f"  > Old Part Variance Mean: {old_part_var:.6f}")
        print(f"  > New Part Variance Mean: {new_part_var:.6f}")
        
        # Validation Logic
        if new_part_var == 0:
            print("\n❌ FAILED: New neurons have ZERO variance! The 'Variance Trap' is active.")
            print("   Gradients will explode in the next step.")
        elif abs(new_part_var - old_part_var) < 1e-6 or new_part_var > 0:
             print("\n✅ PASSED: New neurons inherited non-zero variance.")
             print(f"   Inherited value check: {new_part_var:.6f} (Should be close to old mean)")
        else:
            print("\n❓ INCONCLUSIVE: Variance is non-zero but unexpected.")
            
    else:
        print("  ! ERROR: No optimizer state found for new parameter!")
        return

    # 7. Phase 3: Post-Growth Stability Test
    print("\n[Phase 3] Post-Growth Stability Check (One Step Update)")
    
    optimizer.zero_grad()
    x = layer(inputs) # Now [32, 10]
    output_mean = x.mean(dim=1, keepdim=True)
    loss = nn.MSELoss()(output_mean, targets)
    
    print(f"  > Loss immediately after growth: {loss.item():.6f}")
    
    loss.backward()
    
    # Check gradients of new neurons
    grad_norm_old = layer.weight.grad[:out_features].norm().item()
    grad_norm_new = layer.weight.grad[out_features:].norm().item()
    
    print(f"  > Grad Norm (Old Neurons): {grad_norm_old:.6f}")
    print(f"  > Grad Norm (New Neurons): {grad_norm_new:.6f}")
    
    optimizer.step()
    
    # Check if weights exploded
    weight_norm_new_after = layer.weight.data[out_features:].norm().item()
    print(f"  > Weight Norm (New Neurons) after step: {weight_norm_new_after:.6f}")
    
    if weight_norm_new_after > 10.0: # Arbitrary large threshold
        print("\n❌ FAILED: Weights exploded after one step!")
    else:
        print("\n✅ PASSED: Weights remained stable.")

if __name__ == "__main__":
    test_adam_variance_stability()

