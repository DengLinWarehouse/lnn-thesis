"""
Evolution Scheduler Demo
========================

Demonstrates the AdaptiveEvolutionScheduler's three-phase strategy.

This example shows:
1. Exploration phase (high surgery rates)
2. Convergence phase (cosine annealing)
3. Fine-tuning phase (entropy gating)

Usage:
    python scheduler_demo.py
"""

import torch
import numpy as np
import matplotlib.pyplot as plt

from lnn import AdaptiveEvolutionScheduler


def demo_scheduler():
    """Demonstrate the three-phase evolution schedule."""
    
    print("=" * 60)
    print("AdaptiveEvolutionScheduler Demo")
    print("=" * 60)
    
    # Create scheduler
    scheduler = AdaptiveEvolutionScheduler(
        total_epochs=100,
        base_prune_rate=0.15,
        base_grow_rate=0.10,
        explore_phase_ratio=0.3,    # 0-30%: exploration
        finetune_phase_ratio=0.8,   # 80-100%: fine-tuning
        min_rate=0.03,
        finetune_rate=0.02,
        entropy_gate_threshold=1.2,
        base_surgery_interval=100
    )
    
    print("\nScheduler Configuration:")
    print(f"  Total epochs: {scheduler.total_epochs}")
    print(f"  Exploration: Epoch 0-{scheduler.explore_end}")
    print(f"  Convergence: Epoch {scheduler.explore_end}-{scheduler.converge_end}")
    print(f"  Fine-tuning: Epoch {scheduler.converge_end}-{scheduler.total_epochs}")
    
    # Simulate training
    epochs = list(range(100))
    prune_rates = []
    grow_rates = []
    phases = []
    intervals = []
    
    # Simulate entropy values
    np.random.seed(42)
    base_entropy = 5.0
    entropies = [base_entropy + np.random.normal(0, 0.5) for _ in range(100)]
    
    for epoch in epochs:
        config = scheduler.get_rates(epoch, current_entropy=entropies[epoch])
        prune_rates.append(config['prune_rate'])
        grow_rates.append(config['grow_rate'])
        phases.append(config['phase'])
        intervals.append(min(config['surgery_interval'], 1000))
    
    # Print phase transitions
    print("\nPhase Transitions:")
    current_phase = None
    for epoch, phase in enumerate(phases):
        if phase != current_phase:
            print(f"  Epoch {epoch:3d}: Entering '{phase}'")
            current_phase = phase
    
    # Plot results
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    
    # Plot 1: Surgery rates
    ax1 = axes[0]
    ax1.plot(epochs, prune_rates, 'r-', label='Prune Rate', linewidth=2)
    ax1.plot(epochs, grow_rates, 'g-', label='Grow Rate', linewidth=2)
    ax1.axvline(scheduler.explore_end, color='gray', linestyle='--', alpha=0.5)
    ax1.axvline(scheduler.converge_end, color='gray', linestyle='--', alpha=0.5)
    ax1.set_ylabel('Rate')
    ax1.set_title('Evolution Rate Schedule')
    ax1.legend(loc='upper right')
    ax1.grid(True, alpha=0.3)
    
    # Add phase labels
    ax1.text(scheduler.explore_end/2, ax1.get_ylim()[1]*0.85, 
             'Exploration', ha='center', fontsize=10)
    ax1.text((scheduler.explore_end + scheduler.converge_end)/2, ax1.get_ylim()[1]*0.85,
             'Convergence', ha='center', fontsize=10)
    ax1.text((scheduler.converge_end + 100)/2, ax1.get_ylim()[1]*0.85,
             'Fine-tuning', ha='center', fontsize=10)
    
    # Plot 2: Surgery interval
    ax2 = axes[1]
    ax2.plot(epochs, intervals, 'b-', linewidth=2)
    ax2.axvline(scheduler.explore_end, color='gray', linestyle='--', alpha=0.5)
    ax2.axvline(scheduler.converge_end, color='gray', linestyle='--', alpha=0.5)
    ax2.set_ylabel('Steps Between Surgery')
    ax2.set_title('Surgery Interval Schedule')
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Entropy
    ax3 = axes[2]
    ax3.plot(epochs, entropies, 'purple', linewidth=2, label='Fisher Entropy')
    if scheduler.target_entropy:
        ax3.axhline(scheduler.target_entropy, color='orange', linestyle='--',
                   label=f'Target ({scheduler.target_entropy:.2f})')
        ax3.axhline(scheduler.target_entropy * scheduler.entropy_threshold,
                   color='red', linestyle=':', alpha=0.7,
                   label=f'Gate Threshold ({scheduler.entropy_threshold}x)')
    ax3.axvline(scheduler.explore_end, color='gray', linestyle='--', alpha=0.5)
    ax3.axvline(scheduler.converge_end, color='gray', linestyle='--', alpha=0.5)
    ax3.set_xlabel('Epoch')
    ax3.set_ylabel('Entropy')
    ax3.set_title('Simulated Fisher Entropy')
    ax3.legend(loc='upper right')
    ax3.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save plot
    save_path = 'scheduler_demo.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\nPlot saved to: {save_path}")
    
    plt.show()
    
    # Print final statistics
    scheduler.print_report()


def demo_surgery_decision():
    """Demonstrate surgery decision logic."""
    
    print("\n" + "=" * 60)
    print("Surgery Decision Demo")
    print("=" * 60)
    
    scheduler = AdaptiveEvolutionScheduler(
        total_epochs=100,
        base_surgery_interval=100
    )
    
    # Test at different epochs
    test_epochs = [10, 50, 90]
    test_steps = [0, 50, 100, 200, 500]
    
    for epoch in test_epochs:
        config = scheduler.get_rates(epoch)
        print(f"\nEpoch {epoch} ({config['phase']}):")
        print(f"  Prune rate: {config['prune_rate']:.4f}")
        print(f"  Grow rate: {config['grow_rate']:.4f}")
        print(f"  Surgery interval: {config['surgery_interval']}")
        
        print("  Surgery at steps:", end=" ")
        for step in test_steps:
            should = scheduler.should_perform_surgery(step, config)
            print(f"{step}={'Yes' if should else 'No'}", end=" ")
        print()


if __name__ == '__main__':
    demo_scheduler()
    demo_surgery_decision()
