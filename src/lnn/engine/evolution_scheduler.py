"""
Adaptive Evolution Scheduler
============================

Implements a three-phase training strategy for dynamic sparsity:

1. **Exploration Phase**: High surgery rates, frequent topology changes
   - Goal: Quickly explore the structure space
   - Prune and grow aggressively
   
2. **Convergence Phase**: Cosine-annealed surgery rates
   - Goal: Gradually settle on a good topology
   - Rates decrease smoothly following cosine schedule
   
3. **Fine-tuning Phase**: Entropy-gated minimal intervention
   - Goal: Polish the final model
   - Surgery only when topology health degrades

Example:
    >>> scheduler = AdaptiveEvolutionScheduler(
    ...     total_epochs=100,
    ...     base_prune_rate=0.1,
    ...     base_grow_rate=0.1
    ... )
    >>> 
    >>> for epoch in range(100):
    ...     config = scheduler.get_rates(epoch, current_entropy=entropy)
    ...     if scheduler.should_perform_surgery(global_step, config):
    ...         optimizer.prune_global(config['prune_rate'])
"""

import math
import numpy as np
from typing import Dict, Optional, List, Any


class AdaptiveEvolutionScheduler:
    """
    Three-phase adaptive surgery scheduler with entropy gating.
    
    Manages the evolution rate (how much to prune/grow) and frequency
    (how often) throughout training, automatically transitioning
    between exploration, convergence, and fine-tuning phases.
    
    Attributes:
        total_epochs (int): Total training duration
        current_phase (str): 'exploration', 'convergence', or 'finetuning'
        target_entropy (float): Baseline entropy established during convergence
        entropy_history (list): History of Fisher entropy values
    """
    
    def __init__(
        self,
        total_epochs: int,
        base_prune_rate: float = 0.1,
        base_grow_rate: float = 0.1,
        explore_phase_ratio: float = 0.3,
        finetune_phase_ratio: float = 0.8,
        min_rate: float = 0.05,
        finetune_rate: float = 0.03,
        entropy_gate_threshold: float = 1.2,
        base_surgery_interval: int = 100
    ):
        """
        Initialize the scheduler.
        
        Args:
            total_epochs: Total number of training epochs
            base_prune_rate: Starting prune rate (fraction of neurons)
            base_grow_rate: Starting grow rate (fraction of neurons)
            explore_phase_ratio: Fraction of training for exploration (default: 30%)
            finetune_phase_ratio: When to start fine-tuning (default: 80%)
            min_rate: Minimum rate during convergence
            finetune_rate: Rate during fine-tuning (when triggered)
            entropy_gate_threshold: Entropy multiplier to trigger fine-tuning surgery
            base_surgery_interval: Steps between surgeries
        """
        self.total_epochs = total_epochs
        self.base_prune = base_prune_rate
        self.base_grow = base_grow_rate
        self.explore_end = int(explore_phase_ratio * total_epochs)
        self.converge_end = int(finetune_phase_ratio * total_epochs)
        self.min_rate = min_rate
        self.finetune_rate = finetune_rate
        self.entropy_threshold = entropy_gate_threshold
        self.base_interval = base_surgery_interval
        
        # State tracking
        self.entropy_history: List[float] = []
        self.target_entropy: Optional[float] = None
        self.current_phase = 'exploration'
        self.phase_history: List[str] = []
    
    def get_rates(
        self, 
        epoch: int, 
        current_entropy: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Get surgery configuration for the current epoch.
        
        Args:
            epoch: Current epoch number
            current_entropy: Current Fisher information entropy (optional)
        
        Returns:
            Dictionary containing:
            - prune_rate: Fraction of neurons to prune
            - grow_rate: Fraction of neurons to grow
            - surgery_interval: Steps between surgeries
            - phase: Current phase name
            - description: Human-readable phase description
        """
        # Track entropy
        if current_entropy is not None:
            self.entropy_history.append(current_entropy)
        
        # Phase 1: Exploration
        if epoch < self.explore_end:
            self.current_phase = 'exploration'
            config = {
                'prune_rate': self.base_prune * 1.5,
                'grow_rate': self.base_grow * 1.5,
                'surgery_interval': self.base_interval,
                'phase': 'exploration',
                'description': 'Exploration - Fast topology search'
            }
        
        # Phase 2: Convergence (Cosine Annealing)
        elif epoch < self.converge_end:
            self.current_phase = 'convergence'
            
            # Normalized progress in convergence phase
            t_norm = (epoch - self.explore_end) / (self.converge_end - self.explore_end)
            
            # Cosine annealing factor: 1 -> 0
            cosine_factor = 0.5 * (1 + math.cos(math.pi * t_norm))
            
            prune_rate = self.min_rate + (self.base_prune - self.min_rate) * cosine_factor
            grow_rate = self.min_rate + (self.base_grow - self.min_rate) * cosine_factor
            
            # Increase interval as rates decrease
            surgery_interval = int(self.base_interval + self.base_interval * (1 - cosine_factor))
            
            config = {
                'prune_rate': prune_rate,
                'grow_rate': grow_rate,
                'surgery_interval': surgery_interval,
                'phase': 'convergence',
                'cosine_factor': cosine_factor,
                'description': f'Convergence - Cosine annealing (factor={cosine_factor:.3f})'
            }
        
        # Phase 3: Fine-tuning (Entropy Gating)
        else:
            self.current_phase = 'finetuning'
            
            # Establish target entropy on first entry
            if self.target_entropy is None and len(self.entropy_history) >= 10:
                self.target_entropy = np.mean(self.entropy_history[-10:])
                print(f"[Scheduler] Entering fine-tuning. Target entropy: {self.target_entropy:.4f}")
            
            # Check if surgery is needed based on entropy
            should_prune = False
            if current_entropy is not None and self.target_entropy is not None:
                if current_entropy > self.entropy_threshold * self.target_entropy:
                    should_prune = True
            
            if should_prune:
                config = {
                    'prune_rate': self.finetune_rate,
                    'grow_rate': 0.0,  # No growth in fine-tuning
                    'surgery_interval': 500,
                    'phase': 'finetuning_active',
                    'entropy_status': f'HIGH ({current_entropy:.4f} > {self.entropy_threshold * self.target_entropy:.4f})',
                    'description': 'Fine-tuning - Entropy too high, maintenance pruning'
                }
            else:
                config = {
                    'prune_rate': 0.0,
                    'grow_rate': 0.0,
                    'surgery_interval': float('inf'),
                    'phase': 'finetuning_frozen',
                    'entropy_status': 'HEALTHY' if current_entropy else 'N/A',
                    'description': 'Fine-tuning - Topology optimized, no surgery'
                }
        
        self.phase_history.append(self.current_phase)
        return config
    
    def should_perform_surgery(self, step: int, config: Dict) -> bool:
        """
        Check if surgery should be performed at the current step.
        
        Args:
            step: Current global training step
            config: Configuration from get_rates()
        
        Returns:
            True if surgery should be performed
        """
        interval = config.get('surgery_interval', self.base_interval)
        
        if interval == float('inf'):
            return False
        
        has_rates = config['prune_rate'] > 0 or config['grow_rate'] > 0
        return (step % interval == 0) and has_rates
    
    def get_phase_statistics(self) -> Dict[str, Any]:
        """
        Get statistics about phase distribution and entropy.
        
        Returns:
            Dictionary with phase distribution and entropy statistics
        """
        from collections import Counter
        
        phase_counts = Counter(self.phase_history)
        total = len(self.phase_history)
        
        stats = {
            'current_phase': self.current_phase,
            'total_updates': total,
            'phase_distribution': {
                phase: count / total if total > 0 else 0.0
                for phase, count in phase_counts.items()
            }
        }
        
        if self.entropy_history:
            stats['entropy_stats'] = {
                'current': self.entropy_history[-1],
                'mean': np.mean(self.entropy_history),
                'std': np.std(self.entropy_history),
                'min': np.min(self.entropy_history),
                'max': np.max(self.entropy_history),
                'target': self.target_entropy
            }
        
        return stats
    
    def print_report(self) -> None:
        """Print a summary report of the scheduler state."""
        stats = self.get_phase_statistics()
        
        print("\n" + "=" * 60)
        print("Adaptive Evolution Scheduler Report")
        print("=" * 60)
        print(f"Total epochs: {self.total_epochs}")
        print(f"Current phase: {self.current_phase.upper()}")
        print(f"\nPhase boundaries:")
        print(f"  Exploration: Epoch 0 - {self.explore_end}")
        print(f"  Convergence: Epoch {self.explore_end} - {self.converge_end}")
        print(f"  Fine-tuning: Epoch {self.converge_end} - {self.total_epochs}")
        
        if stats.get('entropy_stats'):
            e = stats['entropy_stats']
            print(f"\nEntropy statistics:")
            print(f"  Current: {e['current']:.4f}")
            print(f"  Mean: {e['mean']:.4f}")
            print(f"  Std: {e['std']:.4f}")
            print(f"  Range: [{e['min']:.4f}, {e['max']:.4f}]")
            if e['target']:
                print(f"  Target: {e['target']:.4f}")
        
        print("=" * 60 + "\n")
