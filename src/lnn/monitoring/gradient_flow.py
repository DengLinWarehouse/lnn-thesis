"""
GradientFlowMonitor - Gradient Flow Analysis for Training Diagnostics.

This module provides comprehensive gradient flow monitoring to detect
training issues such as vanishing or exploding gradients. It tracks
per-layer gradient statistics and provides actionable diagnostics.

Key Features:
    - Per-layer gradient norm tracking with EMA smoothing
    - Automatic detection of gradient anomalies
    - Historical statistics for trend analysis
    - Visualization support for debugging

Reference:
    LNN Advanced Optimization Strategies v2.4, Section 2.2 (Metric III)
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple, Union
from collections import defaultdict
import numpy as np


class GradientFlowMonitor:
    """
    Gradient Flow Monitor for Training Stability Analysis.
    
    Monitors gradient norms across all layers during training to detect
    vanishing gradients (dead neurons) and exploding gradients (instability).
    
    The monitor tracks:
        - Instantaneous gradient norms per parameter
        - EMA-smoothed gradient flow statistics
        - Anomaly detection counts (vanishing/exploding)
        - Historical data for visualization
    
    Args:
        model: Neural network model or list of modules to monitor
        gradient_vanish_threshold: Gradient norm below this is "vanishing" (default: 1e-6)
        gradient_explode_threshold: Gradient norm above this is "exploding" (default: 100.0)
        ema_beta: Exponential moving average decay factor (default: 0.95)
    
    Example:
        >>> model = MyModel()
        >>> monitor = GradientFlowMonitor(model)
        >>> 
        >>> # Training loop
        >>> for batch in dataloader:
        ...     loss.backward()
        ...     monitor.compute_gradient_flow()  # Call after backward
        ...     optimizer.step()
        >>> 
        >>> # Check health
        >>> summary = monitor.get_summary()
        >>> if summary['vanishing_layers'] > 0:
        ...     print("Warning: Vanishing gradients detected!")
    """
    
    def __init__(
        self, 
        model: Union[nn.Module, List[nn.Module]],
        gradient_vanish_threshold: float = 1e-6,
        gradient_explode_threshold: float = 100.0,
        ema_beta: float = 0.95
    ):
        self.model = model
        self.vanish_threshold = gradient_vanish_threshold
        self.explode_threshold = gradient_explode_threshold
        self.ema_beta = ema_beta
        
        # Gradient flow history per parameter
        self.gradient_flow_history: Dict[str, List[float]] = defaultdict(list)
        self.gradient_flow_ema: Dict[str, float] = {}
        
        # Anomaly statistics
        self.vanish_count: Dict[str, int] = defaultdict(int)
        self.explode_count: Dict[str, int] = defaultdict(int)
        self.total_updates = 0
        
        # For THS calculation compatibility
        self.layer_grads: Dict[str, float] = {}
    
    def update(self, step: int = None) -> Dict[str, float]:
        """
        Update gradient statistics (alias for compute_gradient_flow).
        
        Args:
            step: Optional step number (not used, for API compatibility)
            
        Returns:
            Dictionary of current gradient norms per parameter
        """
        return self.compute_gradient_flow()
    
    @torch.no_grad()
    def compute_gradient_flow(self) -> Dict[str, float]:
        """
        Compute current gradient flow statistics.
        
        Should be called after loss.backward() and before optimizer.step().
        
        Computes GFS(L_i) = ||dL/dW_i||_F for each parameter.
        
        Returns:
            Dictionary mapping parameter names to gradient norms
        """
        gradient_flow = {}
        
        # Determine iterator based on model type
        if isinstance(self.model, list):
            # List of layers
            iterator = []
            for i, layer in enumerate(self.model):
                for name, param in layer.named_parameters():
                    iterator.append((f"layer_{i}.{name}", param))
        else:
            # Single nn.Module
            iterator = self.model.named_parameters()
        
        for name, param in iterator:
            if param.grad is not None:
                grad_norm = param.grad.norm().item()
                gradient_flow[name] = grad_norm
                
                # Update history
                self.gradient_flow_history[name].append(grad_norm)
                
                # Update EMA
                if name in self.gradient_flow_ema:
                    self.gradient_flow_ema[name] = (
                        self.ema_beta * self.gradient_flow_ema[name] +
                        (1 - self.ema_beta) * grad_norm
                    )
                else:
                    self.gradient_flow_ema[name] = grad_norm
                
                # Detect anomalies
                if grad_norm < self.vanish_threshold:
                    self.vanish_count[name] += 1
                elif grad_norm > self.explode_threshold:
                    self.explode_count[name] += 1
        
        self.total_updates += 1
        
        # Store for THS calculation
        self.layer_grads = self.gradient_flow_ema.copy()
        
        return gradient_flow
    
    @torch.no_grad()
    def get_min_gradient_flow(self, use_ema: bool = True) -> float:
        """
        Get minimum gradient flow across all parameters.
        
        Used for computing THS (Topology Health Score).
        
        Args:
            use_ema: Whether to use EMA-smoothed values (default: True)
            
        Returns:
            Minimum gradient norm value
        """
        if use_ema and self.gradient_flow_ema:
            return min(self.gradient_flow_ema.values())
        elif self.gradient_flow_history:
            latest_flows = [
                history[-1] for history in self.gradient_flow_history.values()
                if len(history) > 0
            ]
            return min(latest_flows) if latest_flows else 0.0
        else:
            return 0.0
    
    @torch.no_grad()
    def get_avg_gradient_flow(self, use_ema: bool = True) -> float:
        """
        Get average gradient flow across all parameters.
        
        Args:
            use_ema: Whether to use EMA-smoothed values (default: True)
            
        Returns:
            Average gradient norm value
        """
        if use_ema and self.gradient_flow_ema:
            return float(np.mean(list(self.gradient_flow_ema.values())))
        elif self.gradient_flow_history:
            latest_flows = [
                history[-1] for history in self.gradient_flow_history.values()
                if len(history) > 0
            ]
            return float(np.mean(latest_flows)) if latest_flows else 0.0
        else:
            return 0.0
    
    @torch.no_grad()
    def detect_gradient_anomalies(self) -> Dict[str, List[str]]:
        """
        Detect parameters with gradient anomalies.
        
        Returns:
            Dictionary with 'vanishing' and 'exploding' lists of parameter names
        """
        anomalies = {
            'vanishing': [],
            'exploding': []
        }
        
        for name, ema_value in self.gradient_flow_ema.items():
            if ema_value < self.vanish_threshold:
                anomalies['vanishing'].append(name)
            elif ema_value > self.explode_threshold:
                anomalies['exploding'].append(name)
        
        return anomalies
    
    @torch.no_grad()
    def get_gradient_flow_stats(self, layer_name: str) -> Dict[str, float]:
        """
        Get detailed statistics for a specific parameter.
        
        Args:
            layer_name: Name of the parameter
            
        Returns:
            Dictionary with 'current', 'ema', 'mean', 'std', 'min', 'max',
            'vanish_rate', 'explode_rate'
        """
        if layer_name not in self.gradient_flow_history:
            return {}
        
        history = self.gradient_flow_history[layer_name]
        
        stats = {
            'current': history[-1] if history else 0.0,
            'ema': self.gradient_flow_ema.get(layer_name, 0.0),
            'mean': float(np.mean(history)) if history else 0.0,
            'std': float(np.std(history)) if history else 0.0,
            'min': float(np.min(history)) if history else 0.0,
            'max': float(np.max(history)) if history else 0.0,
            'vanish_rate': self.vanish_count[layer_name] / max(self.total_updates, 1),
            'explode_rate': self.explode_count[layer_name] / max(self.total_updates, 1)
        }
        
        return stats
    
    @torch.no_grad()
    def get_layer_gradient_distribution(self) -> Dict[str, float]:
        """
        Get normalized gradient distribution across layers.
        
        Returns:
            Dictionary mapping parameter names to their share of total gradient flow
        """
        if not self.gradient_flow_ema:
            return {}
        
        total_grad = sum(self.gradient_flow_ema.values()) + 1e-10
        
        return {
            name: grad / total_grad
            for name, grad in self.gradient_flow_ema.items()
        }
    
    def get_summary(self) -> Dict[str, any]:
        """
        Get comprehensive summary of gradient flow health.
        
        Returns:
            Dictionary with keys: 'min_flow', 'avg_flow', 'max_flow',
            'vanishing_layers', 'exploding_layers', etc.
        """
        anomalies = self.detect_gradient_anomalies()
        
        return {
            'min_flow': self.get_min_gradient_flow(),
            'avg_flow': self.get_avg_gradient_flow(),
            'max_flow': max(self.gradient_flow_ema.values()) if self.gradient_flow_ema else 0.0,
            'vanishing_layers': len(anomalies['vanishing']),
            'exploding_layers': len(anomalies['exploding']),
            'vanishing_layer_names': anomalies['vanishing'],
            'exploding_layer_names': anomalies['exploding'],
            'total_layers_monitored': len(self.gradient_flow_ema),
            'total_updates': self.total_updates
        }
    
    def plot_gradient_flow(
        self,
        figsize: Tuple[int, int] = (12, 6),
        save_path: Optional[str] = None
    ):
        """
        Plot gradient flow evolution.
        
        Args:
            figsize: Figure size tuple (width, height)
            save_path: Path to save the figure (if provided)
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            print("Warning: matplotlib not installed. Cannot plot gradient flow.")
            return
        
        if not self.gradient_flow_history:
            print("No gradient flow history to plot.")
            return
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
        
        # Left: Evolution over time
        for name, history in self.gradient_flow_history.items():
            if len(history) > 0 and 'weight' in name:
                ax1.plot(history, label=name, alpha=0.7)
        
        ax1.set_xlabel('Update Step')
        ax1.set_ylabel('Gradient Norm')
        ax1.set_title('Gradient Flow Evolution')
        ax1.set_yscale('log')
        ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize='small')
        ax1.grid(True, alpha=0.3)
        
        # Right: Current distribution
        current_flows = {
            name: history[-1]
            for name, history in self.gradient_flow_history.items()
            if len(history) > 0 and 'weight' in name
        }
        
        if current_flows:
            names = list(current_flows.keys())
            values = list(current_flows.values())
            
            ax2.barh(range(len(names)), values)
            ax2.set_yticks(range(len(names)))
            ax2.set_yticklabels([n.split('.')[-1] for n in names], fontsize='small')
            ax2.set_xlabel('Gradient Norm')
            ax2.set_title('Current Gradient Flow Distribution')
            ax2.set_xscale('log')
            ax2.grid(True, alpha=0.3, axis='x')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Gradient flow plot saved to {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    def reset(self):
        """Reset all statistics."""
        self.gradient_flow_history.clear()
        self.gradient_flow_ema.clear()
        self.vanish_count.clear()
        self.explode_count.clear()
        self.total_updates = 0
        self.layer_grads.clear()
    
    def print_report(self):
        """Print a formatted gradient flow health report."""
        summary = self.get_summary()
        
        print("\n" + "=" * 60)
        print("Gradient Flow Monitor Report")
        print("=" * 60)
        print(f"Monitored Parameters: {summary['total_layers_monitored']}")
        print(f"Total Updates: {summary['total_updates']}")
        print(f"\nGradient Flow Statistics:")
        print(f"  Min: {summary['min_flow']:.6e}")
        print(f"  Avg: {summary['avg_flow']:.6e}")
        print(f"  Max: {summary['max_flow']:.6e}")
        
        if summary['vanishing_layers'] > 0:
            print(f"\n[!] Vanishing Gradients: {summary['vanishing_layers']} parameters")
            for name in summary['vanishing_layer_names'][:5]:
                print(f"    - {name}")
        
        if summary['exploding_layers'] > 0:
            print(f"\n[!] Exploding Gradients: {summary['exploding_layers']} parameters")
            for name in summary['exploding_layer_names'][:5]:
                print(f"    - {name}")
        
        if summary['vanishing_layers'] == 0 and summary['exploding_layers'] == 0:
            print("\n[OK] Gradient flow is healthy, no anomalies detected")
        
        print("=" * 60 + "\n")


__all__ = ['GradientFlowMonitor']
