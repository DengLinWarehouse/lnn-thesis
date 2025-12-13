"""
LayerCouplingAnalyzer - Layer Coupling and Information Flow Analysis.

This module analyzes the coupling strength and information flow between
layers to identify topologically redundant layers or bottlenecks.

Key Metrics:
    - FSR (Forward Signal Ratio): Output norm / Input norm
    - BSR (Backward Signal Ratio): Grad_Input norm / Grad_Output norm
    - IO-Corr: Cosine similarity between input and output

Reference:
    LNN Advanced Optimization Strategies v2.4, Section 2.3
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple
import numpy as np
from collections import defaultdict


class LayerCouplingAnalyzer:
    """
    Layer Coupling and Information Flow Analyzer.
    
    Analyzes how information flows through the network by measuring
    signal amplification/attenuation and gradient transmissibility.
    
    Metrics:
        - Forward Signal Ratio (FSR): ||Output|| / ||Input||
          Measures signal amplification. FSR < 0.1 indicates signal loss.
        - Backward Signal Ratio (BSR): ||Grad_Input|| / ||Grad_Output||
          Measures gradient flow. BSR < 0.1 indicates gradient blocking.
        - Input-Output Correlation (IO-Corr): CosineSimilarity(Input, Output)
          Only valid if shapes match. IO-Corr > 0.95 suggests identity/redundancy.
    
    Args:
        model: The neural network model to analyze
    
    Example:
        >>> analyzer = LayerCouplingAnalyzer(model)
        >>> analyzer.register_hooks()
        >>> 
        >>> # Run forward and backward pass
        >>> output = model(input)
        >>> loss.backward()
        >>> 
        >>> # Get analysis
        >>> analyzer.print_report()
        >>> analyzer.remove_hooks()
    """
    
    def __init__(self, model: nn.Module):
        self.model = model
        self.hooks: List[torch.utils.hooks.RemovableHandle] = []
        self.stats: Dict[str, Dict] = defaultdict(dict)
        self.enabled = False
    
    def register_hooks(
        self, 
        target_types: Tuple = (nn.Linear, nn.Conv2d)
    ):
        """
        Register forward and backward hooks on target layer types.
        
        Args:
            target_types: Tuple of layer types to monitor
        """
        self.remove_hooks()
        
        for name, module in self.model.named_modules():
            if isinstance(module, target_types):
                # Forward hook
                h1 = module.register_forward_hook(
                    lambda m, i, o, n=name: self._forward_hook(n, i, o)
                )
                # Backward hook
                h2 = module.register_full_backward_hook(
                    lambda m, gi, go, n=name: self._backward_hook(n, gi, go)
                )
                self.hooks.extend([h1, h2])
        
        self.enabled = True
        print(f"[LayerCouplingAnalyzer] Registered hooks for {len(self.hooks)//2} layers")
    
    def remove_hooks(self):
        """Remove all registered hooks."""
        for h in self.hooks:
            h.remove()
        self.hooks = []
        self.enabled = False
    
    def _forward_hook(
        self, 
        name: str, 
        input: Tuple[torch.Tensor], 
        output: torch.Tensor
    ):
        """Forward hook to compute FSR and IO-Corr."""
        if not self.enabled:
            return
        
        with torch.no_grad():
            x = input[0] if isinstance(input, tuple) else input
            y = output
            
            # Forward Signal Ratio
            norm_x = x.norm().item()
            norm_y = y.norm().item()
            fsr = norm_y / (norm_x + 1e-8)
            
            self.stats[name]['fsr'] = fsr
            self.stats[name]['input_norm'] = norm_x
            self.stats[name]['output_norm'] = norm_y
            
            # Input-Output Correlation (if shapes match)
            if x.shape == y.shape:
                x_flat = x.flatten()
                y_flat = y.flatten()
                cos_sim = torch.nn.functional.cosine_similarity(
                    x_flat, y_flat, dim=0
                ).item()
                self.stats[name]['io_corr'] = cos_sim
            else:
                self.stats[name]['io_corr'] = None
    
    def _backward_hook(
        self, 
        name: str, 
        grad_input: Tuple[torch.Tensor], 
        grad_output: Tuple[torch.Tensor]
    ):
        """Backward hook to compute BSR."""
        if not self.enabled:
            return
        
        with torch.no_grad():
            if grad_input is None or grad_output is None:
                return
            
            gi = grad_input[0]
            go = grad_output[0]
            
            if gi is not None and go is not None:
                norm_gi = gi.norm().item()
                norm_go = go.norm().item()
                
                # Backward Signal Ratio
                bsr = norm_gi / (norm_go + 1e-8)
                
                self.stats[name]['bsr'] = bsr
                self.stats[name]['grad_in_norm'] = norm_gi
                self.stats[name]['grad_out_norm'] = norm_go
    
    def get_analysis_report(self) -> Dict[str, Dict]:
        """
        Get analysis report for all monitored layers.
        
        Returns:
            Dictionary mapping layer names to their analysis metrics and status
        """
        report = {}
        
        for name, data in self.stats.items():
            layer_report = {}
            
            if 'fsr' in data:
                layer_report['Forward Gain'] = f"{data['fsr']:.4f}"
            if 'bsr' in data:
                layer_report['Backward Transmissibility'] = f"{data['bsr']:.4f}"
            if 'io_corr' in data and data['io_corr'] is not None:
                layer_report['IO Correlation'] = f"{data['io_corr']:.4f}"
            
            # Diagnosis
            status = []
            if data.get('fsr', 1) < 0.1:
                status.append("Signal Attenuation")
            if data.get('fsr', 1) > 10:
                status.append("Signal Explosion")
            if data.get('bsr', 1) < 0.1:
                status.append("Gradient Blocking")
            if data.get('io_corr') is not None and abs(data.get('io_corr', 0)) > 0.95:
                status.append("Redundant/Identity")
            
            layer_report['Status'] = ", ".join(status) if status else "Healthy"
            report[name] = layer_report
        
        return report
    
    def get_problematic_layers(self) -> Dict[str, List[str]]:
        """
        Get layers with detected issues.
        
        Returns:
            Dictionary with issue types as keys and layer name lists as values
        """
        issues = {
            'signal_attenuation': [],
            'signal_explosion': [],
            'gradient_blocking': [],
            'redundant_identity': []
        }
        
        for name, data in self.stats.items():
            if data.get('fsr', 1) < 0.1:
                issues['signal_attenuation'].append(name)
            if data.get('fsr', 1) > 10:
                issues['signal_explosion'].append(name)
            if data.get('bsr', 1) < 0.1:
                issues['gradient_blocking'].append(name)
            if data.get('io_corr') is not None and abs(data.get('io_corr', 0)) > 0.95:
                issues['redundant_identity'].append(name)
        
        return issues
    
    def get_summary_statistics(self) -> Dict[str, float]:
        """
        Get summary statistics across all layers.
        
        Returns:
            Dictionary with aggregate statistics
        """
        fsr_values = [d['fsr'] for d in self.stats.values() if 'fsr' in d]
        bsr_values = [d['bsr'] for d in self.stats.values() if 'bsr' in d]
        
        return {
            'avg_fsr': np.mean(fsr_values) if fsr_values else 0.0,
            'min_fsr': np.min(fsr_values) if fsr_values else 0.0,
            'max_fsr': np.max(fsr_values) if fsr_values else 0.0,
            'avg_bsr': np.mean(bsr_values) if bsr_values else 0.0,
            'min_bsr': np.min(bsr_values) if bsr_values else 0.0,
            'max_bsr': np.max(bsr_values) if bsr_values else 0.0,
            'layers_analyzed': len(self.stats)
        }
    
    def print_report(self):
        """Print formatted analysis report."""
        print("\n" + "=" * 80)
        print("Layer Coupling & Information Flow Analysis (RCC)")
        print("=" * 80)
        print(f"{'Layer Name':<40} | {'Fwd Gain':<10} | {'Bwd Trans':<10} | "
              f"{'IO Corr':<10} | Status")
        print("-" * 80)
        
        report = self.get_analysis_report()
        for name, metrics in report.items():
            print(f"{name:<40} | "
                  f"{metrics.get('Forward Gain', 'N/A'):<10} | "
                  f"{metrics.get('Backward Transmissibility', 'N/A'):<10} | "
                  f"{metrics.get('IO Correlation', 'N/A'):<10} | "
                  f"{metrics['Status']}")
        
        print("=" * 80)
        
        # Summary
        summary = self.get_summary_statistics()
        print(f"\nSummary: {summary['layers_analyzed']} layers analyzed")
        print(f"  FSR: avg={summary['avg_fsr']:.4f}, "
              f"range=[{summary['min_fsr']:.4f}, {summary['max_fsr']:.4f}]")
        print(f"  BSR: avg={summary['avg_bsr']:.4f}, "
              f"range=[{summary['min_bsr']:.4f}, {summary['max_bsr']:.4f}]")
        
        # Issues
        issues = self.get_problematic_layers()
        total_issues = sum(len(v) for v in issues.values())
        if total_issues > 0:
            print(f"\n[!] {total_issues} issues detected:")
            for issue_type, layers in issues.items():
                if layers:
                    print(f"    {issue_type}: {len(layers)} layers")
        else:
            print("\n[OK] No issues detected")
        
        print()
    
    def reset(self):
        """Reset all statistics."""
        self.stats.clear()


__all__ = ['LayerCouplingAnalyzer']
