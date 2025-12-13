"""
CheckpointManager - Training Checkpoint Management.

This module provides comprehensive checkpoint management for dynamic sparse
network training, including multi-objective model selection and automatic
checkpoint cleanup.

Key Features:
    - Periodic checkpoint saving with configurable intervals
    - Multi-dimensional metrics tracking (accuracy, efficiency, THS)
    - Multi-objective composite scoring for model selection
    - Automatic cleanup of old checkpoints
    - Best model export functionality

Reference:
    LNN Advanced Optimization Strategies v2.4, Section 3.3
"""

import torch
import os
import json
import shutil
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import numpy as np


class CheckpointManager:
    """
    Checkpoint Manager for Dynamic Sparse Network Training.
    
    Manages model checkpoints with support for multi-objective optimization
    during post-hoc model selection. Useful when the optimal balance between
    accuracy, parameter efficiency, and topology health is not known a priori.
    
    Args:
        save_dir: Directory to save checkpoints
        checkpoint_interval: Save every N epochs (default: 5)
        max_checkpoints: Maximum number of checkpoints to keep (default: 20)
        metrics_weights: Dictionary of metric weights for composite scoring
            Default: {'val_acc': 0.6, 'param_efficiency': 0.2, 'ths': 0.2}
    
    Example:
        >>> manager = CheckpointManager('checkpoints/', checkpoint_interval=5)
        >>> 
        >>> for epoch in range(100):
        ...     train(...)
        ...     metrics = {'val_acc': val_acc, 'total_params': count_params(model)}
        ...     manager.save(model, optimizer, epoch, metrics)
        >>> 
        >>> # Select best model
        >>> best = manager.select_best_checkpoint('composite')
        >>> print(f"Best model at epoch {best[0]['epoch']}")
        >>> 
        >>> # Export best model
        >>> manager.export_best_model('best_model.pt')
    """
    
    def __init__(
        self,
        save_dir: str,
        checkpoint_interval: int = 5,
        max_checkpoints: int = 20,
        metrics_weights: Optional[Dict[str, float]] = None
    ):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        self.checkpoint_interval = checkpoint_interval
        self.max_checkpoints = max_checkpoints
        
        # Default weights: 60% accuracy, 20% efficiency, 20% topology health
        self.metrics_weights = metrics_weights or {
            'val_acc': 0.6,
            'param_efficiency': 0.2,
            'ths': 0.2
        }
        
        # Normalize weights
        total_weight = sum(self.metrics_weights.values())
        self.metrics_weights = {
            k: v / total_weight for k, v in self.metrics_weights.items()
        }
        
        # Checkpoint records
        self.checkpoints: List[Dict] = []
        
        # Metadata file
        self.metadata_file = self.save_dir / 'checkpoints_metadata.json'
        self._load_metadata()
    
    def _load_metadata(self):
        """Load existing metadata if available."""
        if self.metadata_file.exists():
            with open(self.metadata_file, 'r') as f:
                self.checkpoints = json.load(f)
            print(f"[CheckpointManager] Loaded {len(self.checkpoints)} existing checkpoints")
    
    def _save_metadata(self):
        """Save metadata to file."""
        with open(self.metadata_file, 'w') as f:
            json.dump(self.checkpoints, f, indent=2)
    
    def should_save(self, epoch: int) -> bool:
        """Check if checkpoint should be saved at this epoch."""
        return (epoch % self.checkpoint_interval == 0) or (epoch == 0)
    
    def save(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        metrics: Dict[str, float],
        life_layers: Optional[List[torch.nn.Module]] = None
    ) -> Optional[str]:
        """
        Convenience method to save checkpoint if interval is met.
        
        Args:
            model: The model to save
            optimizer: The optimizer to save
            epoch: Current epoch number
            metrics: Dictionary of evaluation metrics
            life_layers: Optional list of Life layers (unused, for API compat)
            
        Returns:
            Checkpoint filepath if saved, None otherwise
        """
        if self.should_save(epoch):
            return self.save_checkpoint(epoch, model, optimizer, metrics)
        return None
    
    def save_checkpoint(
        self,
        epoch: int,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        metrics: Dict[str, float],
        extra_state: Optional[Dict] = None
    ) -> str:
        """
        Save a checkpoint.
        
        Args:
            epoch: Current epoch number
            model: The model to save
            optimizer: The optimizer to save
            metrics: Dictionary with at least 'train_loss', 'val_loss', 
                    'val_acc', 'total_params'
            extra_state: Additional state to save (e.g., scheduler state)
            
        Returns:
            Filepath of saved checkpoint
        """
        # Generate filename
        filename = f'checkpoint_epoch_{epoch:04d}.pt'
        filepath = self.save_dir / filename
        
        # Compute parameter efficiency (normalized to [0, 1])
        total_params = metrics.get('total_params', 1e6)
        param_efficiency = 1.0 - (total_params / 1e7)  # Assume 10M params as upper bound
        param_efficiency = max(0.0, min(1.0, param_efficiency))
        
        # Save checkpoint
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'metrics': metrics,
            'param_efficiency': param_efficiency,
            'extra_state': extra_state or {}
        }
        
        torch.save(checkpoint, filepath)
        
        # Record metadata
        metadata = {
            'epoch': epoch,
            'filepath': str(filepath),
            'metrics': metrics,
            'param_efficiency': param_efficiency,
            'composite_score': None  # Computed later
        }
        
        self.checkpoints.append(metadata)
        self._save_metadata()
        
        # Cleanup old checkpoints
        self._cleanup_old_checkpoints()
        
        print(f"[CheckpointManager] Saved checkpoint at epoch {epoch}: {filepath}")
        return str(filepath)
    
    def _cleanup_old_checkpoints(self):
        """Remove checkpoints exceeding max_checkpoints limit."""
        if len(self.checkpoints) > self.max_checkpoints:
            # Sort by epoch
            self.checkpoints.sort(key=lambda x: x['epoch'])
            
            # Remove oldest
            to_remove = self.checkpoints[:len(self.checkpoints) - self.max_checkpoints]
            
            for ckpt in to_remove:
                filepath = Path(ckpt['filepath'])
                if filepath.exists():
                    filepath.unlink()
                    print(f"[CheckpointManager] Deleted old checkpoint: {filepath.name}")
            
            # Update list
            self.checkpoints = self.checkpoints[-self.max_checkpoints:]
            self._save_metadata()
    
    def compute_composite_scores(self):
        """
        Compute composite scores for all checkpoints.
        
        Uses normalized multi-objective weighted sum.
        """
        if not self.checkpoints:
            return
        
        # Extract metrics
        val_accs = [ckpt['metrics'].get('val_acc', 0.0) for ckpt in self.checkpoints]
        param_effs = [ckpt.get('param_efficiency', 0.0) for ckpt in self.checkpoints]
        ths_scores = [ckpt['metrics'].get('ths', 0.5) for ckpt in self.checkpoints]
        
        # Normalize to [0, 1]
        def normalize(values):
            arr = np.array(values)
            min_val, max_val = arr.min(), arr.max()
            if max_val - min_val < 1e-10:
                return np.ones_like(arr)
            return (arr - min_val) / (max_val - min_val)
        
        norm_val_accs = normalize(val_accs)
        norm_param_effs = normalize(param_effs)
        norm_ths = normalize(ths_scores)
        
        # Compute composite scores
        for i, ckpt in enumerate(self.checkpoints):
            score = (
                self.metrics_weights.get('val_acc', 0.6) * norm_val_accs[i] +
                self.metrics_weights.get('param_efficiency', 0.2) * norm_param_effs[i] +
                self.metrics_weights.get('ths', 0.2) * norm_ths[i]
            )
            ckpt['composite_score'] = float(score)
        
        self._save_metadata()
    
    def select_best_checkpoint(
        self,
        criterion: str = 'composite',
        top_k: int = 1
    ) -> List[Dict]:
        """
        Select best checkpoint(s) by specified criterion.
        
        Args:
            criterion: Selection criterion - 'composite', 'val_acc', 
                      'param_efficiency', or 'ths'
            top_k: Number of top checkpoints to return
            
        Returns:
            List of checkpoint metadata dictionaries
        """
        if not self.checkpoints:
            return []
        
        # Compute composite scores if needed
        if criterion == 'composite':
            self.compute_composite_scores()
        
        # Sort by criterion
        if criterion == 'composite':
            sorted_ckpts = sorted(
                self.checkpoints,
                key=lambda x: x.get('composite_score', 0.0),
                reverse=True
            )
        elif criterion == 'val_acc':
            sorted_ckpts = sorted(
                self.checkpoints,
                key=lambda x: x['metrics'].get('val_acc', 0.0),
                reverse=True
            )
        elif criterion == 'param_efficiency':
            sorted_ckpts = sorted(
                self.checkpoints,
                key=lambda x: x.get('param_efficiency', 0.0),
                reverse=True
            )
        elif criterion == 'ths':
            sorted_ckpts = sorted(
                self.checkpoints,
                key=lambda x: x['metrics'].get('ths', 0.0),
                reverse=True
            )
        else:
            raise ValueError(f"Unknown criterion: {criterion}")
        
        return sorted_ckpts[:top_k]
    
    def load_checkpoint(
        self,
        checkpoint_path: str,
        model: torch.nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None
    ) -> Dict:
        """
        Load a checkpoint.
        
        Args:
            checkpoint_path: Path to checkpoint file
            model: Model to load state into
            optimizer: Optional optimizer to load state into
            
        Returns:
            Checkpoint data dictionary
        """
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        
        model.load_state_dict(checkpoint['model_state_dict'])
        
        if optimizer is not None and 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        print(f"[CheckpointManager] Loaded checkpoint from {checkpoint_path}")
        print(f"  Epoch: {checkpoint['epoch']}")
        print(f"  Metrics: {checkpoint.get('metrics', {})}")
        
        return checkpoint
    
    def export_best_model(
        self,
        output_path: str,
        criterion: str = 'composite'
    ) -> Optional[str]:
        """
        Export the best model to a separate file.
        
        Args:
            output_path: Path to save the best model
            criterion: Selection criterion for "best"
            
        Returns:
            Output path if successful, None otherwise
        """
        best_ckpts = self.select_best_checkpoint(criterion, top_k=1)
        
        if not best_ckpts:
            print("[CheckpointManager] No checkpoints available for export")
            return None
        
        best_ckpt = best_ckpts[0]
        
        # Copy best checkpoint
        shutil.copy(best_ckpt['filepath'], output_path)
        
        print(f"[CheckpointManager] Best model exported to {output_path}")
        print(f"  Selected by: {criterion}")
        print(f"  Epoch: {best_ckpt['epoch']}")
        print(f"  Metrics: {best_ckpt['metrics']}")
        
        return output_path
    
    def print_report(self):
        """Print checkpoint management report."""
        if not self.checkpoints:
            print("\n[CheckpointManager] No checkpoints saved yet.")
            return
        
        print("\n" + "=" * 60)
        print("Checkpoint Management Report")
        print("=" * 60)
        print(f"Save Directory: {self.save_dir}")
        print(f"Total Checkpoints: {len(self.checkpoints)}")
        print(f"Save Interval: {self.checkpoint_interval} epochs")
        print(f"Max Checkpoints: {self.max_checkpoints}")
        
        print(f"\nMulti-objective Weights:")
        for metric, weight in self.metrics_weights.items():
            print(f"  {metric}: {weight:.2f}")
        
        # Show top checkpoints
        print(f"\nTop Checkpoints (by composite score):")
        best_ckpts = self.select_best_checkpoint('composite', top_k=3)
        
        for i, ckpt in enumerate(best_ckpts, 1):
            print(f"\n  {i}. Epoch {ckpt['epoch']}")
            print(f"     Composite Score: {ckpt.get('composite_score', 0.0):.4f}")
            print(f"     Val Accuracy: {ckpt['metrics'].get('val_acc', 0.0):.4f}")
            print(f"     Parameters: {ckpt['metrics'].get('total_params', 0):,}")
            print(f"     THS: {ckpt['metrics'].get('ths', 0.0):.4f}")
            print(f"     File: {Path(ckpt['filepath']).name}")
        
        print("=" * 60 + "\n")


__all__ = ['CheckpointManager']
