"""
Experiment Logger
=================

Unified experiment data collection, recording, and analysis tool.
Integrates with monitoring modules to provide complete training data recording.

Features:
    1. Training log (CSV)
    2. Time statistics
    3. Per-layer neuron evolution tracking
    4. Surgery event recording
    5. Fisher entropy tracking
    6. Monitoring module integration

Example:
    >>> logger = ExperimentLogger(
    ...     experiment_name="LNN_CIFAR10",
    ...     save_dir="./experiments"
    ... )
    >>> 
    >>> logger.start_experiment()
    >>> 
    >>> for epoch in range(epochs):
    ...     logger.start_epoch(epoch)
    ...     # ... training ...
    ...     logger.end_epoch(train_loss, train_acc, val_loss, val_acc, params=params)
    ...     
    ...     # Surgery events
    ...     logger.log_surgery(epoch, step, pruned=100, grown=50, ...)
    >>> 
    >>> logger.save_final_report()
"""

import os
import csv
import json
import time
from datetime import datetime
from typing import Dict, List, Optional, Any, Union
from pathlib import Path
from collections import defaultdict
import numpy as np

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class ExperimentLogger:
    """
    Experiment data logger for LNN training.
    
    Attributes:
        experiment_name: Name of the experiment
        experiment_dir: Directory where logs are saved
        training_history: In-memory training record
        surgery_events: List of surgery events
    
    Example:
        >>> logger = ExperimentLogger("my_experiment", "./logs")
        >>> logger.start_experiment()
        >>> 
        >>> for epoch in range(10):
        ...     logger.start_epoch(epoch)
        ...     # training loop
        ...     logger.end_epoch(epoch, train_loss, train_acc, val_loss, val_acc)
        >>> 
        >>> logger.save_final_report()
    """
    
    def __init__(
        self,
        experiment_name: str,
        save_dir: str = "./experiments",
        config: Optional[Dict] = None,
        auto_integrate_monitoring: bool = True
    ):
        """
        Initialize the experiment logger.
        
        Args:
            experiment_name: Name for this experiment
            save_dir: Base directory for saving logs
            config: Experiment configuration dictionary
            auto_integrate_monitoring: Whether to auto-integrate monitoring modules
        """
        self.experiment_name = experiment_name
        self.config = config or {}
        self.auto_integrate_monitoring = auto_integrate_monitoring
        
        # Create experiment directory with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.experiment_dir = Path(save_dir) / f"{experiment_name}_{timestamp}"
        self.experiment_dir.mkdir(parents=True, exist_ok=True)
        
        # Log file paths
        self.training_log_path = self.experiment_dir / "training_log.csv"
        self.surgery_log_path = self.experiment_dir / "surgery_log.csv"
        self.layer_log_path = self.experiment_dir / "layer_evolution.csv"
        self.metrics_log_path = self.experiment_dir / "topology_metrics.csv"
        self.config_path = self.experiment_dir / "config.json"
        self.report_path = self.experiment_dir / "final_report.json"
        
        # In-memory data storage
        self.training_history: List[Dict] = []
        self.surgery_events: List[Dict] = []
        self.layer_history: List[Dict] = []
        self.topology_metrics: List[Dict] = []
        self.batch_losses: List[float] = []
        
        # Time statistics
        self.experiment_start_time: Optional[float] = None
        self.epoch_start_time: Optional[float] = None
        self.epoch_times: List[float] = []
        self.total_training_time: float = 0.0
        
        # Initial parameters
        self.initial_params: Optional[int] = None
        
        # Fisher entropy history
        self.entropy_history: List[float] = []
        
        # Per-layer info
        self.layer_sizes: Dict[str, List[int]] = defaultdict(list)
        
        # Monitoring module references (optional)
        self.gradient_monitor = None
        self.mitosis_tracker = None
        self.topology_calculator = None
        
        # Initialize CSV files
        self._init_csv_files()
        
        # Save config
        self._save_config()
        
        print(f"[ExperimentLogger] Experiment directory: {self.experiment_dir}")
    
    def _init_csv_files(self) -> None:
        """Initialize CSV log files with headers."""
        # Training log
        with open(self.training_log_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            headers = [
                'Epoch', 'TrainLoss', 'TrainAcc', 'ValLoss', 'ValAcc',
                'Params', 'Compression', 'EpochTime', 'TotalTime',
                'Phase', 'FisherEntropy', 'THS', 'LR',
                'Pruned', 'Grown'
            ]
            writer.writerow(headers)
        
        # Surgery log
        with open(self.surgery_log_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            headers = [
                'Epoch', 'Step', 'TotalPruned', 'TotalGrown', 'NetChange',
                'ParamsBefore', 'ParamsAfter', 'Timestamp'
            ]
            writer.writerow(headers)
        
        # Topology metrics log
        with open(self.metrics_log_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            headers = [
                'Epoch', 'Step', 'FisherEntropy', 'LayerEntropy', 'THS',
                'MinGradFlow', 'AvgGradFlow', 'Timestamp'
            ]
            writer.writerow(headers)
    
    def _save_config(self) -> None:
        """Save experiment configuration."""
        config_data = {
            'experiment_name': self.experiment_name,
            'start_time': datetime.now().isoformat(),
            'config': self.config
        }
        with open(self.config_path, 'w', encoding='utf-8') as f:
            json.dump(config_data, f, indent=2, ensure_ascii=False)
    
    def set_initial_params(self, params: int) -> None:
        """Set initial parameter count for compression ratio calculation."""
        self.initial_params = params
        print(f"[ExperimentLogger] Initial parameters: {params:,}")
    
    def integrate_monitoring(
        self,
        gradient_monitor=None,
        mitosis_tracker=None,
        topology_calculator=None
    ) -> None:
        """
        Integrate monitoring modules for automatic metric collection.
        
        Args:
            gradient_monitor: GradientFlowMonitor instance
            mitosis_tracker: MitosisTracker instance
            topology_calculator: TopologyMetricsCalculator instance
        """
        self.gradient_monitor = gradient_monitor
        self.mitosis_tracker = mitosis_tracker
        self.topology_calculator = topology_calculator
        print("[ExperimentLogger] Monitoring modules integrated")
    
    def start_experiment(self) -> None:
        """Start experiment timer."""
        self.experiment_start_time = time.time()
        print(f"[ExperimentLogger] Experiment started: {self.experiment_name}")
    
    def start_epoch(self, epoch: int) -> None:
        """Start timing for an epoch."""
        self.epoch_start_time = time.time()
        self.batch_losses = []
    
    def log_batch(self, loss: float, step: Optional[int] = None) -> None:
        """Log batch loss."""
        self.batch_losses.append(loss)
    
    def log_topology_metrics(
        self,
        epoch: int,
        step: int,
        fisher_entropy: float = 0.0,
        layer_entropy: float = 0.0,
        ths: float = 0.0,
        min_grad_flow: float = 0.0,
        avg_grad_flow: float = 0.0
    ) -> None:
        """Record topology metrics."""
        metrics = {
            'epoch': epoch,
            'step': step,
            'fisher_entropy': fisher_entropy,
            'layer_entropy': layer_entropy,
            'ths': ths,
            'min_grad_flow': min_grad_flow,
            'avg_grad_flow': avg_grad_flow,
            'timestamp': datetime.now().isoformat()
        }
        
        self.topology_metrics.append(metrics)
        
        # Write to CSV
        with open(self.metrics_log_path, 'a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([
                epoch, step, fisher_entropy, layer_entropy, ths,
                min_grad_flow, avg_grad_flow, metrics['timestamp']
            ])
    
    def end_epoch(
        self,
        epoch: int,
        train_loss: float,
        train_acc: float,
        val_loss: float,
        val_acc: float,
        params: Optional[int] = None,
        phase: str = "training",
        fisher_entropy: Optional[float] = None,
        ths: Optional[float] = None,
        lr: Optional[float] = None,
        epoch_pruned: int = 0,
        epoch_grown: int = 0,
        extra_metrics: Optional[Dict] = None
    ) -> None:
        """
        End an epoch and record all metrics.
        
        Args:
            epoch: Current epoch number
            train_loss: Training loss
            train_acc: Training accuracy (%)
            val_loss: Validation loss
            val_acc: Validation accuracy (%)
            params: Current parameter count
            phase: Training phase name
            fisher_entropy: Current Fisher entropy
            ths: Topology Health Score
            lr: Current learning rate
            epoch_pruned: Neurons pruned this epoch
            epoch_grown: Neurons grown this epoch
            extra_metrics: Additional custom metrics
        """
        epoch_time = time.time() - self.epoch_start_time if self.epoch_start_time else 0
        total_time = time.time() - self.experiment_start_time if self.experiment_start_time else 0
        
        self.epoch_times.append(epoch_time)
        self.total_training_time = total_time
        
        # Calculate compression ratio
        compression = 1.0
        if self.initial_params and params:
            compression = self.initial_params / params
        
        # Track Fisher entropy
        if fisher_entropy is not None:
            self.entropy_history.append(fisher_entropy)
        
        # Record to memory
        record = {
            'epoch': epoch,
            'train_loss': train_loss,
            'train_acc': train_acc,
            'val_loss': val_loss,
            'val_acc': val_acc,
            'params': params or 0,
            'compression': compression,
            'epoch_time': epoch_time,
            'total_time': total_time,
            'phase': phase,
            'fisher_entropy': fisher_entropy or 0.0,
            'ths': ths or 0.0,
            'lr': lr or 0.0,
            'epoch_pruned': epoch_pruned,
            'epoch_grown': epoch_grown
        }
        
        if extra_metrics:
            record.update(extra_metrics)
        
        self.training_history.append(record)
        
        # Write to CSV
        with open(self.training_log_path, 'a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([
                epoch, train_loss, train_acc, val_loss, val_acc,
                params or 0, f"{compression:.4f}", f"{epoch_time:.2f}",
                f"{total_time:.2f}", phase, fisher_entropy or 0.0,
                ths or 0.0, lr or 0.0, epoch_pruned, epoch_grown
            ])
    
    def log_surgery(
        self,
        epoch: int,
        step: int,
        pruned: int,
        grown: int,
        params_before: int,
        params_after: int,
        layer_details: Optional[Dict[str, int]] = None
    ) -> None:
        """
        Log a surgery event.
        
        Args:
            epoch: Current epoch
            step: Current step
            pruned: Total neurons pruned
            grown: Total neurons grown
            params_before: Parameters before surgery
            params_after: Parameters after surgery
            layer_details: Per-layer pruning/growth details
        """
        event = {
            'epoch': epoch,
            'step': step,
            'pruned': pruned,
            'grown': grown,
            'net_change': grown - pruned,
            'params_before': params_before,
            'params_after': params_after,
            'timestamp': datetime.now().isoformat(),
            'layer_details': layer_details or {}
        }
        
        self.surgery_events.append(event)
        
        # Write to CSV
        with open(self.surgery_log_path, 'a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([
                epoch, step, pruned, grown, grown - pruned,
                params_before, params_after, event['timestamp']
            ])
        
        print(f"[Surgery] Epoch {epoch}, Step {step}: Pruned={pruned}, Grown={grown}, Net={grown-pruned}")
    
    def log_layer_sizes(self, epoch: int, layer_sizes: Dict[str, int]) -> None:
        """
        Record per-layer neuron counts.
        
        Args:
            epoch: Current epoch
            layer_sizes: Dict mapping layer names to neuron counts
        """
        for name, size in layer_sizes.items():
            self.layer_sizes[name].append(size)
        
        # Record to memory
        record = {'epoch': epoch, 'timestamp': datetime.now().isoformat()}
        record.update(layer_sizes)
        self.layer_history.append(record)
        
        # Update CSV header if first record
        if len(self.layer_history) == 1:
            headers = ['Epoch', 'Timestamp'] + list(layer_sizes.keys())
            with open(self.layer_log_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(headers)
        
        # Write data
        with open(self.layer_log_path, 'a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            row = [epoch, record['timestamp']] + list(layer_sizes.values())
            writer.writerow(row)
    
    def get_summary(self) -> Dict[str, Any]:
        """
        Get experiment summary statistics.
        
        Returns:
            Dictionary with experiment summary
        """
        if not self.training_history:
            return {}
        
        final = self.training_history[-1]
        best_acc_record = max(self.training_history, key=lambda x: x['val_acc'])
        
        summary = {
            'experiment_name': self.experiment_name,
            'total_epochs': len(self.training_history),
            'total_training_time': self.total_training_time,
            'avg_epoch_time': np.mean(self.epoch_times) if self.epoch_times else 0,
            
            # Final metrics
            'final_train_acc': final['train_acc'],
            'final_val_acc': final['val_acc'],
            'final_train_loss': final['train_loss'],
            'final_val_loss': final['val_loss'],
            
            # Best metrics
            'best_val_acc': best_acc_record['val_acc'],
            'best_val_acc_epoch': best_acc_record['epoch'],
            
            # Parameter statistics
            'initial_params': self.initial_params,
            'final_params': final['params'],
            'compression_ratio': final['compression'],
            
            # Evolution statistics
            'total_surgery_events': len(self.surgery_events),
            'total_pruned': sum(e['pruned'] for e in self.surgery_events),
            'total_grown': sum(e['grown'] for e in self.surgery_events),
            'final_entropy': self.entropy_history[-1] if self.entropy_history else 0,
        }
        
        return summary
    
    def save_final_report(self) -> str:
        """
        Save final experiment report.
        
        Returns:
            Path to the saved report file
        """
        summary = self.get_summary()
        
        report = {
            'summary': summary,
            'training_history': self.training_history,
            'surgery_events': self.surgery_events,
            'config': self.config,
            'files': {
                'training_log': str(self.training_log_path),
                'surgery_log': str(self.surgery_log_path),
                'layer_log': str(self.layer_log_path),
                'metrics_log': str(self.metrics_log_path),
            }
        }
        
        with open(self.report_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        print(f"\n[ExperimentLogger] Report saved: {self.report_path}")
        self._print_summary(summary)
        
        return str(self.report_path)
    
    def _print_summary(self, summary: Dict) -> None:
        """Print experiment summary to console."""
        print("\n" + "="*60)
        print(f"Experiment Summary: {summary.get('experiment_name', 'Unknown')}")
        print("="*60)
        print(f"Total Epochs: {summary.get('total_epochs', 0)}")
        print(f"Total Training Time: {summary.get('total_training_time', 0):.2f}s ({summary.get('total_training_time', 0)/60:.2f}min)")
        print(f"Average Epoch Time: {summary.get('avg_epoch_time', 0):.2f}s")
        print()
        print("Performance Metrics:")
        print(f"  Final Train Accuracy: {summary.get('final_train_acc', 0):.2f}%")
        print(f"  Final Val Accuracy: {summary.get('final_val_acc', 0):.2f}%")
        print(f"  Best Val Accuracy: {summary.get('best_val_acc', 0):.2f}% (Epoch {summary.get('best_val_acc_epoch', 0)})")
        print()
        print("Model Size:")
        print(f"  Initial Parameters: {summary.get('initial_params', 0):,}")
        print(f"  Final Parameters: {summary.get('final_params', 0):,}")
        print(f"  Compression Ratio: {summary.get('compression_ratio', 1):.2f}x")
        print()
        print("Evolution Statistics:")
        print(f"  Surgery Events: {summary.get('total_surgery_events', 0)}")
        print(f"  Total Pruned: {summary.get('total_pruned', 0)}")
        print(f"  Total Grown: {summary.get('total_grown', 0)}")
        print("="*60 + "\n")


def create_logger(
    name: str,
    save_dir: str = "./experiments",
    config: Optional[Dict] = None
) -> ExperimentLogger:
    """
    Convenience function to create an experiment logger.
    
    Args:
        name: Experiment name
        save_dir: Save directory
        config: Configuration dictionary
        
    Returns:
        ExperimentLogger instance
    """
    return ExperimentLogger(
        experiment_name=name,
        save_dir=save_dir,
        config=config
    )
