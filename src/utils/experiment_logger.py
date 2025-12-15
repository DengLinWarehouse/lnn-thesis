# -*- coding: utf-8 -*-
"""
实验数据记录器 (Experiment Logger)

统一的实验数据收集、记录和分析工具。
与监控模块 (monitoring) 协作，提供完整的训练数据记录。

功能：
1. 训练过程日志 (CSV)
2. 时间统计
3. 层级神经元变化追踪
4. 手术事件记录
5. Fisher熵追踪
6. 与监控模块集成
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
    实验数据记录器
    
    使用示例:
    ```python
    logger = ExperimentLogger(
        experiment_name="LNN_CIFAR10",
        save_dir="./experiments"
    )
    
    logger.start_experiment()
    
    for epoch in range(epochs):
        logger.start_epoch(epoch)
        # ... training ...
        logger.end_epoch(train_loss, train_acc, test_loss, test_acc, params=params)
        
        # 手术事件
        logger.log_surgery(epoch, step, pruned=100, grown=50)
    
    logger.save_final_report()
    ```
    """
    
    def __init__(
        self,
        experiment_name: str,
        save_dir: str = "./experiments",
        config: Optional[Dict] = None,
        auto_integrate_monitoring: bool = True
    ):
        """
        Args:
            experiment_name: 实验名称
            save_dir: 保存目录
            config: 实验配置字典
            auto_integrate_monitoring: 是否自动集成监控模块
        """
        self.experiment_name = experiment_name
        self.config = config or {}
        self.auto_integrate_monitoring = auto_integrate_monitoring
        
        # 创建实验目录
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.experiment_dir = Path(save_dir) / f"{experiment_name}_{timestamp}"
        self.experiment_dir.mkdir(parents=True, exist_ok=True)
        
        # 日志文件
        self.training_log_path = self.experiment_dir / "training_log.csv"
        self.surgery_log_path = self.experiment_dir / "surgery_log.csv"
        self.layer_log_path = self.experiment_dir / "layer_evolution.csv"
        self.metrics_log_path = self.experiment_dir / "topology_metrics.csv"
        self.config_path = self.experiment_dir / "config.json"
        self.report_path = self.experiment_dir / "final_report.json"
        
        # 内存中的数据存储
        self.training_history: List[Dict] = []
        self.surgery_events: List[Dict] = []
        self.layer_history: List[Dict] = []
        self.topology_metrics: List[Dict] = []
        self.batch_losses: List[float] = []
        
        # 时间统计
        self.experiment_start_time: Optional[float] = None
        self.epoch_start_time: Optional[float] = None
        self.epoch_times: List[float] = []
        self.total_training_time: float = 0.0
        
        # 初始参数量
        self.initial_params: Optional[int] = None
        
        # Fisher熵历史
        self.entropy_history: List[float] = []
        
        # 层级信息
        self.layer_sizes: Dict[str, List[int]] = defaultdict(list)
        
        # 监控模块引用 (可选)
        self.gradient_monitor = None
        self.mitosis_tracker = None
        self.topology_calculator = None
        
        # 初始化CSV文件
        self._init_csv_files()
        
        # 保存配置
        self._save_config()
        
        print(f"[ExperimentLogger] 实验目录: {self.experiment_dir}")
    
    def _init_csv_files(self):
        """初始化CSV日志文件"""
        # 训练日志
        with open(self.training_log_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            headers = [
                'Epoch', 'TrainLoss', 'TrainAcc', 'ValLoss', 'ValAcc',
                'Params', 'Compression', 'EpochTime', 'TotalTime',
                'Phase', 'FisherEntropy', 'THS', 'LR',
                'Pruned', 'Grown'
            ]
            writer.writerow(headers)
        
        # 手术日志
        with open(self.surgery_log_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            headers = [
                'Epoch', 'Step', 'TotalPruned', 'TotalGrown', 'NetChange',
                'ParamsBefore', 'ParamsAfter', 'Timestamp'
            ]
            writer.writerow(headers)
        
        # 拓扑度量日志
        with open(self.metrics_log_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            headers = [
                'Epoch', 'Step', 'FisherEntropy', 'LayerEntropy', 'THS',
                'MinGradFlow', 'AvgGradFlow', 'Timestamp'
            ]
            writer.writerow(headers)
    
    def _save_config(self):
        """保存实验配置"""
        config_data = {
            'experiment_name': self.experiment_name,
            'start_time': datetime.now().isoformat(),
            'config': self.config
        }
        with open(self.config_path, 'w', encoding='utf-8') as f:
            json.dump(config_data, f, indent=2, ensure_ascii=False)
    
    def set_initial_params(self, params: int):
        """设置初始参数量"""
        self.initial_params = params
        print(f"[ExperimentLogger] 初始参数量: {params:,}")
    
    def integrate_monitoring(
        self,
        gradient_monitor=None,
        mitosis_tracker=None,
        topology_calculator=None
    ):
        """
        集成监控模块
        
        Args:
            gradient_monitor: GradientFlowMonitor 实例
            mitosis_tracker: MitosisTracker 实例
            topology_calculator: TopologyMetricsCalculator 实例
        """
        self.gradient_monitor = gradient_monitor
        self.mitosis_tracker = mitosis_tracker
        self.topology_calculator = topology_calculator
        print("[ExperimentLogger] 已集成监控模块")
    
    def start_experiment(self):
        """开始实验计时"""
        self.experiment_start_time = time.time()
        print(f"[ExperimentLogger] 实验开始: {self.experiment_name}")
    
    def start_epoch(self, epoch: int):
        """开始一个epoch的计时"""
        self.epoch_start_time = time.time()
        self.batch_losses = []
    
    def log_batch(self, loss: float, step: Optional[int] = None):
        """记录batch的loss"""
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
    ):
        """记录拓扑度量"""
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
        
        # 写入CSV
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
    ):
        """结束一个epoch，记录所有指标"""
        epoch_time = time.time() - self.epoch_start_time if self.epoch_start_time else 0
        total_time = time.time() - self.experiment_start_time if self.experiment_start_time else 0
        
        self.epoch_times.append(epoch_time)
        self.total_training_time = total_time
        
        # 计算压缩比
        compression = 1.0
        if self.initial_params and params:
            compression = self.initial_params / params
        
        # Fisher熵
        if fisher_entropy is not None:
            self.entropy_history.append(fisher_entropy)
        
        # 记录到内存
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
        
        # 写入CSV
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
    ):
        """记录手术事件"""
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
        
        # 写入CSV
        with open(self.surgery_log_path, 'a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([
                epoch, step, pruned, grown, grown - pruned,
                params_before, params_after, event['timestamp']
            ])
        
        print(f"[Surgery] Epoch {epoch}, Step {step}: Pruned={pruned}, Grown={grown}, Net={grown-pruned}")
    
    def log_layer_sizes(self, epoch: int, layer_sizes: Dict[str, int]):
        """记录每层的神经元数量"""
        for name, size in layer_sizes.items():
            self.layer_sizes[name].append(size)
        
        # 记录到CSV
        record = {'epoch': epoch, 'timestamp': datetime.now().isoformat()}
        record.update(layer_sizes)
        self.layer_history.append(record)
        
        # 更新CSV头（如果需要）
        if len(self.layer_history) == 1:
            headers = ['Epoch', 'Timestamp'] + list(layer_sizes.keys())
            with open(self.layer_log_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(headers)
        
        # 写入数据
        with open(self.layer_log_path, 'a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            row = [epoch, record['timestamp']] + list(layer_sizes.values())
            writer.writerow(row)
    
    def get_summary(self) -> Dict[str, Any]:
        """获取实验摘要"""
        if not self.training_history:
            return {}
        
        final = self.training_history[-1]
        best_acc_record = max(self.training_history, key=lambda x: x['val_acc'])
        
        summary = {
            'experiment_name': self.experiment_name,
            'total_epochs': len(self.training_history),
            'total_training_time': self.total_training_time,
            'avg_epoch_time': np.mean(self.epoch_times) if self.epoch_times else 0,
            
            # 最终指标
            'final_train_acc': final['train_acc'],
            'final_val_acc': final['val_acc'],
            'final_train_loss': final['train_loss'],
            'final_val_loss': final['val_loss'],
            
            # 最佳指标
            'best_val_acc': best_acc_record['val_acc'],
            'best_val_acc_epoch': best_acc_record['epoch'],
            
            # 参数统计
            'initial_params': self.initial_params,
            'final_params': final['params'],
            'compression_ratio': final['compression'],
            
            # 进化统计
            'total_surgery_events': len(self.surgery_events),
            'total_pruned': sum(e['pruned'] for e in self.surgery_events),
            'total_grown': sum(e['grown'] for e in self.surgery_events),
            'final_entropy': self.entropy_history[-1] if self.entropy_history else 0,
        }
        
        return summary
    
    def save_final_report(self) -> str:
        """保存最终实验报告"""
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
        
        print(f"\n[ExperimentLogger] 实验报告已保存: {self.report_path}")
        self._print_summary(summary)
        
        return str(self.report_path)
    
    def _print_summary(self, summary: Dict):
        """打印实验摘要"""
        print("\n" + "="*60)
        print(f"实验总结: {summary.get('experiment_name', 'Unknown')}")
        print("="*60)
        print(f"总Epoch数: {summary.get('total_epochs', 0)}")
        print(f"总训练时间: {summary.get('total_training_time', 0):.2f}秒 ({summary.get('total_training_time', 0)/60:.2f}分钟)")
        print(f"平均Epoch时间: {summary.get('avg_epoch_time', 0):.2f}秒")
        print()
        print("性能指标:")
        print(f"  最终训练准确率: {summary.get('final_train_acc', 0):.2f}%")
        print(f"  最终验证准确率: {summary.get('final_val_acc', 0):.2f}%")
        print(f"  最佳验证准确率: {summary.get('best_val_acc', 0):.2f}% (Epoch {summary.get('best_val_acc_epoch', 0)})")
        print()
        print("模型规模:")
        print(f"  初始参数量: {summary.get('initial_params', 0):,}")
        print(f"  最终参数量: {summary.get('final_params', 0):,}")
        print(f"  压缩比: {summary.get('compression_ratio', 1):.2f}x")
        print()
        print("进化统计:")
        print(f"  手术次数: {summary.get('total_surgery_events', 0)}")
        print(f"  总剪枝数: {summary.get('total_pruned', 0)}")
        print(f"  总生长数: {summary.get('total_grown', 0)}")
        print("="*60 + "\n")


# 便捷函数
def create_logger(
    name: str,
    save_dir: str = "./experiments",
    config: Optional[Dict] = None
) -> ExperimentLogger:
    """创建实验记录器的便捷函数"""
    return ExperimentLogger(
        experiment_name=name,
        save_dir=save_dir,
        config=config
    )

