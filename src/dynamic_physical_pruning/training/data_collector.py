# -*- coding: utf-8 -*-
"""
EvolutionDataCollector - 进化数据收集器
=======================================

收集和存储训练过程中的所有关键数据。

创建日期: 2025-12-25
"""

import json
import time
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field, asdict
import torch


@dataclass
class EpochMetrics:
    """单个epoch的指标"""
    epoch: int
    phase: str  # 'warmup', 'exploration', 'convergence', 'finetuning'
    
    # 训练指标
    train_loss: float = 0.0
    train_acc: float = 0.0
    val_loss: float = 0.0
    val_acc: float = 0.0
    
    # 进化指标
    evolved: bool = False
    evolution_stats: Dict = field(default_factory=dict)
    
    # 稀疏度指标
    connection_sparsity: float = 0.0
    filter_sparsity: float = 0.0
    total_connections: int = 0
    total_parameters: int = 0
    
    # 进化率
    filter_prune_ratio: float = 0.0
    connection_prune_ratio: float = 0.0
    filter_grow_ratio: float = 0.0
    connection_grow_ratio: float = 0.0
    
    # 性能指标
    epoch_time: float = 0.0
    learning_rate: float = 0.0
    entropy: float = 0.0
    
    # 详细层统计（可选）
    layer_stats: Dict = field(default_factory=dict)


class EvolutionDataCollector:
    """
    进化数据收集器
    
    收集训练过程中的所有关键数据，支持保存和加载。
    
    Args:
        save_dir: 保存目录
        experiment_name: 实验名称
        model_type: 模型类型，主口径为 'dpp_unit'、'dpp_connection'、'dpp_hybrid'
    """
    
    def __init__(
        self,
        save_dir: str = './experiments',
        experiment_name: str = None,
        model_type: str = 'dpp_hybrid'
    ):
        self.save_dir = Path(save_dir)
        self.model_type = self._normalize_model_type(model_type)
        
        if experiment_name is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            experiment_name = f'{model_type}_{timestamp}'
        
        self.experiment_name = experiment_name
        self.experiment_dir = self.save_dir / experiment_name
        self.experiment_dir.mkdir(parents=True, exist_ok=True)
        
        # 数据存储
        self.epochs_data: List[EpochMetrics] = []
        self.config: Dict = {}
        self.start_time = time.time()
        
        # 最佳模型追踪
        self.best_val_acc = 0.0
        self.best_epoch = 0
        
        # 额外数据
        self.evolution_events: List[Dict] = []
        self.checkpoints: List[Dict] = []

    @staticmethod
    def _normalize_model_type(model_type: str) -> str:
        """
        归一化策略命名，避免旧 Life 口径与 DPPUnit 主口径混用导致记录歧义。
        """
        aliases = {
            'life': 'dpp_unit',
            'filter': 'dpp_unit',
            'unit': 'dpp_unit',
            'dpp_unit': 'dpp_unit',
            'sparse': 'dpp_connection',
            'connection': 'dpp_connection',
            'dpp_connection': 'dpp_connection',
            'unified': 'dpp_hybrid',
            'hybrid': 'dpp_hybrid',
            'dpp_hybrid': 'dpp_hybrid',
        }
        return aliases.get(model_type.lower(), model_type)
    
    def set_config(self, config: Dict):
        """设置实验配置"""
        self.config = config
        self._save_config()
    
    def _save_config(self):
        """保存配置"""
        config_path = self.experiment_dir / 'config.json'
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(self.config, f, indent=2, ensure_ascii=False)
    
    def log_epoch(self, metrics: EpochMetrics):
        """记录一个epoch的数据"""
        self.epochs_data.append(metrics)
        
        # 更新最佳模型
        if metrics.val_acc > self.best_val_acc:
            self.best_val_acc = metrics.val_acc
            self.best_epoch = metrics.epoch
        
        # 保存中间结果
        if len(self.epochs_data) % 10 == 0:
            self._save_data()
    
    def log_evolution_event(self, event: Dict):
        """记录进化事件"""
        event['timestamp'] = time.time() - self.start_time
        self.evolution_events.append(event)
    
    def log_checkpoint(self, epoch: int, path: str, metrics: Dict):
        """记录检查点"""
        self.checkpoints.append({
            'epoch': epoch,
            'path': path,
            'metrics': metrics,
            'timestamp': time.time() - self.start_time,
        })
    
    def _save_data(self):
        """保存所有数据"""
        # 保存epochs数据
        epochs_path = self.experiment_dir / 'epochs.json'
        epochs_list = [asdict(e) for e in self.epochs_data]
        with open(epochs_path, 'w', encoding='utf-8') as f:
            json.dump(epochs_list, f, indent=2, ensure_ascii=False)
        
        # 保存进化事件
        events_path = self.experiment_dir / 'evolution_events.json'
        with open(events_path, 'w', encoding='utf-8') as f:
            json.dump(self.evolution_events, f, indent=2, ensure_ascii=False)
        
        # 保存检查点信息
        checkpoints_path = self.experiment_dir / 'checkpoints.json'
        with open(checkpoints_path, 'w', encoding='utf-8') as f:
            json.dump(self.checkpoints, f, indent=2, ensure_ascii=False)
        
        # 保存摘要
        self._save_summary()
    
    def _save_summary(self):
        """保存实验摘要"""
        summary = {
            'experiment_name': self.experiment_name,
            'model_type': self.model_type,
            'total_epochs': len(self.epochs_data),
            'total_time': time.time() - self.start_time,
            'best_val_acc': self.best_val_acc,
            'best_epoch': self.best_epoch,
            'final_metrics': asdict(self.epochs_data[-1]) if self.epochs_data else {},
            'total_evolution_events': len(self.evolution_events),
        }
        
        if self.epochs_data:
            last = self.epochs_data[-1]
            summary['final_connection_sparsity'] = last.connection_sparsity
            summary['final_filter_sparsity'] = last.filter_sparsity
        
        summary_path = self.experiment_dir / 'summary.json'
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
    
    def finalize(self):
        """完成数据收集"""
        self._save_data()
        print(f"\n实验数据已保存至: {self.experiment_dir}")
        print(f"最佳验证准确率: {self.best_val_acc:.4f} (Epoch {self.best_epoch})")
    
    def get_metrics_df(self):
        """获取pandas DataFrame格式的指标数据"""
        try:
            import pandas as pd
            records = [asdict(e) for e in self.epochs_data]
            return pd.DataFrame(records)
        except ImportError:
            print("Warning: pandas not installed, returning list instead")
            return [asdict(e) for e in self.epochs_data]
    
    def get_sparsity_history(self) -> Dict[str, List[float]]:
        """获取稀疏度历史"""
        return {
            'epochs': [e.epoch for e in self.epochs_data],
            'connection_sparsity': [e.connection_sparsity for e in self.epochs_data],
            'filter_sparsity': [e.filter_sparsity for e in self.epochs_data],
        }
    
    def get_accuracy_history(self) -> Dict[str, List[float]]:
        """获取准确率历史"""
        return {
            'epochs': [e.epoch for e in self.epochs_data],
            'train_acc': [e.train_acc for e in self.epochs_data],
            'val_acc': [e.val_acc for e in self.epochs_data],
        }
    
    def get_loss_history(self) -> Dict[str, List[float]]:
        """获取损失历史"""
        return {
            'epochs': [e.epoch for e in self.epochs_data],
            'train_loss': [e.train_loss for e in self.epochs_data],
            'val_loss': [e.val_loss for e in self.epochs_data],
        }
    
    @classmethod
    def load(cls, experiment_dir: str) -> 'EvolutionDataCollector':
        """从目录加载数据收集器"""
        experiment_dir = Path(experiment_dir)
        
        # 加载配置
        config_path = experiment_dir / 'config.json'
        if config_path.exists():
            with open(config_path, 'r', encoding='utf-8') as f:
                config = json.load(f)
        else:
            config = {}
        
        collector = cls(
            save_dir=experiment_dir.parent,
            experiment_name=experiment_dir.name,
            model_type=config.get('model_type', 'dpp_hybrid')
        )
        collector.config = config
        
        # 加载epochs数据
        epochs_path = experiment_dir / 'epochs.json'
        if epochs_path.exists():
            with open(epochs_path, 'r', encoding='utf-8') as f:
                epochs_list = json.load(f)
            collector.epochs_data = [
                EpochMetrics(**e) for e in epochs_list
            ]
        
        # 加载进化事件
        events_path = experiment_dir / 'evolution_events.json'
        if events_path.exists():
            with open(events_path, 'r', encoding='utf-8') as f:
                collector.evolution_events = json.load(f)
        
        # 加载检查点
        checkpoints_path = experiment_dir / 'checkpoints.json'
        if checkpoints_path.exists():
            with open(checkpoints_path, 'r', encoding='utf-8') as f:
                collector.checkpoints = json.load(f)
        
        return collector

