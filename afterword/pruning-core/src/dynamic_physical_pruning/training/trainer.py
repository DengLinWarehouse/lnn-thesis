# -*- coding: utf-8 -*-
"""
DynamicPruningTrainer - DPP模型训练器
==========================

统一的DPP模型训练接口。

创建日期: 2025-12-25
"""

import os
import time
import math
from pathlib import Path
from typing import Dict, Optional, Tuple, Any, Callable
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler
from torch.utils.data import DataLoader

from ..schedulers.evolution_scheduler import AdaptiveEvolutionScheduler, EvolutionManager
from .data_collector import EvolutionDataCollector, EpochMetrics


class EarlyStopping:
    """
    早停机制
    
    当验证指标连续若干个epoch没有改善时停止训练。
    
    Args:
        patience: 容忍的epoch数
        min_delta: 最小改善阈值
        mode: 'min' (损失) 或 'max' (准确率)
        restore_best: 是否恢复最佳权重
    """
    
    def __init__(
        self,
        patience: int = 10,
        min_delta: float = 0.001,
        mode: str = 'max',
        restore_best: bool = True
    ):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.restore_best = restore_best
        
        self.best_score = None
        self.counter = 0
        self.best_weights = None
        self.stopped_epoch = 0
        self.early_stop = False
    
    def __call__(self, score: float, model: nn.Module) -> bool:
        """
        检查是否应该早停
        
        Args:
            score: 当前指标值
            model: 模型
            
        Returns:
            是否应该停止
        """
        if self.best_score is None:
            self.best_score = score
            self._save_weights(model)
            return False
        
        if self.mode == 'max':
            improved = score > self.best_score + self.min_delta
        else:
            improved = score < self.best_score - self.min_delta
        
        if improved:
            self.best_score = score
            self._save_weights(model)
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
                return True
        
        return False
    
    def _save_weights(self, model: nn.Module):
        """保存最佳权重"""
        if self.restore_best:
            self.best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    
    def restore(self, model: nn.Module):
        """恢复最佳权重"""
        if self.restore_best and self.best_weights is not None:
            model.load_state_dict(self.best_weights)


class DynamicPruningTrainer:
    """
    DPP模型训练器
    
    支持三种进化策略的统一训练接口。
    
    Args:
        model: DPP模型 (DPPUnitResNet50, DPPConnectionResNet50, DPPHybridResNet50)
        optimizer: 优化器
        criterion: 损失函数
        train_loader: 训练数据加载器
        val_loader: 验证数据加载器
        evolution_scheduler: 进化调度器
        lr_scheduler: 学习率调度器（可选）
        model_type: 模型类型，主口径为 'dpp_unit'、'dpp_connection'、'dpp_hybrid'
        device: 计算设备
        save_dir: 保存目录
        experiment_name: 实验名称
        early_stopping_patience: 早停耐心值（0表示禁用）
    """
    
    def __init__(
        self,
        model: nn.Module,
        optimizer: Optimizer,
        criterion: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        evolution_scheduler: AdaptiveEvolutionScheduler,
        lr_scheduler: Optional[_LRScheduler] = None,
        model_type: str = 'dpp_hybrid',
        device: str = 'cuda',
        save_dir: str = './experiments',
        experiment_name: str = None,
        early_stopping_patience: int = 0,
        evolution_config: Optional[Dict[str, Any]] = None,
        evolution_enabled: bool = True
    ):
        self.model = model.to(device)
        self.optimizer = optimizer
        self.criterion = criterion
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.lr_scheduler = lr_scheduler
        self.model_type = model_type
        self.record_model_type = EvolutionDataCollector._normalize_model_type(model_type)
        self.device = device
        self.save_dir = Path(save_dir)
        self.evolution_config = evolution_config or {}
        self.evolution_config.setdefault('enabled', evolution_enabled)
        self.stop_reason = None

        # 早停机制
        self.early_stopping = None
        if early_stopping_patience > 0:
            self.early_stopping = EarlyStopping(
                patience=early_stopping_patience,
                mode='max',  # 监控验证准确率
                min_delta=0.001,
                restore_best=True
            )
        
        # 进化管理器
        self.evolution_manager = EvolutionManager(
            model=model,
            optimizer=optimizer,
            scheduler=evolution_scheduler,
            model_type=model_type,
            evolution_config=self.evolution_config,
        )
        
        # 数据收集器
        self.data_collector = EvolutionDataCollector(
            save_dir=save_dir,
            experiment_name=experiment_name,
            model_type=self.record_model_type
        )
        
        # 挂载重要性钩子
        self.model.attach_importance_hooks()
        
        # 状态
        self.current_epoch = 0
        self.best_val_acc = 0.0
        self.best_model_path = None
    
    def train_epoch(self) -> Tuple[float, float]:
        """训练一个epoch"""
        self.model.train()
        
        total_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(self.train_loader, desc=f'Epoch {self.current_epoch} [Train]')
        
        for images, labels in pbar:
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100.*correct/total:.2f}%'
            })
        
        avg_loss = total_loss / len(self.train_loader)
        accuracy = correct / total
        
        return avg_loss, accuracy
    
    @torch.no_grad()
    def validate(self) -> Tuple[float, float]:
        """验证"""
        self.model.eval()
        
        total_loss = 0.0
        correct = 0
        total = 0
        
        for images, labels in self.val_loader:
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
        
        avg_loss = total_loss / len(self.val_loader)
        accuracy = correct / total
        
        return avg_loss, accuracy
    
    def compute_entropy(self) -> float:
        """计算模型输出熵"""
        return self.evolution_manager.scheduler.compute_entropy(
            self.model, self.val_loader, self.device, max_batches=10
        )

    def _should_stop_for_invalid_metrics(self, epoch: int, phase: str, *values: float) -> bool:
        if not self.evolution_config.get('protection', {}).get('nan_early_stop', True):
            return False
        if all(math.isfinite(float(value)) for value in values if value is not None):
            return False

        self.stop_reason = 'nan_or_inf_detected'
        self.data_collector.log_evolution_event({
            'epoch': epoch,
            'phase': phase,
            'event_type': 'training_stopped',
            'protection_reason': self.stop_reason,
        })
        return True

    def _log_evolution_event(self, epoch: int, phase: str, evolution_stats: Dict, val_acc: float):
        sparsity_stats = self.model.get_sparsity_stats() if hasattr(self.model, 'get_sparsity_stats') else {}
        self.data_collector.log_evolution_event({
            'epoch': epoch,
            'phase': phase,
            'event_type': 'evolution' if evolution_stats.get('evolved', False) else 'evolution_skipped',
            'skip_reason': evolution_stats.get('skip_reason'),
            'protection_events': evolution_stats.get('protection_events', []),
            'connection_sparsity': sparsity_stats.get('connection_sparsity', sparsity_stats.get('sparsity', 0.0)),
            'filter_sparsity': sparsity_stats.get('filter_sparsity', 0.0),
            'val_acc': val_acc,
            'rates_before': evolution_stats.get('rates_before_protection', {}),
            'rates_after': evolution_stats.get('rates', {}),
        })

    def train(self, num_epochs: int, save_best: bool = True,
              save_every: int = 10) -> Dict:
        """
        完整训练流程
        
        Args:
            num_epochs: 训练轮数
            save_best: 是否保存最佳模型
            save_every: 每隔多少epoch保存一次
        
        Returns:
            训练统计信息
        """
        # 保存配置
        self.data_collector.set_config({
            'model_type': self.record_model_type,
            'num_epochs': num_epochs,
            'optimizer': type(self.optimizer).__name__,
            'criterion': type(self.criterion).__name__,
            'device': self.device,
            'scheduler_info': self.evolution_manager.scheduler.get_schedule_info(),
            'evolution': self.evolution_config,
        })
        
        print(f"\n{'='*60}")
        print(f"开始训练 {self.record_model_type.upper()} {self.model.__class__.__name__}")
        print(f"总轮数: {num_epochs}")
        print(f"设备: {self.device}")
        print(f"{'='*60}\n")
        
        for epoch in range(num_epochs):
            self.current_epoch = epoch
            epoch_start = time.time()
            
            # 获取当前阶段
            phase = self.evolution_manager.scheduler.get_phase(epoch)
            
            # 训练
            train_loss, train_acc = self.train_epoch()
            
            # 验证
            val_loss, val_acc = self.validate()
            
            # 学习率调度
            current_lr = self.optimizer.param_groups[0]['lr']
            if self.lr_scheduler is not None:
                self.lr_scheduler.step()
            
            # 计算熵（用于精调期）
            entropy = self.compute_entropy() if phase == 'finetuning' else 0.5

            if self._should_stop_for_invalid_metrics(epoch, phase, train_loss, val_loss, val_acc, entropy):
                break

            # 进化
            evolution_stats = self.evolution_manager.evolve(
                entropy,
                val_acc=val_acc,
                train_loss=train_loss,
                val_loss=val_loss,
            )
            self._log_evolution_event(epoch, phase, evolution_stats, val_acc)
            
            # 进化后清理显存，防止内存泄漏导致卡死
            if evolution_stats.get('evolved', False):
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            
            # 获取稀疏度
            sparsity_stats = self.model.get_sparsity_stats() if hasattr(self.model, 'get_sparsity_stats') else {}
            
            # 获取进化率
            rates = self.evolution_manager.scheduler.get_rates(epoch)
            
            # 记录指标
            epoch_time = time.time() - epoch_start
            metrics = EpochMetrics(
                epoch=epoch,
                phase=phase,
                train_loss=train_loss,
                train_acc=train_acc,
                val_loss=val_loss,
                val_acc=val_acc,
                evolved=evolution_stats.get('evolved', False),
                evolution_stats=evolution_stats,
                connection_sparsity=sparsity_stats.get('connection_sparsity', sparsity_stats.get('sparsity', 0.0)),
                filter_sparsity=sparsity_stats.get('filter_sparsity', 0.0),
                total_connections=sparsity_stats.get('total_connections', 0),
                total_parameters=sparsity_stats.get('current_params', 0),
                filter_prune_ratio=rates.filter_prune_ratio,
                connection_prune_ratio=rates.connection_prune_ratio,
                filter_grow_ratio=rates.filter_grow_ratio,
                connection_grow_ratio=rates.connection_grow_ratio,
                epoch_time=epoch_time,
                learning_rate=current_lr,
                entropy=entropy,
            )
            
            self.data_collector.log_epoch(metrics)
            
            # 打印进度
            self._print_epoch_summary(metrics, evolution_stats)
            
            # 保存最佳模型
            if save_best and val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.best_model_path = self.save_model('best')
                print(f"  ★ 新的最佳模型! Val Acc: {val_acc:.4f}")
            
            # 定期保存
            if save_every > 0 and (epoch + 1) % save_every == 0:
                self.save_model(f'epoch_{epoch}')
            
            # 早停检查
            if self.early_stopping is not None:
                if self.early_stopping(val_acc, self.model):
                    print(f"\n⏹ 早停触发! 验证准确率连续 {self.early_stopping.patience} 个epoch未改善")
                    print(f"  最佳验证准确率: {self.early_stopping.best_score:.4f}")
                    # 恢复最佳权重
                    self.early_stopping.restore(self.model)
                    break
        
        # 保存最终模型
        self.save_model('final')
        
        # 完成数据收集
        self.data_collector.finalize()
        
        # 移除钩子
        self.model.detach_importance_hooks()
        
        return self._get_training_summary()
    
    def _print_epoch_summary(self, metrics: EpochMetrics, evolution_stats: Dict):
        """打印epoch摘要"""
        evolved_str = "✓" if metrics.evolved else "✗"
        
        print(f"\nEpoch {metrics.epoch:3d} [{metrics.phase:12s}] | "
              f"Train: {metrics.train_loss:.4f}/{metrics.train_acc:.4f} | "
              f"Val: {metrics.val_loss:.4f}/{metrics.val_acc:.4f} | "
              f"LR: {metrics.learning_rate:.6f} | "
              f"Evolved: {evolved_str}")
        
        if metrics.evolved:
            conn_sp = metrics.connection_sparsity
            filt_sp = metrics.filter_sparsity
            print(f"  进化: 连接稀疏度={conn_sp:.1%}, Filter稀疏度={filt_sp:.1%}")
            print(f"  剪枝率: filter={metrics.filter_prune_ratio:.3f}, conn={metrics.connection_prune_ratio:.3f}")
    
    def save_model(self, name: str) -> str:
        """保存模型"""
        save_path = self.data_collector.experiment_dir / f'{name}.pth'
        
        state = {
            'epoch': self.current_epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.evolution_manager.scheduler.state_dict(),
            'best_val_acc': self.best_val_acc,
            'model_type': self.record_model_type,
        }
        
        if self.lr_scheduler is not None:
            state['lr_scheduler_state_dict'] = self.lr_scheduler.state_dict()
        
        torch.save(state, save_path)
        
        self.data_collector.log_checkpoint(
            epoch=self.current_epoch,
            path=str(save_path),
            metrics={'val_acc': self.best_val_acc}
        )
        
        return str(save_path)
    
    def load_checkpoint(self, path: str):
        """加载检查点"""
        state = torch.load(path, map_location=self.device)
        
        self.model.load_state_dict(state['model_state_dict'])
        self.optimizer.load_state_dict(state['optimizer_state_dict'])
        self.evolution_manager.scheduler.load_state_dict(state['scheduler_state_dict'])
        self.current_epoch = state['epoch']
        self.best_val_acc = state['best_val_acc']
        
        if self.lr_scheduler is not None and 'lr_scheduler_state_dict' in state:
            self.lr_scheduler.load_state_dict(state['lr_scheduler_state_dict'])
    
    def _get_training_summary(self) -> Dict:
        """获取训练摘要"""
        return {
            'model_type': self.record_model_type,
            'total_epochs': self.current_epoch + 1,
            'best_val_acc': self.best_val_acc,
            'best_model_path': self.best_model_path,
            'experiment_dir': str(self.data_collector.experiment_dir),
            'final_sparsity': self.model.get_sparsity_stats() if hasattr(self.model, 'get_sparsity_stats') else {},
            'stop_reason': self.stop_reason,
        }


def create_trainer(
    model_type: str,
    num_classes: int = 2,
    in_channels: int = 3,
    train_loader: DataLoader = None,
    val_loader: DataLoader = None,
    num_epochs: int = 100,
    learning_rate: float = 0.001,
    device: str = 'cuda',
    save_dir: str = './experiments',
    experiment_name: str = None,
    **kwargs
) -> DynamicPruningTrainer:
    """
    创建DPP训练器的便捷函数
    
    Args:
        model_type: 模型类型，主口径为 'dpp_unit'、'dpp_connection'、'dpp_hybrid'
        num_classes: 分类数
        in_channels: 输入通道数
        train_loader: 训练数据加载器
        val_loader: 验证数据加载器
        num_epochs: 训练轮数
        learning_rate: 学习率
        device: 设备
        save_dir: 保存目录
        experiment_name: 实验名称
    """
    from ..networks import DPPUnitResNet50, DPPConnectionResNet50, DPPHybridResNet50
    
    # 创建模型：主口径使用 dpp_*，旧 life/sparse/unified 仅作为兼容别名。
    model_aliases = {
        'life': 'dpp_unit',
        'unit': 'dpp_unit',
        'dpp_unit': 'dpp_unit',
        'sparse': 'dpp_connection',
        'connection': 'dpp_connection',
        'dpp_connection': 'dpp_connection',
        'unified': 'dpp_hybrid',
        'hybrid': 'dpp_hybrid',
        'dpp_hybrid': 'dpp_hybrid',
    }
    normalized_model_type = model_aliases.get(model_type)
    if normalized_model_type == 'dpp_unit':
        model = DPPUnitResNet50(num_classes=num_classes, in_channels=in_channels)
    elif normalized_model_type == 'dpp_connection':
        model = DPPConnectionResNet50(num_classes=num_classes, in_channels=in_channels)
    elif normalized_model_type == 'dpp_hybrid':
        model = DPPHybridResNet50(num_classes=num_classes, in_channels=in_channels)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    # 创建优化器
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    
    # 创建损失函数
    criterion = nn.CrossEntropyLoss()
    
    evolution_config = kwargs.get('evolution_config') or {}
    training_config = kwargs.get('training_config') or {}
    warmup_cfg = training_config.get('warmup', {}) if isinstance(training_config, dict) else {}
    cooldown_cfg = training_config.get('cooldown', {}) if isinstance(training_config, dict) else {}
    warmup_epochs = kwargs.get('warmup_epochs', warmup_cfg.get('epochs', 5) if warmup_cfg.get('enabled', True) else 0)
    cooldown_epochs = kwargs.get('cooldown_epochs', cooldown_cfg.get('epochs', 0) if cooldown_cfg.get('enabled', False) else 0)

    # 创建进化调度器
    evolution_scheduler = AdaptiveEvolutionScheduler(
        total_epochs=num_epochs,
        exploration_ratio=kwargs.get('exploration_ratio', evolution_config.get('scheduler', {}).get('exploration_ratio', 0.3)),
        convergence_ratio=kwargs.get('convergence_ratio', evolution_config.get('scheduler', {}).get('convergence_ratio', 0.5)),
        exploration_prune_ratio=kwargs.get('exploration_prune_ratio', evolution_config.get('pruning', {}).get('connection_ratio', 0.15)),
        exploration_grow_ratio=kwargs.get('exploration_grow_ratio', evolution_config.get('growth', {}).get('connection_ratio', 0.08)),
        warmup_epochs=warmup_epochs,
        cooldown_epochs=cooldown_epochs,
    )
    
    # 创建学习率调度器
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=num_epochs, eta_min=learning_rate * 0.01
    )
    
    # 创建训练器
    trainer = DynamicPruningTrainer(
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        train_loader=train_loader,
        val_loader=val_loader,
        evolution_scheduler=evolution_scheduler,
        lr_scheduler=lr_scheduler,
        model_type=normalized_model_type,
        device=device,
        save_dir=save_dir,
        experiment_name=experiment_name,
        evolution_config=evolution_config,
        evolution_enabled=kwargs.get('evolution_enabled', evolution_config.get('enabled', True)),
    )
    
    return trainer

