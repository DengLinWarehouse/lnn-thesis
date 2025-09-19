"""
增强版训练器基类

提供所有增强版训练器的通用功能，包括：
1. 数据收集器集成
2. 通用训练循环
3. 模型保存和恢复
4. 生命步骤执行
5. 手术操作管理

作者: DengLinWarehouse
版本: v1.0 - 训练器重构版
日期: 2025年9月19日
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Any, Tuple
import time
import sys
import os
from pathlib import Path
import json

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import _LRScheduler
from torch.utils.data import DataLoader

# 导入通用模块
from life_NN.utils.device_utils import get_device
from life_NN.utils.surgery import surgery_step

# 导入数据收集器
sys.path.append(str(Path(__file__).parent.parent.parent))
from data_analysis.tools.data_collector import TrainingDataCollector


class BaseEnhancedTrainer(ABC):
    """增强版训练器基类"""
    
    def __init__(self, cfg: Dict, task_name: str):
        """
        初始化基类
        
        Args:
            cfg: 配置字典
            task_name: 任务名称（如 'cifar100', 'credit', 'ptb'）
        """
        self.cfg = cfg
        self.task_name = task_name
        self.device = get_device()
        
        # 初始化数据收集器
        self.data_collector = TrainingDataCollector(task_name)
        self._collect_initial_config()
        
        # 训练状态
        self.current_epoch = 0
        self.current_step = 0
        self.best_metric = 0.0
        self.best_metric_name = "accuracy"  # 子类可重写
        
        print(f"🚀 初始化增强版{task_name.upper()}训练器")
    
    def _collect_initial_config(self):
        """收集初始配置"""
        try:
            config_data = {
                "task_name": self.task_name,
                "model_config": self.cfg.get("model", {}),
                "training_config": self.cfg.get("training", {}),
                "lnn_config": self.cfg.get("lnn", {}),
                "device": str(self.device),
                "timestamp": time.time()
            }
            self.data_collector.collect_config(config_data)
        except Exception as e:
            print(f"⚠️ 配置收集失败: {e}")
    
    @abstractmethod
    def _prepare_data(self) -> Tuple[DataLoader, DataLoader]:
        """
        准备训练和验证数据
        
        Returns:
            (train_loader, val_loader): 训练和验证数据加载器
        """
        pass
    
    @abstractmethod
    def _build_model(self) -> nn.Module:
        """
        构建模型
        
        Returns:
            model: 构建好的模型
        """
        pass
    
    @abstractmethod
    def _build_optimizer(self, model: nn.Module) -> torch.optim.Optimizer:
        """
        构建优化器
        
        Args:
            model: 模型
            
        Returns:
            optimizer: 优化器
        """
        pass
    
    @abstractmethod
    def _build_scheduler(self, optimizer: torch.optim.Optimizer) -> Optional[_LRScheduler]:
        """
        构建学习率调度器
        
        Args:
            optimizer: 优化器
            
        Returns:
            scheduler: 学习率调度器（可选）
        """
        pass
    
    @abstractmethod
    def _build_criterion(self) -> nn.Module:
        """
        构建损失函数
        
        Returns:
            criterion: 损失函数
        """
        pass
    
    @abstractmethod
    def _compute_metrics(self, model: nn.Module, data_loader: DataLoader) -> Dict[str, float]:
        """
        计算评估指标
        
        Args:
            model: 模型
            data_loader: 数据加载器
            
        Returns:
            metrics: 指标字典
        """
        pass
    
    @abstractmethod
    def _format_epoch_log(self, epoch: int, train_metrics: Dict[str, float], 
                         val_metrics: Dict[str, float], epoch_time: float) -> str:
        """
        格式化epoch日志
        
        Args:
            epoch: 当前epoch
            train_metrics: 训练指标
            val_metrics: 验证指标
            epoch_time: epoch时间
            
        Returns:
            log_str: 格式化的日志字符串
        """
        pass
    
    def _execute_life_steps(self, model: nn.Module):
        """执行生命步骤"""
        for module in model.modules():
            if hasattr(module, 'step_life'):
                module.step_life()
    
    def _should_perform_surgery(self) -> bool:
        """判断是否应该执行手术"""
        surgery_interval = self.cfg.get("lnn", {}).get("surgery_interval", 1000)
        return self.current_step % surgery_interval == 0
    
    def _perform_surgery(self, model: nn.Module, optimizer: torch.optim.Optimizer) -> Dict[str, Any]:
        """执行网络手术"""
        try:
            # 记录手术前的状态
            pre_surgery_stats = self._collect_model_stats(model)
            
            # 执行手术
            surgery_step(model, optimizer)
            
            # 记录手术后的状态
            post_surgery_stats = self._collect_model_stats(model)
            
            surgery_info = {
                "step": self.current_step,
                "epoch": self.current_epoch,
                "pre_surgery": pre_surgery_stats,
                "post_surgery": post_surgery_stats,
                "timestamp": time.time()
            }
            
            # 收集手术数据
            self._collect_surgery_data(surgery_info)
            
            return surgery_info
            
        except Exception as e:
            print(f"⚠️ 网络手术失败: {e}")
            return {}
    
    def _collect_model_stats(self, model: nn.Module) -> Dict[str, Any]:
        """收集模型统计信息"""
        stats = {
            "total_params": sum(p.numel() for p in model.parameters()),
            "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "alive_neurons": 0,
            "total_neurons": 0
        }
        
        # 收集生命层统计
        for name, module in model.named_modules():
            if hasattr(module, 'alive_mask'):
                if hasattr(module.alive_mask, 'sum'):
                    stats["alive_neurons"] += module.alive_mask.sum().item()
                    stats["total_neurons"] += len(module.alive_mask)
        
        return stats
    
    def _collect_training_data(self, epoch_data: Dict[str, Any]):
        """收集训练数据"""
        try:
            self.data_collector.collect_epoch_data(epoch_data)
        except Exception as e:
            print(f"⚠️ 训练数据收集失败: {e}")
    
    def _collect_surgery_data(self, surgery_info: Dict[str, Any]):
        """收集手术数据"""
        try:
            self.data_collector.collect_surgery_data(surgery_info)
        except Exception as e:
            print(f"⚠️ 手术数据收集失败: {e}")
    
    def _save_checkpoint(self, model: nn.Module, optimizer: torch.optim.Optimizer, 
                        scheduler: Optional[_LRScheduler], epoch: int, 
                        is_best: bool = False):
        """保存检查点"""
        checkpoint_dir = Path(f"life_NN/experiments/{self.task_name}/checkpoints")
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
            'best_metric': self.best_metric,
            'current_step': self.current_step,
            'config': self.cfg
        }
        
        # 保存最新检查点
        latest_path = checkpoint_dir / "latest.pth"
        torch.save(checkpoint, latest_path)
        
        # 保存最佳检查点
        if is_best:
            best_path = checkpoint_dir / "best_model.pth"
            torch.save(checkpoint, best_path)
            print(f"💾 保存最佳模型: {self.best_metric_name}={self.best_metric:.4f}")
        
        # 周期性保存
        if epoch % self.cfg.get("training", {}).get("checkpoint_interval_epochs", 10) == 0:
            epoch_path = checkpoint_dir / f"epoch_{epoch:03d}.pth"
            torch.save(checkpoint, epoch_path)
    
    def train(self):
        """执行训练主循环"""
        print(f"🚀 开始{self.task_name.upper()}训练")
        
        # 准备数据、模型、优化器等
        train_loader, val_loader = self._prepare_data()
        model = self._build_model().to(self.device)
        optimizer = self._build_optimizer(model)
        scheduler = self._build_scheduler(optimizer)
        criterion = self._build_criterion()
        
        # 训练配置
        epochs = self.cfg.get("training", {}).get("epochs", 100)
        
        # 训练循环
        for epoch in range(epochs):
            epoch_start_time = time.time()
            self.current_epoch = epoch
            
            # 训练阶段
            train_metrics = self._train_epoch(model, train_loader, optimizer, criterion)
            
            # 验证阶段
            val_metrics = self._validate_epoch(model, val_loader, criterion)
            
            # 学习率调度
            if scheduler:
                scheduler.step()
            
            # 记录数据
            epoch_time = time.time() - epoch_start_time
            epoch_data = {
                "epoch": epoch,
                "train_metrics": train_metrics,
                "val_metrics": val_metrics,
                "epoch_time": epoch_time,
                "learning_rate": optimizer.param_groups[0]['lr'],
                "model_stats": self._collect_model_stats(model)
            }
            self._collect_training_data(epoch_data)
            
            # 检查是否为最佳模型
            current_metric = val_metrics.get(self.best_metric_name, 0.0)
            is_best = current_metric > self.best_metric
            if is_best:
                self.best_metric = current_metric
            
            # 保存检查点
            self._save_checkpoint(model, optimizer, scheduler, epoch, is_best)
            
            # 打印日志
            log_str = self._format_epoch_log(epoch, train_metrics, val_metrics, epoch_time)
            print(log_str)
        
        print(f"✅ {self.task_name.upper()}训练完成，最佳{self.best_metric_name}: {self.best_metric:.4f}")
    
    def _train_epoch(self, model: nn.Module, train_loader: DataLoader, 
                    optimizer: torch.optim.Optimizer, criterion: nn.Module) -> Dict[str, float]:
        """训练一个epoch"""
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(self.device), target.to(self.device)
            
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            
            # 执行生命步骤
            self._execute_life_steps(model)
            
            optimizer.step()
            
            # 统计
            total_loss += loss.item()
            if len(target.shape) == 1:  # 分类任务
                _, predicted = output.max(1)
                total += target.size(0)
                correct += predicted.eq(target).sum().item()
            
            self.current_step += 1
            
            # 定期手术
            if self._should_perform_surgery():
                self._perform_surgery(model, optimizer)
        
        # 计算平均指标
        avg_loss = total_loss / len(train_loader)
        accuracy = correct / total if total > 0 else 0.0
        
        return {
            "loss": avg_loss,
            "accuracy": accuracy
        }
    
    def _validate_epoch(self, model: nn.Module, val_loader: DataLoader, 
                       criterion: nn.Module) -> Dict[str, float]:
        """验证一个epoch"""
        model.eval()
        total_loss = 0.0
        
        with torch.no_grad():
            all_outputs = []
            all_targets = []
            
            for data, target in val_loader:
                data, target = data.to(self.device), target.to(self.device)
                output = model(data)
                loss = criterion(output, target)
                
                total_loss += loss.item()
                all_outputs.append(output)
                all_targets.append(target)
            
            # 合并所有输出
            all_outputs = torch.cat(all_outputs, dim=0)
            all_targets = torch.cat(all_targets, dim=0)
        
        # 计算指标（子类可以重写）
        val_metrics = self._compute_metrics_from_tensors(all_outputs, all_targets)
        val_metrics["loss"] = total_loss / len(val_loader)
        
        return val_metrics
    
    def _compute_metrics_from_tensors(self, outputs: torch.Tensor, 
                                    targets: torch.Tensor) -> Dict[str, float]:
        """从张量计算指标（默认实现，子类可重写）"""
        if len(targets.shape) == 1:  # 分类任务
            _, predicted = outputs.max(1)
            accuracy = predicted.eq(targets).sum().item() / targets.size(0)
            return {"accuracy": accuracy}
        else:  # 回归任务或其他
            return {"accuracy": 0.0}
