# life_NN/services/training_service.py
"""
统一训练服务实现

整合所有训练相关功能，提供统一的训练接口，支持：
1. 多种任务类型的训练（CIFAR-100、信用卡欺诈、PTB等）
2. 生命神经网络特有的训练流程
3. 数据收集和监控
4. 模型保存和恢复
5. 训练过程中的网络手术

作者: DengLinWarehouse
版本: 1.0 - 架构重构版
日期: 2025年9月22日
"""

from typing import Dict, Any, Tuple, Optional, List
import time
import os
from pathlib import Path
import json
import logging

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import _LRScheduler

from life_NN.core.interfaces.training_interface import ITrainingService
from life_NN.core.base_classes.base_service import BaseService
from life_NN.core.interfaces.config_interface import IConfigService
from life_NN.core.interfaces.surgery_interface import ISurgeryService
from life_NN.core.interfaces.model_interface import IModelService
from life_NN.core.interfaces.data_interface import IDataService


class TrainingStrategy:
    """
    训练策略枚举类
    
    定义了不同的训练策略，用于适应不同的任务和网络类型。
    """
    STANDARD = "standard"           # 标准训练策略
    LIFE_NEURAL = "life_neural"     # 生命神经网络训练策略
    AGGRESSIVE = "aggressive"       # 激进进化训练策略
    BALANCED = "balanced"           # 平衡增长训练策略


class TrainingMetrics:
    """
    训练指标管理类
    
    用于统一管理和记录训练过程中的各种指标。
    """
    def __init__(self):
        self.epoch_metrics = []
        self.step_metrics = []
        self.best_metrics = {}
        
    def update_epoch_metrics(self, epoch: int, metrics: Dict[str, Any]):
        """更新epoch级别的指标"""
        metrics['epoch'] = epoch
        metrics['timestamp'] = time.time()
        self.epoch_metrics.append(metrics)
        
        # 更新最佳指标
        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                if key not in self.best_metrics or value > self.best_metrics[key]:
                    self.best_metrics[key] = value
    
    def update_step_metrics(self, step: int, metrics: Dict[str, Any]):
        """更新step级别的指标"""
        metrics['step'] = step
        metrics['timestamp'] = time.time()
        self.step_metrics.append(metrics)
    
    def get_latest_metrics(self) -> Dict[str, Any]:
        """获取最新的指标"""
        if self.epoch_metrics:
            return self.epoch_metrics[-1]
        return {}
    
    def get_best_metrics(self) -> Dict[str, Any]:
        """获取最佳指标"""
        return self.best_metrics.copy()


class UnifiedTrainingService(BaseService, ITrainingService):
    """
    统一训练服务
    
    实现ITrainingService接口，提供统一的训练管理功能。
    整合了原有的各种训练器功能，支持多种训练策略和任务类型。
    """
    
    def __init__(self, 
                 config_service: IConfigService,
                 surgery_service: ISurgeryService,
                 model_service: IModelService,
                 data_service: IDataService):
        """
        初始化统一训练服务
        
        Args:
            config_service: 配置服务实例
            surgery_service: 手术服务实例
            model_service: 模型服务实例
            data_service: 数据服务实例
        """
        super().__init__(name="LNN.UnifiedTraining")
        
        # 注入依赖服务
        self.config_service = config_service
        self.surgery_service = surgery_service
        self.model_service = model_service
        self.data_service = data_service
        
        # 训练状态
        self.current_model = None
        self.current_optimizer = None
        self.current_scheduler = None
        self.training_metrics = TrainingMetrics()
        
        # 训练配置
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.training_strategy = TrainingStrategy.LIFE_NEURAL
        
        self.logger.info("🚀 统一训练服务初始化完成")
    
    def _do_initialize(self, *args, **kwargs):
        """
        具体的初始化逻辑
        """
        self.logger.info("📋 统一训练服务配置完成")
        
        # 确保依赖服务已初始化
        if not self.config_service.is_initialized():
            self.config_service.initialize()
        if not self.surgery_service.is_initialized():
            self.surgery_service.initialize()
        if not self.model_service.is_initialized():
            self.model_service.initialize()
        if not self.data_service.is_initialized():
            self.data_service.initialize()
    
    def train(self, model: nn.Module, train_loader: DataLoader, 
              val_loader: DataLoader, config: Dict[str, Any]) -> Dict[str, Any]:
        """
        执行模型训练
        
        Args:
            model: 待训练的模型
            train_loader: 训练数据加载器
            val_loader: 验证数据加载器
            config: 训练配置
            
        Returns:
            包含训练结果和指标的字典
        """
        self.logger.info("🎯 开始统一训练流程")
        
        # 设置训练状态
        self.current_model = model.to(self.device)
        self._setup_training_components(config)
        
        # 获取训练参数
        epochs = config.get('epochs', 100)
        surgery_interval = config.get('surgery_interval', 200)
        save_interval = config.get('save_interval', 10)
        
        # 训练循环
        training_start_time = time.time()
        
        try:
            for epoch in range(epochs):
                self.logger.info(f"📅 开始第 {epoch+1}/{epochs} 轮训练")
                
                # 训练一个epoch
                train_metrics = self._train_epoch(train_loader, epoch, surgery_interval)
                
                # 验证
                val_metrics = self._validate_epoch(val_loader, epoch)
                
                # 合并指标
                epoch_metrics = {**train_metrics, **val_metrics}
                self.training_metrics.update_epoch_metrics(epoch, epoch_metrics)
                
                # 学习率调度
                if self.current_scheduler:
                    self.current_scheduler.step()
                
                # 保存检查点
                if (epoch + 1) % save_interval == 0:
                    self._save_checkpoint(epoch, epoch_metrics)
                
                # 输出训练进度
                self._log_training_progress(epoch, epoch_metrics)
        
        except KeyboardInterrupt:
            self.logger.warning("⚠️ 训练被用户中断")
        except Exception as e:
            self.logger.error(f"❌ 训练过程中发生错误: {e}")
            raise
        
        # 训练完成
        training_time = time.time() - training_start_time
        final_metrics = self._finalize_training(training_time)
        
        self.logger.info("✅ 统一训练流程完成")
        return final_metrics
    
    def evaluate(self, model: nn.Module, data_loader: DataLoader, 
                 config: Dict[str, Any]) -> Dict[str, Any]:
        """
        评估模型性能
        
        Args:
            model: 待评估的模型
            data_loader: 数据加载器
            config: 评估配置
            
        Returns:
            包含评估结果和指标的字典
        """
        self.logger.info("📊 开始模型评估")
        
        model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        
        criterion = self._get_criterion(config)
        
        with torch.no_grad():
            for batch_idx, (data, target) in enumerate(data_loader):
                data, target = data.to(self.device), target.to(self.device)
                
                # 前向传播
                output = model(data)
                loss = criterion(output, target)
                
                # 统计
                total_loss += loss.item()
                pred = output.argmax(dim=1, keepdim=True)
                correct += pred.eq(target.view_as(pred)).sum().item()
                total += target.size(0)
        
        # 计算指标
        avg_loss = total_loss / len(data_loader)
        accuracy = 100.0 * correct / total
        
        eval_metrics = {
            'eval_loss': avg_loss,
            'eval_accuracy': accuracy,
            'eval_samples': total
        }
        
        self.logger.info(f"📈 评估完成 - 准确率: {accuracy:.2f}%, 损失: {avg_loss:.4f}")
        return eval_metrics
    
    def _setup_training_components(self, config: Dict[str, Any]):
        """设置训练组件（优化器、调度器等）"""
        # 设置优化器
        optimizer_config = config.get('optimizer', {'type': 'Adam', 'lr': 0.001})
        self.current_optimizer = self._create_optimizer(optimizer_config)
        
        # 设置学习率调度器
        scheduler_config = config.get('scheduler', None)
        if scheduler_config:
            self.current_scheduler = self._create_scheduler(scheduler_config)
        
        # 设置训练策略
        self.training_strategy = config.get('training_strategy', TrainingStrategy.LIFE_NEURAL)
        
        self.logger.info(f"🔧 训练组件设置完成 - 策略: {self.training_strategy}")
    
    def _create_optimizer(self, optimizer_config: Dict[str, Any]) -> optim.Optimizer:
        """创建优化器"""
        optimizer_type = optimizer_config.get('type', 'Adam')
        lr = optimizer_config.get('lr', 0.001)
        weight_decay = optimizer_config.get('weight_decay', 0.0)
        
        if optimizer_type == 'Adam':
            return optim.Adam(self.current_model.parameters(), lr=lr, weight_decay=weight_decay)
        elif optimizer_type == 'SGD':
            momentum = optimizer_config.get('momentum', 0.9)
            return optim.SGD(self.current_model.parameters(), lr=lr, 
                           momentum=momentum, weight_decay=weight_decay)
        else:
            raise ValueError(f"不支持的优化器类型: {optimizer_type}")
    
    def _create_scheduler(self, scheduler_config: Dict[str, Any]) -> Optional[_LRScheduler]:
        """创建学习率调度器"""
        scheduler_type = scheduler_config.get('type', None)
        
        if scheduler_type == 'StepLR':
            step_size = scheduler_config.get('step_size', 30)
            gamma = scheduler_config.get('gamma', 0.1)
            return optim.lr_scheduler.StepLR(self.current_optimizer, step_size=step_size, gamma=gamma)
        elif scheduler_type == 'CosineAnnealingLR':
            T_max = scheduler_config.get('T_max', 100)
            return optim.lr_scheduler.CosineAnnealingLR(self.current_optimizer, T_max=T_max)
        
        return None
    
    def _train_epoch(self, train_loader: DataLoader, epoch: int, 
                     surgery_interval: int) -> Dict[str, Any]:
        """训练一个epoch"""
        self.current_model.train()
        
        total_loss = 0.0
        correct = 0
        total = 0
        
        criterion = self._get_criterion({})
        
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(self.device), target.to(self.device)
            
            # 清零梯度
            self.current_optimizer.zero_grad()
            
            # 前向传播
            output = self.current_model(data)
            loss = criterion(output, target)
            
            # 反向传播
            loss.backward()
            self.current_optimizer.step()
            
            # 统计
            total_loss += loss.item()
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()
            total += target.size(0)
            
            # 生命神经网络特有的步骤
            if self.training_strategy == TrainingStrategy.LIFE_NEURAL:
                self._life_neural_step(batch_idx, surgery_interval)
            
            # 记录步骤指标
            if batch_idx % 100 == 0:
                step_metrics = {
                    'batch_loss': loss.item(),
                    'batch_accuracy': 100.0 * correct / total
                }
                self.training_metrics.update_step_metrics(
                    epoch * len(train_loader) + batch_idx, step_metrics
                )
        
        # 计算epoch指标
        avg_loss = total_loss / len(train_loader)
        accuracy = 100.0 * correct / total
        
        return {
            'train_loss': avg_loss,
            'train_accuracy': accuracy
        }
    
    def _validate_epoch(self, val_loader: DataLoader, epoch: int) -> Dict[str, Any]:
        """验证一个epoch"""
        return self.evaluate(self.current_model, val_loader, {})
    
    def _life_neural_step(self, batch_idx: int, surgery_interval: int):
        """执行生命神经网络特有的步骤"""
        # 更新神经元生命值
        self._update_neuron_life_scores()
        
        # 定期执行网络手术
        if batch_idx > 0 and batch_idx % surgery_interval == 0:
            self._perform_network_surgery()
    
    def _update_neuron_life_scores(self):
        """更新神经元生命值"""
        for module in self.current_model.modules():
            if hasattr(module, 'step_life'):
                try:
                    module.step_life()
                except Exception as e:
                    self.logger.warning(f"⚠️ 更新生命值失败: {e}")
    
    def _perform_network_surgery(self):
        """执行网络手术"""
        try:
            # 分析网络健康状况
            health_report = self.surgery_service.analyze_network_health(self.current_model)
            
            # 获取手术建议
            current_metrics = self.training_metrics.get_latest_metrics()
            recommendations = self.surgery_service.get_surgery_recommendations(
                self.current_model, current_metrics
            )
            
            # 执行手术操作
            if recommendations:
                for recommendation in recommendations:
                    if recommendation['type'] == 'neuron_surgery':
                        self.surgery_service.perform_neuron_surgery(
                            self.current_model, recommendation
                        )
                    elif recommendation['type'] == 'layer_surgery':
                        self.surgery_service.perform_layer_surgery(
                            self.current_model, recommendation
                        )
                
                self.logger.info(f"🔧 执行了 {len(recommendations)} 个手术操作")
        
        except Exception as e:
            self.logger.warning(f"⚠️ 网络手术执行失败: {e}")
    
    def _get_criterion(self, config: Dict[str, Any]):
        """获取损失函数"""
        criterion_type = config.get('criterion', 'CrossEntropyLoss')
        
        if criterion_type == 'CrossEntropyLoss':
            return nn.CrossEntropyLoss()
        elif criterion_type == 'MSELoss':
            return nn.MSELoss()
        elif criterion_type == 'BCEWithLogitsLoss':
            return nn.BCEWithLogitsLoss()
        else:
            return nn.CrossEntropyLoss()  # 默认
    
    def _save_checkpoint(self, epoch: int, metrics: Dict[str, Any]):
        """保存训练检查点"""
        try:
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': self.current_model.state_dict(),
                'optimizer_state_dict': self.current_optimizer.state_dict(),
                'metrics': metrics,
                'training_strategy': self.training_strategy
            }
            
            if self.current_scheduler:
                checkpoint['scheduler_state_dict'] = self.current_scheduler.state_dict()
            
            # 保存路径
            checkpoint_dir = Path("checkpoints")
            checkpoint_dir.mkdir(exist_ok=True)
            
            checkpoint_path = checkpoint_dir / f"checkpoint_epoch_{epoch+1}.pth"
            torch.save(checkpoint, checkpoint_path)
            
            # 保存最佳模型
            if self._is_best_model(metrics):
                best_path = checkpoint_dir / "best_model.pth"
                torch.save(checkpoint, best_path)
                self.logger.info(f"💾 保存最佳模型: {best_path}")
        
        except Exception as e:
            self.logger.error(f"❌ 保存检查点失败: {e}")
    
    def _is_best_model(self, metrics: Dict[str, Any]) -> bool:
        """判断是否为最佳模型"""
        current_accuracy = metrics.get('eval_accuracy', 0.0)
        best_accuracy = self.training_metrics.best_metrics.get('eval_accuracy', 0.0)
        return current_accuracy > best_accuracy
    
    def _log_training_progress(self, epoch: int, metrics: Dict[str, Any]):
        """记录训练进度"""
        train_acc = metrics.get('train_accuracy', 0.0)
        train_loss = metrics.get('train_loss', 0.0)
        val_acc = metrics.get('eval_accuracy', 0.0)
        val_loss = metrics.get('eval_loss', 0.0)
        
        progress_msg = (
            f"Epoch {epoch+1:3d} | "
            f"Train: Acc={train_acc:6.2f}% Loss={train_loss:.4f} | "
            f"Val: Acc={val_acc:6.2f}% Loss={val_loss:.4f}"
        )
        
        self.logger.info(progress_msg)
        print(progress_msg)  # 同时输出到控制台
    
    def _finalize_training(self, training_time: float) -> Dict[str, Any]:
        """完成训练，返回最终结果"""
        final_metrics = {
            'training_time': training_time,
            'total_epochs': len(self.training_metrics.epoch_metrics),
            'best_metrics': self.training_metrics.get_best_metrics(),
            'final_metrics': self.training_metrics.get_latest_metrics(),
            'training_strategy': self.training_strategy
        }
        
        # 获取网络统计信息
        try:
            surgery_stats = self.surgery_service.get_surgery_stats()
            final_metrics['surgery_stats'] = surgery_stats
        except Exception as e:
            self.logger.warning(f"⚠️ 获取手术统计失败: {e}")
        
        return final_metrics
    
    def load_checkpoint(self, checkpoint_path: str) -> Dict[str, Any]:
        """
        加载训练检查点
        
        Args:
            checkpoint_path: 检查点文件路径
            
        Returns:
            检查点信息字典
        """
        try:
            checkpoint = torch.load(checkpoint_path, map_location=self.device)
            
            if self.current_model:
                self.current_model.load_state_dict(checkpoint['model_state_dict'])
            
            if self.current_optimizer:
                self.current_optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            
            if self.current_scheduler and 'scheduler_state_dict' in checkpoint:
                self.current_scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            
            self.logger.info(f"✅ 成功加载检查点: {checkpoint_path}")
            return checkpoint
        
        except Exception as e:
            self.logger.error(f"❌ 加载检查点失败: {e}")
            raise
    
    def get_training_statistics(self) -> Dict[str, Any]:
        """
        获取训练统计信息
        
        Returns:
            训练统计信息字典
        """
        return {
            'epoch_count': len(self.training_metrics.epoch_metrics),
            'step_count': len(self.training_metrics.step_metrics),
            'best_metrics': self.training_metrics.get_best_metrics(),
            'latest_metrics': self.training_metrics.get_latest_metrics(),
            'training_strategy': self.training_strategy
        }
    
    def train_model(self, model: nn.Module, config: Dict[str, Any]) -> Dict[str, Any]:
        """
        训练模型（实现抽象方法）
        
        Args:
            model: 神经网络模型
            config: 训练配置
            
        Returns:
            训练结果
        """
        # 从配置中获取数据加载器信息
        task_name = config.get('task_name', 'cifar100')
        data_config = config.get('data_config', {})
        
        # 获取数据加载器
        train_loader, val_loader, _ = self.data_service.get_data_loaders(task_name, data_config)
        
        # 执行训练
        return self.train(model, train_loader, val_loader, config)
    
    def validate_model(self, model: nn.Module, dataloader: DataLoader) -> Dict[str, Any]:
        """
        验证模型性能（实现抽象方法）
        
        Args:
            model: 神经网络模型
            dataloader: 验证数据加载器
            
        Returns:
            验证结果
        """
        config = {'device': 'cpu'}  # 默认配置
        return self.evaluate(model, dataloader, config)
    
    def save_checkpoint(self, model: nn.Module, optimizer, epoch: int, metrics: Dict[str, Any]) -> str:
        """
        保存检查点（实现抽象方法）
        
        Args:
            model: 神经网络模型
            optimizer: 优化器
            epoch: 当前轮次
            metrics: 性能指标
            
        Returns:
            检查点文件路径
        """
        import os
        import torch
        from pathlib import Path
        
        # 创建检查点目录
        checkpoint_dir = Path("checkpoints")
        checkpoint_dir.mkdir(exist_ok=True)
        
        # 生成检查点文件名
        checkpoint_path = checkpoint_dir / f"checkpoint_epoch_{epoch}.pth"
        
        # 保存检查点
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict() if optimizer else None,
            'metrics': metrics,
            'model_class': model.__class__.__name__
        }
        
        torch.save(checkpoint, checkpoint_path)
        self.logger.info(f"💾 检查点已保存: {checkpoint_path}")
        
        return str(checkpoint_path)
