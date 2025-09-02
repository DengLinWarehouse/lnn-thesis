"""
训练器抽象基类

定义所有训练器的公共接口和通用逻辑，包括：
- 训练循环框架
- 数据加载接口
- 模型构建接口
- 评估逻辑
- 检查点管理
"""
from abc import ABC, abstractmethod
from typing import Dict, Any, Tuple, Optional
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler
from pathlib import Path

from .checkpoint_manager import CheckpointManager
from .metrics_tracker import MetricsTracker
from .logging_manager import LoggingManager


class BaseTrainer(ABC):
    """
    训练器抽象基类
    
    定义所有训练器必须实现的接口，并提供通用的训练逻辑。
    具体的训练器只需实现特定的抽象方法即可。
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化基础训练器
        
        参数:
            config: 训练配置字典
        """
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # 初始化管理器
        self.checkpoint_manager = CheckpointManager(config)
        self.metrics_tracker = MetricsTracker(config)
        self.logging_manager = LoggingManager(config)
        
        # 训练状态
        self.model: Optional[nn.Module] = None
        self.optimizer: Optional[Optimizer] = None
        self.scheduler: Optional[_LRScheduler] = None
        self.train_loader: Optional[DataLoader] = None
        self.val_loader: Optional[DataLoader] = None
        self.test_loader: Optional[DataLoader] = None
        
        self.current_epoch = 0
        self.current_step = 0
        self.best_metric = None
        self.training_logs = []
    
    @abstractmethod
    def build_model(self) -> nn.Module:
        """
        构建模型
        
        返回:
            构建好的模型
        """
        pass
    
    @abstractmethod
    def build_dataloaders(self) -> Tuple[DataLoader, DataLoader, Optional[DataLoader]]:
        """
        构建数据加载器
        
        返回:
            (训练加载器, 验证加载器, 测试加载器)
        """
        pass
    
    @abstractmethod
    def build_optimizer(self, model: nn.Module) -> Optimizer:
        """
        构建优化器
        
        参数:
            model: 要优化的模型
        
        返回:
            优化器实例
        """
        pass
    
    @abstractmethod
    def build_scheduler(self, optimizer: Optimizer) -> Optional[_LRScheduler]:
        """
        构建学习率调度器
        
        参数:
            optimizer: 优化器
        
        返回:
            调度器实例或None
        """
        pass
    
    @abstractmethod
    def compute_loss(self, model_output: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        计算损失
        
        参数:
            model_output: 模型输出
            targets: 目标标签
        
        返回:
            损失值
        """
        pass
    
    @abstractmethod
    def evaluate_model(self, model: nn.Module, dataloader: DataLoader) -> Dict[str, float]:
        """
        评估模型
        
        参数:
            model: 要评估的模型
            dataloader: 数据加载器
        
        返回:
            评估指标字典
        """
        pass
    
    def setup_training(self) -> None:
        """
        设置训练环境
        """
        print("设置训练环境...")
        
        # 构建组件
        self.model = self.build_model()
        self.model.to(self.device)
        
        self.train_loader, self.val_loader, self.test_loader = self.build_dataloaders()
        self.optimizer = self.build_optimizer(self.model)
        self.scheduler = self.build_scheduler(self.optimizer)
        
        # 初始化跟踪器
        self.metrics_tracker.setup(self.model)
        self.logging_manager.setup()
        
        # 加载检查点（如果需要）
        if self.config.get('train', {}).get('resume_from'):
            self.load_checkpoint()
        
        print("训练环境设置完成")
    
    def train(self) -> None:
        """
        主训练函数
        """
        print("开始训练...")
        
        # 设置训练环境
        self.setup_training()
        
        # 训练配置
        epochs = self.config['train']['epochs']
        log_interval = self.config['train'].get('log_interval_steps', 10)
        
        try:
            for epoch in range(self.current_epoch, epochs):
                self.current_epoch = epoch
                print(f"\nEpoch {epoch + 1}/{epochs}")
                
                # 训练一个epoch
                train_metrics = self.train_epoch()
                
                # 验证
                val_metrics = self.validate()
                
                # 更新学习率
                if self.scheduler is not None:
                    self.scheduler.step()
                
                # 记录指标
                epoch_log = self.log_epoch(train_metrics, val_metrics)
                self.training_logs.append(epoch_log)
                
                # 保存检查点
                self.save_checkpoint_if_needed(val_metrics)
                
                # 任务特定的epoch后处理
                self.post_epoch_hook(epoch, train_metrics, val_metrics)
            
            print("\n训练完成！")
            
        except KeyboardInterrupt:
            print("\n训练被用户中断")
            self.save_checkpoint(is_final=True)
        
        except Exception as e:
            print(f"\n训练过程中发生错误: {e}")
            self.save_checkpoint(is_final=True)
            raise
        
        finally:
            # 保存最终结果
            self.save_training_logs()
    
    def train_epoch(self) -> Dict[str, float]:
        """
        训练一个epoch
        
        返回:
            训练指标字典
        """
        self.model.train()
        
        total_loss = 0.0
        num_batches = 0
        
        for batch_idx, batch in enumerate(self.train_loader):
            # 数据移到设备
            inputs, targets = self.prepare_batch(batch)
            
            # 前向传播
            outputs = self.model(inputs)
            loss = self.compute_loss(outputs, targets)
            
            # 反向传播
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            # 累计指标
            total_loss += loss.item()
            num_batches += 1
            self.current_step += 1
            
            # 任务特定的步骤后处理
            self.post_step_hook(batch_idx, loss.item())
            
            # 记录日志
            if batch_idx % self.config['train'].get('log_interval_steps', 10) == 0:
                self.log_training_step(batch_idx, loss.item())
        
        return {
            'train_loss': total_loss / num_batches,
            'learning_rate': self.get_current_lr(),
        }
    
    def validate(self) -> Dict[str, float]:
        """
        在验证集上评估模型
        
        返回:
            验证指标字典
        """
        if self.val_loader is None:
            return {}
        
        return self.evaluate_model(self.model, self.val_loader)
    
    def prepare_batch(self, batch) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        准备批次数据
        
        参数:
            batch: 原始批次数据
        
        返回:
            (输入张量, 目标张量)
        """
        if isinstance(batch, (list, tuple)) and len(batch) == 2:
            inputs, targets = batch
            return inputs.to(self.device), targets.to(self.device)
        else:
            raise ValueError(f"不支持的批次格式: {type(batch)}")
    
    def get_current_lr(self) -> float:
        """获取当前学习率"""
        if self.optimizer is None:
            return 0.0
        return self.optimizer.param_groups[0]['lr']
    
    def save_checkpoint_if_needed(self, val_metrics: Dict[str, float]) -> None:
        """
        根据需要保存检查点
        
        参数:
            val_metrics: 验证指标
        """
        # 保存定期检查点
        checkpoint_interval = self.config['train'].get('checkpoint_interval_epochs', 10)
        if (self.current_epoch + 1) % checkpoint_interval == 0:
            self.save_checkpoint()
        
        # 保存最佳模型
        main_metric = self.get_main_validation_metric(val_metrics)
        if main_metric is not None:
            if self.is_better_metric(main_metric):
                self.best_metric = main_metric
                self.save_checkpoint(is_best=True)
    
    def save_checkpoint(self, is_best: bool = False, is_final: bool = False) -> None:
        """
        保存检查点
        
        参数:
            is_best: 是否为最佳模型
            is_final: 是否为最终检查点
        """
        checkpoint_data = {
            'epoch': self.current_epoch,
            'step': self.current_step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_metric': self.best_metric,
            'config': self.config,
        }
        
        if self.scheduler is not None:
            checkpoint_data['scheduler_state_dict'] = self.scheduler.state_dict()
        
        self.checkpoint_manager.save_checkpoint(checkpoint_data, is_best, is_final)
    
    def load_checkpoint(self) -> None:
        """加载检查点"""
        checkpoint_path = self.config['train']['resume_from']
        if not Path(checkpoint_path).exists():
            print(f"检查点文件不存在: {checkpoint_path}")
            return
        
        checkpoint_data = self.checkpoint_manager.load_checkpoint(checkpoint_path)
        if checkpoint_data is None:
            return
        
        # 恢复状态
        self.current_epoch = checkpoint_data.get('epoch', 0) + 1
        self.current_step = checkpoint_data.get('step', 0)
        self.best_metric = checkpoint_data.get('best_metric')
        
        # 恢复模型和优化器状态
        if 'model_state_dict' in checkpoint_data:
            self.model.load_state_dict(checkpoint_data['model_state_dict'])
        
        if 'optimizer_state_dict' in checkpoint_data:
            self.optimizer.load_state_dict(checkpoint_data['optimizer_state_dict'])
        
        if 'scheduler_state_dict' in checkpoint_data and self.scheduler is not None:
            self.scheduler.load_state_dict(checkpoint_data['scheduler_state_dict'])
        
        print(f"从检查点恢复: epoch {self.current_epoch}, step {self.current_step}")
    
    def log_epoch(self, train_metrics: Dict[str, float], val_metrics: Dict[str, float]) -> Dict[str, Any]:
        """
        记录epoch日志
        
        参数:
            train_metrics: 训练指标
            val_metrics: 验证指标
        
        返回:
            日志记录
        """
        log_entry = {
            'epoch': self.current_epoch,
            'step': self.current_step,
            **train_metrics,
            **{f'val_{k}': v for k, v in val_metrics.items()},
        }
        
        # 添加额外指标
        log_entry.update(self.get_additional_metrics())
        
        return log_entry
    
    def save_training_logs(self) -> None:
        """保存训练日志"""
        self.logging_manager.save_logs(self.training_logs)
    
    # Hook方法，子类可以重写
    def post_epoch_hook(self, epoch: int, train_metrics: Dict[str, float], val_metrics: Dict[str, float]) -> None:
        """Epoch后处理hook"""
        pass
    
    def post_step_hook(self, step: int, loss: float) -> None:
        """Step后处理hook"""
        pass
    
    def get_additional_metrics(self) -> Dict[str, Any]:
        """获取额外的指标"""
        return {}
    
    # 抽象方法的默认实现
    def get_main_validation_metric(self, val_metrics: Dict[str, float]) -> Optional[float]:
        """获取主要验证指标"""
        if 'accuracy' in val_metrics:
            return val_metrics['accuracy']
        elif 'auc' in val_metrics:
            return val_metrics['auc']
        elif 'perplexity' in val_metrics:
            return -val_metrics['perplexity']  # 困惑度越小越好
        return None
    
    def is_better_metric(self, metric: float) -> bool:
        """判断指标是否更好"""
        if self.best_metric is None:
            return True
        return metric > self.best_metric
    
    def log_training_step(self, step: int, loss: float) -> None:
        """记录训练步骤"""
        print(f"Step {step}: loss = {loss:.4f}, lr = {self.get_current_lr():.6f}")
