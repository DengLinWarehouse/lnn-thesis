# -*- coding: utf-8 -*-
"""
基础训练器 (原始ResNet训练) - 带完整数据收集和早停机制
"""

import time
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Tuple, Optional, Dict, List
from tqdm import tqdm

from utils.experiment_logger import ExperimentLogger
from utils.early_stopping import EarlyStopping


def train_epoch(model, train_loader, criterion, optimizer, device) -> Tuple[float, float]:
    """训练一个epoch (兼容函数)"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for inputs, labels in train_loader:
        inputs = inputs.to(device)
        labels = labels.to(device).long()
        
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
    
    return running_loss / len(train_loader), 100. * correct / total


def evaluate(model, test_loader, criterion, device) -> Tuple[float, float]:
    """评估模型 (兼容函数)"""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            labels = labels.to(device).long()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    
    return running_loss / len(test_loader), 100. * correct / total


class BaseTrainer:
    """基础训练器类 - 带完整数据收集功能和早停机制"""
    
    def __init__(
        self, 
        model, 
        train_loader, 
        test_loader, 
        device='cuda',
        experiment_name: str = "Base_ResNet_Experiment",
        save_dir: str = "./experiments",
        early_stopping_patience: int = 0  # 0 表示禁用早停
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.device = device
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = None
        self.scheduler = None
        
        # 参数统计
        self.initial_params = self.count_parameters()
        
        # 历史记录 (向后兼容)
        self.history = {
            'train_loss': [], 'train_acc': [], 
            'test_loss': [], 'test_acc': [],
            'params': []
        }
        
        # 实验日志器
        self.logger = ExperimentLogger(
            experiment_name=experiment_name,
            save_dir=save_dir,
            mode="base",
            config=self._get_config_dict()
        )
        self.logger.set_initial_params(self.initial_params)
        
        # 早停机制
        self.early_stopping = None
        if early_stopping_patience > 0:
            best_model_path = f"{save_dir}/{experiment_name}_best.pt"
            self.early_stopping = EarlyStopping(
                patience=early_stopping_patience,
                mode='max',  # 监控准确率
                delta=0.1,   # 最小改善0.1%
                save_path=best_model_path,
                verbose=True
            )
            print(f"[BaseTrainer] 早停机制已启用 (patience={early_stopping_patience})")
    
    def _get_config_dict(self) -> Dict:
        """获取配置字典"""
        return {
            'model_type': 'ResNet',
            'initial_params': self.initial_params,
        }
    
    def count_parameters(self) -> int:
        """计算模型参数量"""
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad)
    
    def setup_optimizer(self, lr=3e-4, weight_decay=1e-4):
        """设置优化器"""
        self.optimizer = optim.Adam(
            self.model.parameters(), 
            lr=lr, 
            weight_decay=weight_decay
        )
        self.logger.config.update({
            'optimizer': 'Adam',
            'lr': lr,
            'weight_decay': weight_decay
        })
        
    def setup_scheduler(self, scheduler_type='exp', **kwargs):
        """设置学习率调度器"""
        if scheduler_type == 'exp':
            self.scheduler = optim.lr_scheduler.ExponentialLR(
                self.optimizer, 
                gamma=kwargs.get('gamma', 0.6)
            )
        elif scheduler_type == 'cosine':
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, 
                T_max=kwargs.get('T_max', 30)
            )
        elif scheduler_type == 'step':
            self.scheduler = optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=kwargs.get('step_size', 10),
                gamma=kwargs.get('gamma', 0.1)
            )
        
        self.logger.config.update({
            'scheduler': scheduler_type,
            'scheduler_params': kwargs
        })
    
    def train_epoch_with_logging(self, epoch: int) -> Tuple[float, float]:
        """训练一个epoch并记录数据"""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        self.logger.start_epoch(epoch)
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch:3d}")
        
        for i, (inputs, labels) in enumerate(pbar):
            inputs = inputs.to(self.device)
            labels = labels.to(self.device).long()
            
            self.optimizer.zero_grad()
            outputs = self.model(inputs)
            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()
            
            # 记录batch loss
            self.logger.log_batch(loss.item())
            
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            pbar.set_postfix({
                'Loss': f"{running_loss/(i+1):.4f}",
                'Acc': f"{100.*correct/total:.2f}%"
            })
        
        return running_loss / len(self.train_loader), 100. * correct / total
    
    def evaluate_with_details(self) -> Tuple[float, float, Dict]:
        """评估模型并返回详细结果"""
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for inputs, labels in self.test_loader:
                inputs = inputs.to(self.device)
                labels = labels.to(self.device).long()
                outputs = self.model(inputs)
                loss = self.criterion(outputs, labels)
                running_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
                
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        test_loss = running_loss / len(self.test_loader)
        test_acc = 100. * correct / total
        
        eval_details = {
            'predictions': all_preds,
            'labels': all_labels
        }
        
        return test_loss, test_acc, eval_details
    
    def train(self, epochs: int, log_interval: int = 30) -> Dict:
        """
        完整训练流程
        
        Args:
            epochs: 训练轮数
            log_interval: 日志打印间隔 (未使用，保持兼容)
        
        Returns:
            Dict: 训练历史
        """
        best_acc = 0.0
        actual_epochs = 0
        
        # 开始实验
        self.logger.start_experiment()
        
        for epoch in range(epochs):
            actual_epochs = epoch + 1
            
            # 训练
            train_loss, train_acc = self.train_epoch_with_logging(epoch)
            
            # 评估
            test_loss, test_acc, _ = self.evaluate_with_details()
            
            # 获取当前参数量和学习率
            current_params = self.count_parameters()
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # 记录到logger
            self.logger.end_epoch(
                epoch=epoch,
                train_loss=train_loss,
                train_acc=train_acc,
                test_loss=test_loss,
                test_acc=test_acc,
                params=current_params,
                phase="base_training",
                lr=current_lr
            )
            
            # 向后兼容的history
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['test_loss'].append(test_loss)
            self.history['test_acc'].append(test_acc)
            self.history['params'].append(current_params)
            
            # 学习率调度
            if self.scheduler:
                self.scheduler.step()
            
            # 打印信息
            print(f"Epoch {epoch:3d} | Train Loss: {train_loss:.4f} | "
                  f"Train Acc: {train_acc:.2f}% | Test Acc: {test_acc:.2f}%")
            
            if test_acc > best_acc:
                best_acc = test_acc
            
            # 早停检查
            if self.early_stopping is not None:
                self.early_stopping(test_acc, self.model, epoch)
                if self.early_stopping.early_stop:
                    print(f"\n🛑 早停触发! 在 epoch {epoch} 停止训练")
                    print(f"   最佳准确率: {self.early_stopping.best_score:.2f}% (epoch {self.early_stopping.best_epoch})")
                    # 加载最佳模型
                    self.early_stopping.load_best_model(self.model)
                    break
        
        # 保存最终报告
        self.logger.save_final_report()
        
        # 如果使用了早停，打印统计
        if self.early_stopping is not None:
            summary = self.early_stopping.get_summary()
            print(f"\n[早停统计] 实际训练 {actual_epochs}/{epochs} epochs, "
                  f"最佳: {summary['best_score']:.2f}% @ epoch {summary['best_epoch']}")
        
        return self.history
    
    def save(self, path: str):
        """保存模型"""
        save_data = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict() if self.optimizer else None,
            'params': self.count_parameters(),
            'history': self.history
        }
        torch.save(save_data, path)
        print(f"[BaseTrainer] 模型已保存: {path}")
    
    def get_experiment_dir(self) -> str:
        """获取实验目录路径"""
        return str(self.logger.experiment_dir)
