# -*- coding: utf-8 -*-
"""
早停机制 (Early Stopping)

防止过拟合，自动在最佳时机停止训练。
"""

import torch
import numpy as np
from pathlib import Path
from typing import Optional


class EarlyStopping:
    """
    早停机制
    
    当验证指标连续多个epoch没有改善时，停止训练。
    
    使用示例:
    ```python
    early_stopping = EarlyStopping(
        patience=10,
        mode='max',  # 'max' for accuracy, 'min' for loss
        delta=0.001,
        save_path='best_model.pt'
    )
    
    for epoch in range(epochs):
        train(...)
        val_acc = evaluate(...)
        
        early_stopping(val_acc, model)
        
        if early_stopping.early_stop:
            print("Early stopping triggered!")
            break
    
    # 加载最佳模型
    model.load_state_dict(torch.load('best_model.pt'))
    ```
    """
    
    def __init__(
        self,
        patience: int = 10,
        mode: str = 'max',
        delta: float = 0.0,
        save_path: Optional[str] = None,
        verbose: bool = True
    ):
        """
        Args:
            patience: 允许的无改善epoch数
            mode: 'max' (监控准确率等，越大越好) 或 'min' (监控损失，越小越好)
            delta: 最小改善量，小于此值不算改善
            save_path: 最佳模型保存路径
            verbose: 是否打印信息
        """
        self.patience = patience
        self.mode = mode
        self.delta = delta
        self.save_path = save_path
        self.verbose = verbose
        
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_epoch = 0
        
        # 根据模式设置比较函数
        if mode == 'max':
            self.is_better = lambda current, best: current > best + delta
        elif mode == 'min':
            self.is_better = lambda current, best: current < best - delta
        else:
            raise ValueError(f"mode must be 'max' or 'min', got {mode}")
    
    def __call__(
        self, 
        score: float, 
        model: torch.nn.Module,
        epoch: int = 0
    ) -> bool:
        """
        检查是否应该早停
        
        Args:
            score: 当前的验证指标
            model: 模型（用于保存最佳状态）
            epoch: 当前epoch
        
        Returns:
            bool: 是否发生了改善
        """
        improved = False
        
        if self.best_score is None:
            # 第一次调用
            self.best_score = score
            self.best_epoch = epoch
            self._save_checkpoint(model)
            improved = True
            
        elif self.is_better(score, self.best_score):
            # 有改善
            if self.verbose:
                improvement = score - self.best_score if self.mode == 'max' else self.best_score - score
                print(f"[EarlyStopping] Improved: {self.best_score:.4f} -> {score:.4f} (+{improvement:.4f})")
            
            self.best_score = score
            self.best_epoch = epoch
            self.counter = 0
            self._save_checkpoint(model)
            improved = True
            
        else:
            # 无改善
            self.counter += 1
            if self.verbose:
                print(f"[EarlyStopping] No improvement for {self.counter}/{self.patience} epochs. "
                      f"Best: {self.best_score:.4f} at epoch {self.best_epoch}")
            
            if self.counter >= self.patience:
                self.early_stop = True
                if self.verbose:
                    print(f"[EarlyStopping] ⚠️ Early stopping triggered! "
                          f"Best score: {self.best_score:.4f} at epoch {self.best_epoch}")
        
        return improved
    
    def _save_checkpoint(self, model: torch.nn.Module):
        """保存模型checkpoint"""
        if self.save_path:
            Path(self.save_path).parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), self.save_path)
            if self.verbose:
                print(f"[EarlyStopping] Saved best model to {self.save_path}")
    
    def load_best_model(self, model: torch.nn.Module) -> torch.nn.Module:
        """加载最佳模型"""
        if self.save_path and Path(self.save_path).exists():
            model.load_state_dict(torch.load(self.save_path))
            print(f"[EarlyStopping] Loaded best model from {self.save_path}")
        return model
    
    def reset(self):
        """重置状态"""
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_epoch = 0
    
    def get_summary(self) -> dict:
        """获取早停摘要"""
        return {
            'best_score': self.best_score,
            'best_epoch': self.best_epoch,
            'patience': self.patience,
            'mode': self.mode,
            'triggered': self.early_stop,
            'epochs_without_improvement': self.counter
        }

