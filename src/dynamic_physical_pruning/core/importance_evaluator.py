# -*- coding: utf-8 -*-
"""
重要性评估器
============

包含神经元级和连接级的重要性评估器。

创建日期: 2025-12-25
"""

import torch
import torch.nn as nn
from typing import Optional


class FisherImportanceEvaluator:
    """
    基于Fisher信息量的神经元重要性评估器（神经元级进化使用）
    
    计算方式：
        importance_i = E[(activation_i * gradient_i)^2]
        
    使用指数移动平均(EMA)平滑重要性分数。
    """
    
    def __init__(self, layer: nn.Module, beta: float = 0.99):
        """
        Args:
            layer: 要评估的层
            beta: EMA系数，越大越平滑
        """
        self.layer = layer
        self.beta = beta
        self.accumulated_score: Optional[torch.Tensor] = None
        self.forward_handle = None
        self.backward_handle = None
        self.hook_handle = None
        self._activation: Optional[torch.Tensor] = None

    def attach(self):
        """挂载前向和后向钩子"""
        if self.forward_handle is not None:
            return
        self.forward_handle = self.layer.register_forward_hook(self._forward_hook)
        self.hook_handle = self.forward_handle
        self.backward_handle = self.layer.register_full_backward_hook(self._backward_hook)

    def detach(self):
        """移除钩子"""
        if self.forward_handle:
            self.forward_handle.remove()
            self.forward_handle = None
            self.hook_handle = None
        if self.backward_handle:
            self.backward_handle.remove()
            self.backward_handle = None
        self._activation = None

    def reset(self):
        """重置累积分数"""
        self.accumulated_score = None
        self._activation = None

    def get_score(self) -> torch.Tensor:
        """获取重要性分数"""
        if self.accumulated_score is None:
            # 返回默认分数
            if hasattr(self.layer, 'out_features'):
                dim = self.layer.out_features
            elif hasattr(self.layer, 'out_channels'):
                dim = self.layer.out_channels
            else:
                dim = self.layer.weight.shape[0]
            
            device = self.layer.weight.device if hasattr(self.layer, 'weight') else 'cpu'
            return torch.ones(dim, device=device)
        return self.accumulated_score.clone()

    def _forward_hook(self, module, input, output):
        """前向钩子：缓存激活值"""
        self._activation = output

    def _backward_hook(self, module, grad_input, grad_output):
        """后向钩子：计算Fisher重要性"""
        if self._activation is None:
            return
        
        grad = grad_output[0]
        act = self._activation
        
        if grad.shape != act.shape:
            self._activation = None
            return
        
        # 计算 (activation * gradient)^2
        product = act * grad
        score = product.pow(2)
        
        # 根据维度聚合
        if score.dim() == 2:
            # Linear层: [batch, features] -> [features]
            batch_score = score.mean(dim=0)
        elif score.dim() == 4:
            # Conv2d层: [batch, channels, H, W] -> [channels]
            batch_score = score.mean(dim=[0, 2, 3])
        else:
            batch_score = score.mean(dim=0)
        
        # EMA更新
        if self.accumulated_score is None:
            self.accumulated_score = batch_score.detach()
        else:
            if self.accumulated_score.shape != batch_score.shape:
                # 维度变化，重新初始化
                self.accumulated_score = batch_score.detach()
            else:
                self.accumulated_score = (
                    self.beta * self.accumulated_score + 
                    (1 - self.beta) * batch_score.detach()
                )
        
        self._activation = None


class ConnectionImportanceEvaluator:
    """
    基于Taylor一阶近似的连接重要性评估器（连接级进化使用）
    
    计算方式：
        importance_ij = |w_ij| * |∂L/∂w_ij|
    """
    
    def __init__(self, layer: nn.Module, beta: float = 0.99):
        """
        Args:
            layer: 要评估的层（需要有connection_weights属性）
            beta: EMA系数
        """
        self.layer = layer
        self.beta = beta
        self.hook_handle = None
        self._is_attached = False
        
    def attach(self):
        """挂载梯度钩子"""
        if self._is_attached:
            return
        
        # 确定权重参数
        if hasattr(self.layer, 'connection_weights'):
            param = self.layer.connection_weights
        elif hasattr(self.layer, 'weight_values'):
            param = self.layer.weight_values
        else:
            raise ValueError("Layer must have connection_weights or weight_values attribute")
        
        def hook(grad: torch.Tensor) -> torch.Tensor:
            with torch.no_grad():
                # |w| * |∂L/∂w|
                importance = (param.abs() * grad.abs()).detach()
                
                if hasattr(self.layer, 'connection_importance'):
                    current = self.layer.connection_importance
                    
                    if current.sum() == 0 or current.shape != importance.shape:
                        self.layer.connection_importance = importance
                    else:
                        self.layer.connection_importance = (
                            self.beta * current + (1 - self.beta) * importance
                        )
            
            return grad
        
        self.hook_handle = param.register_hook(hook)
        self._is_attached = True
        
    def detach(self):
        """移除梯度钩子"""
        if self.hook_handle is not None:
            self.hook_handle.remove()
            self.hook_handle = None
        self._is_attached = False
        
    def reset(self):
        """重置重要性分数"""
        if hasattr(self.layer, 'connection_importance'):
            device = self.layer.connection_importance.device
            self.layer.connection_importance = torch.zeros_like(
                self.layer.connection_importance
            )
        
    def get_importance(self) -> torch.Tensor:
        """获取当前连接重要性分数"""
        if hasattr(self.layer, 'connection_importance'):
            importance = self.layer.connection_importance
            
            if importance.sum() == 0:
                # 使用权重绝对值作为后备
                if hasattr(self.layer, 'connection_weights'):
                    return self.layer.connection_weights.abs().detach()
                elif hasattr(self.layer, 'weight_values'):
                    return self.layer.weight_values.abs().detach()
            
            return importance.detach()
        
        raise ValueError("Layer must have connection_importance attribute")
    
    @property
    def is_attached(self) -> bool:
        return self._is_attached

