# -*- coding: utf-8 -*-
"""
自适应激活函数实现

提供多种激活函数和自适应选择机制。

作者：DengLinWarehouse
版本：v1.0 - 激活函数模块
"""

import torch
import torch.nn as nn
import math


class AdaptiveActivation(nn.Module):
    """自适应激活函数 - 在多种激活函数之间动态选择"""
    
    def __init__(self):
        super().__init__()
        # 激活函数选择权重
        self.weights = nn.Parameter(torch.ones(4) / 4)  # ReLU, GELU, Swish, Tanh
        
        # 预定义激活函数
        self.relu = nn.ReLU()
        self.gelu = nn.GELU()
        self.swish = Swish()
        self.tanh = nn.Tanh()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = torch.softmax(self.weights, dim=0)
        
        # 计算各激活函数的输出
        relu_out = self.relu(x)
        gelu_out = self.gelu(x)
        swish_out = self.swish(x)
        tanh_out = self.tanh(x)
        
        # 加权组合
        out = (weights[0] * relu_out + 
               weights[1] * gelu_out + 
               weights[2] * swish_out + 
               weights[3] * tanh_out)
        
        return out
    
    def get_activation_weights(self) -> torch.Tensor:
        """获取当前激活函数权重"""
        return torch.softmax(self.weights, dim=0)
    
    def get_dominant_activation(self) -> str:
        """获取主导激活函数"""
        weights = self.get_activation_weights()
        dominant_idx = torch.argmax(weights).item()
        activation_names = ['ReLU', 'GELU', 'Swish', 'Tanh']
        return activation_names[dominant_idx]


class Swish(nn.Module):
    """Swish激活函数"""
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(x)


class Mish(nn.Module):
    """Mish激活函数"""
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.tanh(torch.nn.functional.softplus(x))


class GELU(nn.Module):
    """GELU激活函数（自定义实现）"""
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return 0.5 * x * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * torch.pow(x, 3))))


class LeakyReLU(nn.Module):
    """LeakyReLU激活函数"""
    
    def __init__(self, negative_slope: float = 0.01):
        super().__init__()
        self.negative_slope = negative_slope
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.where(x >= 0, x, self.negative_slope * x)
