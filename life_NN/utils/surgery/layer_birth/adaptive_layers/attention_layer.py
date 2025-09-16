# -*- coding: utf-8 -*-
"""
注意力层实现

提供简化的自注意力机制。

作者：DengLinWarehouse
版本：v1.0 - 注意力层模块
"""

import torch
import torch.nn as nn
import math


class SimpleSelfAttention(nn.Module):
    """简化的自注意力机制"""
    
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.query = nn.Linear(dim, dim, bias=False)
        self.key = nn.Linear(dim, dim, bias=False)
        self.value = nn.Linear(dim, dim, bias=False)
        self.scale = 1.0 / math.sqrt(dim)
        
        # 小初始化，减少对现有学习的干扰
        for layer in [self.query, self.key, self.value]:
            nn.init.kaiming_normal_(layer.weight, nonlinearity="linear")
            layer.weight.data *= 0.1
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, D = x.shape
        
        q = self.query(x)  # [B, D]
        k = self.key(x)    # [B, D]
        v = self.value(x)  # [B, D]
        
        # 简化的自注意力：每个样本内部的注意力
        attention_weights = torch.softmax(q * k * self.scale, dim=-1)  # [B, D]
        out = attention_weights * v  # [B, D]
        
        return out
    
    def get_attention_weights(self, x: torch.Tensor) -> torch.Tensor:
        """获取注意力权重（用于可视化）"""
        with torch.no_grad():
            q = self.query(x)
            k = self.key(x)
            attention_weights = torch.softmax(q * k * self.scale, dim=-1)
            return attention_weights


class MultiHeadSelfAttention(nn.Module):
    """多头自注意力机制"""
    
    def __init__(self, dim: int, num_heads: int = 8):
        super().__init__()
        assert dim % num_heads == 0
        
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        
        self.query = nn.Linear(dim, dim, bias=False)
        self.key = nn.Linear(dim, dim, bias=False)
        self.value = nn.Linear(dim, dim, bias=False)
        self.output = nn.Linear(dim, dim, bias=False)
        
        # 小初始化
        for layer in [self.query, self.key, self.value, self.output]:
            nn.init.kaiming_normal_(layer.weight, nonlinearity="linear")
            layer.weight.data *= 0.1
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, D = x.shape
        
        # 生成Q, K, V
        q = self.query(x).view(B, self.num_heads, self.head_dim)  # [B, H, D/H]
        k = self.key(x).view(B, self.num_heads, self.head_dim)    # [B, H, D/H]
        v = self.value(x).view(B, self.num_heads, self.head_dim)  # [B, H, D/H]
        
        # 计算注意力分数
        attention_scores = torch.sum(q * k, dim=-1) * self.scale  # [B, H]
        attention_weights = torch.softmax(attention_scores, dim=-1)  # [B, H]
        
        # 应用注意力权重
        out = attention_weights.unsqueeze(-1) * v  # [B, H, D/H]
        out = out.view(B, D)  # [B, D]
        
        # 输出投影
        out = self.output(out)
        
        return out


class CrossAttention(nn.Module):
    """交叉注意力机制"""
    
    def __init__(self, query_dim: int, key_value_dim: int, output_dim: int):
        super().__init__()
        self.query_dim = query_dim
        self.key_value_dim = key_value_dim
        self.output_dim = output_dim
        
        self.query = nn.Linear(query_dim, output_dim, bias=False)
        self.key = nn.Linear(key_value_dim, output_dim, bias=False)
        self.value = nn.Linear(key_value_dim, output_dim, bias=False)
        self.scale = 1.0 / math.sqrt(output_dim)
        
        # 小初始化
        for layer in [self.query, self.key, self.value]:
            nn.init.kaiming_normal_(layer.weight, nonlinearity="linear")
            layer.weight.data *= 0.1
    
    def forward(self, query: torch.Tensor, key_value: torch.Tensor) -> torch.Tensor:
        """
        参数:
            query: [B, query_dim]
            key_value: [B, key_value_dim]
        """
        q = self.query(query)      # [B, output_dim]
        k = self.key(key_value)    # [B, output_dim]
        v = self.value(key_value)  # [B, output_dim]
        
        # 计算注意力
        attention_weights = torch.softmax(q * k * self.scale, dim=-1)  # [B, output_dim]
        out = attention_weights * v  # [B, output_dim]
        
        return out
