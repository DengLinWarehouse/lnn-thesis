"""
LifeAdapter - 神经元级进化残差适配器
====================================

用于处理残差连接中的维度不匹配问题。
支持：
1. 全连接层 (LifeLinear) 的维度适配
2. 卷积层 (LifeConv2d) 的通道/空间适配

创建日期: 2025-12-18
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

from src.core.life_linear import LifeLinear
from src.core.life_conv import LifeConv2d


class LifeAdapter(nn.Module):
    """
    卷积残差适配器（神经元级进化）
    
    用于 ResNet 等架构中的 skip connection，
    当输入通道数或空间尺寸与输出不匹配时，使用 1x1 卷积进行投影。
    
    Args:
        in_channels: 输入通道数
        out_channels: 输出通道数
        stride: 空间下采样步长（默认 1）
    """
    
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        
        # 只有当维度不匹配或需要下采样时才创建投影层
        self.projection: Optional[LifeConv2d] = None
        
        if in_channels != out_channels or stride != 1:
            self._init_projection()
    
    def _init_projection(self):
        """初始化 1x1 投影卷积"""
        self.projection = LifeConv2d(
            self.in_channels, 
            self.out_channels,
            kernel_size=1,
            stride=self.stride,
            padding=0,
            bias=False
        )
        # 正交初始化，尽量保持信息
        nn.init.orthogonal_(self.projection.weight.view(self.out_channels, -1))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, C, H, W] 输入特征图
            
        Returns:
            [B, out_channels, H', W'] 适配后的特征图
        """
        if self.projection is None:
            return x
        return self.projection(x)
    
    def sync_prune_output(self, optimizer: torch.optim.Optimizer, keep_indices: torch.Tensor):
        """
        同步主干的输出剪枝（调整适配器的输出通道）
        
        当主干的输出通道被剪枝时调用。
        
        Args:
            optimizer: 优化器
            keep_indices: 保留的通道索引
        """
        if self.projection is None:
            # 如果没有投影层，需要创建一个
            if len(keep_indices) != self.out_channels:
                # 维度改变，需要投影
                self.out_channels = len(keep_indices)
                self._init_projection()
                # 添加新参数到优化器
                optimizer.add_param_group({'params': self.projection.parameters()})
            return
        
        # 剪枝投影层的输出通道
        self.projection.prune_out_channels(optimizer, keep_indices)
        self.out_channels = len(keep_indices)
    
    def sync_prune_input(self, optimizer: torch.optim.Optimizer, keep_indices: torch.Tensor):
        """
        同步上游的输出剪枝（调整适配器的输入通道）
        
        当适配器的输入层（skip connection 的起点）被剪枝时调用。
        
        Args:
            optimizer: 优化器
            keep_indices: 保留的通道索引
        """
        if self.projection is None:
            # 输入维度变化，可能需要创建投影层
            new_in = len(keep_indices)
            if new_in != self.out_channels:
                self.in_channels = new_in
                self._init_projection()
                optimizer.add_param_group({'params': self.projection.parameters()})
            else:
                self.in_channels = new_in
            return
        
        # 剪枝投影层的输入通道
        self.projection.prune_in_channels(optimizer, keep_indices)
        self.in_channels = len(keep_indices)
    
    def sync_grow_output(self, optimizer: torch.optim.Optimizer, n_new: int):
        """
        同步主干的输出生长（调整适配器的输出通道）
        
        Args:
            optimizer: 优化器
            n_new: 新增的通道数
        """
        if self.projection is None:
            # 需要创建投影层
            self.out_channels += n_new
            if self.in_channels != self.out_channels:
                self._init_projection()
                optimizer.add_param_group({'params': self.projection.parameters()})
            return
        
        # 扩展投影层的输出通道
        self.projection.grow_out_channels(optimizer, n_new)
        self.out_channels += n_new
    
    def sync_grow_input(self, optimizer: torch.optim.Optimizer, n_new: int):
        """
        同步上游的输出生长（调整适配器的输入通道）
        
        Args:
            optimizer: 优化器
            n_new: 新增的通道数
        """
        if self.projection is None:
            new_in = self.in_channels + n_new
            if new_in != self.out_channels:
                self.in_channels = new_in
                self._init_projection()
                optimizer.add_param_group({'params': self.projection.parameters()})
            else:
                self.in_channels = new_in
            return
        
        # 扩展投影层的输入通道
        self.projection.grow_in_channels(optimizer, n_new)
        self.in_channels += n_new


class LifeLinearAdapter(nn.Module):
    """
    全连接层残差适配器（神经元级进化）
    
    用于全连接网络中的 skip connection。
    
    Args:
        in_features: 输入维度
        out_features: 输出维度
    """
    
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.projection: Optional[LifeLinear] = None
        
        if in_features != out_features:
            self._init_projection()
    
    def _init_projection(self):
        """初始化投影层"""
        self.projection = LifeLinear(self.in_features, self.out_features, bias=False)
        nn.init.orthogonal_(self.projection.weight)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.projection is None:
            return x
        return self.projection(x)
    
    def sync_prune_output(self, optimizer: torch.optim.Optimizer, keep_indices: torch.Tensor):
        """同步输出剪枝"""
        if self.projection is None:
            if len(keep_indices) != self.out_features:
                self.out_features = len(keep_indices)
                self._init_projection()
                optimizer.add_param_group({'params': self.projection.parameters()})
            return
        
        self.projection.prune_out_dim(optimizer, keep_indices)
        self.out_features = len(keep_indices)
    
    def sync_prune_input(self, optimizer: torch.optim.Optimizer, keep_indices: torch.Tensor):
        """同步输入剪枝"""
        if self.projection is None:
            new_in = len(keep_indices)
            if new_in != self.out_features:
                self.in_features = new_in
                self._init_projection()
                optimizer.add_param_group({'params': self.projection.parameters()})
            else:
                self.in_features = new_in
            return
        
        self.projection.prune_in_dim(optimizer, keep_indices)
        self.in_features = len(keep_indices)
    
    def sync_grow_output(self, optimizer: torch.optim.Optimizer, n_new: int):
        """同步输出生长"""
        if self.projection is None:
            self.out_features += n_new
            if self.in_features != self.out_features:
                self._init_projection()
                optimizer.add_param_group({'params': self.projection.parameters()})
            return
        
        self.projection.grow_out_dim(optimizer, n_new)
        self.out_features += n_new
    
    def sync_grow_input(self, optimizer: torch.optim.Optimizer, n_new: int):
        """同步输入生长"""
        if self.projection is None:
            new_in = self.in_features + n_new
            if new_in != self.out_features:
                self.in_features = new_in
                self._init_projection()
                optimizer.add_param_group({'params': self.projection.parameters()})
            else:
                self.in_features = new_in
            return
        
        self.projection.grow_in_dim(optimizer, n_new)
        self.in_features += n_new

