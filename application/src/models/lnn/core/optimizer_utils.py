# -*- coding: utf-8 -*-
"""
优化器状态管理工具
==================

处理剪枝/生长操作后的优化器状态迁移。

创建日期: 2025-12-25
"""

import torch
import torch.nn as nn
from torch.optim import Optimizer
from typing import Optional


class OptimizerPatcher:
    """
    优化器状态补丁器
    
    在剪枝或生长操作后，正确迁移优化器的内部状态（如动量、方差等）。
    """
    
    @staticmethod
    def patch_optimizer(optimizer: Optimizer, old_param: nn.Parameter, 
                       new_param: nn.Parameter, keep_indices: torch.Tensor, dim: int = 0):
        """
        剪枝后迁移优化器状态
        
        Args:
            optimizer: 优化器实例
            old_param: 旧参数
            new_param: 新参数（已切片）
            keep_indices: 保留的索引
            dim: 切片维度
        """
        # 更新 param_groups 中的参数引用
        for group in optimizer.param_groups:
            for i, param in enumerate(group['params']):
                if param is old_param:
                    group['params'][i] = new_param
                    break
        
        if old_param not in optimizer.state:
            return
        
        old_state = optimizer.state[old_param]
        new_state = {}
        
        device = keep_indices.device
        keep_indices = keep_indices.to(device)
        
        for key, value in old_state.items():
            if isinstance(value, torch.Tensor):
                if value.dim() == 0:
                    # 标量状态直接复制
                    new_state[key] = value.clone()
                elif value.shape == old_param.shape:
                    # 与参数形状相同的状态需要切片
                    new_state[key] = value.index_select(dim, keep_indices.to(value.device)).clone()
                else:
                    # 形状不匹配，直接复制
                    new_state[key] = value.clone()
            else:
                new_state[key] = value
        
        del optimizer.state[old_param]
        optimizer.state[new_param] = new_state

    @staticmethod
    def patch_optimizer_growth(optimizer: Optimizer, old_param: nn.Parameter, 
                              new_param: nn.Parameter, n_new: int, dim: int = 0):
        """
        生长后迁移优化器状态
        
        Args:
            optimizer: 优化器实例
            old_param: 旧参数
            new_param: 新参数（已扩展）
            n_new: 新增的元素数量
            dim: 扩展维度
        """
        # 更新 param_groups 中的参数引用
        for group in optimizer.param_groups:
            for i, param in enumerate(group['params']):
                if param is old_param:
                    group['params'][i] = new_param
                    break
        
        if old_param not in optimizer.state:
            return
        
        old_state = optimizer.state[old_param]
        new_state = {}
        device = new_param.device
        
        for key, value in old_state.items():
            if isinstance(value, torch.Tensor):
                if value.dim() == 0:
                    new_state[key] = value.clone()
                elif value.shape == old_param.shape:
                    # 构建扩展形状
                    ext_shape = list(value.shape)
                    ext_shape[dim] = n_new
                    
                    if 'exp_avg_sq' in key:
                        # 二阶矩使用平均值初始化（避免Adam学习率过大）
                        avg_var = value.mean().item()
                        extension = torch.full(ext_shape, avg_var, device=device, dtype=value.dtype)
                    else:
                        # 一阶矩和其他状态初始化为0
                        extension = torch.zeros(ext_shape, device=device, dtype=value.dtype)
                    
                    new_state[key] = torch.cat([value, extension], dim=dim)
                else:
                    new_state[key] = value.clone()
            else:
                new_state[key] = value
        
        del optimizer.state[old_param]
        optimizer.state[new_param] = new_state
    
    @staticmethod
    def migrate_1d_param_state(optimizer: Optimizer, old_param: nn.Parameter,
                                new_param: nn.Parameter, keep_indices: torch.Tensor):
        """
        迁移一维参数的优化器状态（如bias）
        
        Args:
            optimizer: 优化器实例
            old_param: 旧参数
            new_param: 新参数
            keep_indices: 保留的索引
        """
        OptimizerPatcher.patch_optimizer(optimizer, old_param, new_param, keep_indices, dim=0)
    
    @staticmethod
    def grow_1d_param_state(optimizer: Optimizer, old_param: nn.Parameter,
                            new_param: nn.Parameter, n_new: int):
        """
        扩展一维参数的优化器状态
        
        Args:
            optimizer: 优化器实例
            old_param: 旧参数
            new_param: 新参数
            n_new: 新增数量
        """
        OptimizerPatcher.patch_optimizer_growth(optimizer, old_param, new_param, n_new, dim=0)

