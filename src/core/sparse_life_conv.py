"""
SparseLifeConv2d - 基于 COO 稀疏张量的生命卷积层
===================================================

实现卷积层的连接级物理剪枝，支持训练中真实删除/添加单个连接。

核心特性：
1. 使用 COO 格式存储权重，仅保存非零连接
2. 支持连接级物理剪枝（真实删除，非置零）
3. 支持连接级物理生长（添加新连接）
4. 自动检测并删除死亡滤波器

注意：卷积稀疏比全连接层复杂，因为稀疏卷积的 GPU 加速较差。
     本实现采用"逻辑稀疏 + 物理密集"策略，使用 mask 进行训练，
     但在内存中物理存储稀疏索引，以便追踪真实的连接。

创建日期: 2025-12-16
版本: v1.0
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Optimizer
from typing import Optional, Tuple, Union
import random


class SparseLifeConv2d(nn.Module):
    """
    稀疏生命卷积层 - 支持连接级物理剪枝
    
    由于 PyTorch 稀疏卷积支持有限，本层采用混合策略：
    - 使用稀疏 COO 索引追踪活跃连接
    - 前向传播使用密集权重 + 稀疏掩码
    - 剪枝/生长操作物理修改索引和权重
    
    Attributes:
        in_channels: 输入通道数
        out_channels: 输出通道数（可变）
        kernel_size: 卷积核大小
        connection_indices: [4, num_connections] 连接索引 (out_c, in_c, kh, kw)
        connection_weights: [num_connections] 连接权重（可训练参数）
        connection_importance: [num_connections] 连接重要性分数
    """
    
    def __init__(
        self, 
        in_channels: int, 
        out_channels: int, 
        kernel_size: Union[int, Tuple[int, int]], 
        stride: Union[int, Tuple[int, int]] = 1,
        padding: Union[int, Tuple[int, int]] = 0,
        dilation: Union[int, Tuple[int, int]] = 1,
        groups: int = 1,
        bias: bool = True
    ):
        super().__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self._original_out_channels = out_channels
        
        self.kernel_size = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size)
        self.stride = stride if isinstance(stride, tuple) else (stride, stride)
        self.padding = padding if isinstance(padding, tuple) else (padding, padding)
        self.dilation = dilation if isinstance(dilation, tuple) else (dilation, dilation)
        self.groups = groups
        
        assert groups == 1, "SparseLifeConv2d currently only supports groups=1"
        
        # 计算总连接数
        kh, kw = self.kernel_size
        total_connections = out_channels * in_channels * kh * kw
        
        # 生成全连接的索引
        # connection_indices: [4, total_connections] -> (out_c, in_c, kh, kw)
        indices = []
        for oc in range(out_channels):
            for ic in range(in_channels):
                for h in range(kh):
                    for w in range(kw):
                        indices.append([oc, ic, h, w])
        
        indices = torch.tensor(indices, dtype=torch.long).T  # [4, total_connections]
        self.register_buffer('connection_indices', indices)
        
        # 权重值（可训练参数）
        weight_values = torch.empty(total_connections)
        # Kaiming 初始化
        nn.init.kaiming_normal_(
            weight_values.view(out_channels, in_channels, kh, kw), 
            mode='fan_out', nonlinearity='relu'
        )
        weight_values = weight_values.view(-1)
        self.connection_weights = nn.Parameter(weight_values)
        
        # Bias
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_channels))
        else:
            self.register_parameter('bias', None)
        
        # 连接重要性分数
        self.register_buffer('connection_importance', torch.zeros(total_connections))
        
        # 统计信息
        self._pruned_count = 0
        self._grown_count = 0
        
    @property
    def num_connections(self) -> int:
        """当前活跃连接数"""
        return self.connection_weights.numel()
    
    @property
    def max_connections(self) -> int:
        """最大可能连接数"""
        kh, kw = self.kernel_size
        return self._original_out_channels * self.in_channels * kh * kw
    
    @property
    def sparsity(self) -> float:
        """稀疏度 = 1 - (当前连接数 / 最大连接数)"""
        return 1.0 - (self.num_connections / self.max_connections)
    
    @property
    def density(self) -> float:
        """密度 = 当前连接数 / 最大连接数"""
        return self.num_connections / self.max_connections
    
    def _build_dense_weight(self) -> torch.Tensor:
        """从稀疏表示构建密集权重张量"""
        kh, kw = self.kernel_size
        device = self.connection_weights.device
        
        # 创建零张量
        dense_weight = torch.zeros(
            self.out_channels, self.in_channels, kh, kw,
            device=device, dtype=self.connection_weights.dtype
        )
        
        # 使用索引填充非零值
        oc = self.connection_indices[0]
        ic = self.connection_indices[1]
        h = self.connection_indices[2]
        w = self.connection_indices[3]
        
        dense_weight[oc, ic, h, w] = self.connection_weights
        
        return dense_weight
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        卷积前向传播
        
        由于 PyTorch 对稀疏卷积支持有限，使用密集权重进行计算。
        """
        # 构建密集权重
        weight = self._build_dense_weight()
        
        # 标准卷积
        output = F.conv2d(
            x, weight, self.bias,
            self.stride, self.padding, self.dilation, self.groups
        )
        
        return output
    
    def get_dense_weight(self) -> torch.Tensor:
        """获取稠密格式的权重矩阵（用于调试和可视化）"""
        return self._build_dense_weight()
    
    @torch.no_grad()
    def prune_connections(self, optimizer: Optimizer, keep_mask: torch.Tensor) -> int:
        """
        物理删除连接
        
        Args:
            optimizer: 优化器（用于状态迁移）
            keep_mask: 布尔张量 [num_connections]，True 表示保留
            
        Returns:
            删除的连接数
        """
        num_before = self.num_connections
        keep_indices = torch.where(keep_mask)[0]
        
        if keep_indices.numel() == num_before:
            return 0  # 无需剪枝
        
        if keep_indices.numel() == 0:
            # 至少保留一个连接
            print("[SparseLifeConv2d] 警告：尝试删除所有连接，保留重要性最高的连接")
            best_idx = torch.argmax(self.connection_importance)
            keep_indices = best_idx.unsqueeze(0)
        
        # 1. 保存旧参数引用
        old_weights = self.connection_weights
        
        # 2. 物理切片
        new_indices = self.connection_indices[:, keep_indices].clone()
        new_weights = old_weights.data[keep_indices].clone()
        new_importance = self.connection_importance[keep_indices].clone()
        
        # 3. 更新 buffer 和参数
        self.connection_indices = new_indices
        self.connection_weights = nn.Parameter(new_weights)
        self.connection_importance = new_importance
        
        # 4. 优化器状态迁移
        self._migrate_optimizer_state_prune(optimizer, old_weights, self.connection_weights, keep_indices)
        
        # 5. 检查死亡滤波器
        # 注意：这里只检测，不删除。实际删除由外部调用 prune_dead_filters_with_callback() 处理
        dead_filters = self._check_dead_filters()
        if dead_filters > 0:
            print(f"[SparseLifeConv2d] 检测到 {dead_filters} 个死亡滤波器 (待后续级联同步时删除)")
        
        num_pruned = num_before - self.num_connections
        self._pruned_count += num_pruned
        
        return num_pruned
    
    def _check_dead_filters(self) -> int:
        """检查有多少滤波器的所有连接都被删除"""
        out_c_indices = self.connection_indices[0]
        alive_filters = torch.unique(out_c_indices)
        return self.out_channels - alive_filters.numel()
    
    @torch.no_grad()
    def prune_dead_filters_with_callback(self, optimizer: Optimizer) -> Tuple[int, Optional[torch.Tensor]]:
        """
        物理删除死亡滤波器，并返回存活滤波器索引供级联同步
        
        Returns:
            (删除的滤波器数, 存活滤波器索引) 或 (0, None) 如果无需删除
        """
        out_c_indices = self.connection_indices[0]
        alive_filters = torch.unique(out_c_indices).sort().values
        
        if alive_filters.numel() >= self.out_channels:
            return 0, None
        
        dead_count = self.out_channels - alive_filters.numel()
        print(f"[SparseLifeConv2d] 物理删除 {dead_count} 个死亡滤波器...")
        
        device = self.connection_indices.device
        
        # 创建旧索引到新索引的映射
        old_to_new = torch.zeros(self.out_channels, dtype=torch.long, device=device)
        old_to_new[alive_filters] = torch.arange(alive_filters.numel(), device=device)
        
        # 更新连接索引中的输出通道索引
        new_out_c = old_to_new[self.connection_indices[0]]
        self.connection_indices = torch.stack([
            new_out_c,
            self.connection_indices[1],
            self.connection_indices[2],
            self.connection_indices[3]
        ])
        
        # 更新维度
        old_out_channels = self.out_channels
        self.out_channels = alive_filters.numel()
        
        # 更新 bias
        if self.bias is not None:
            old_bias = self.bias
            new_bias_data = old_bias.data[alive_filters].clone()
            self.bias = nn.Parameter(new_bias_data)
            
            # 迁移 bias 的优化器状态
            self._migrate_optimizer_state_prune(
                optimizer, old_bias, self.bias, alive_filters
            )
        
        return dead_count, alive_filters
    
    def _migrate_optimizer_state_prune(self, optimizer: Optimizer,
                                        old_param: nn.Parameter,
                                        new_param: nn.Parameter,
                                        keep_indices: torch.Tensor):
        """剪枝时的优化器状态迁移"""
        # 替换 param_groups 中的参数引用
        for group in optimizer.param_groups:
            for i, p in enumerate(group['params']):
                if p is old_param:
                    group['params'][i] = new_param
                    break
        
        # 迁移状态
        if old_param not in optimizer.state:
            return
        
        old_state = optimizer.state[old_param]
        new_state = {}
        
        for key, val in old_state.items():
            if isinstance(val, torch.Tensor):
                if val.dim() == 0:
                    new_state[key] = val.clone()
                elif val.shape == old_param.shape:
                    new_state[key] = val[keep_indices].clone()
                else:
                    new_state[key] = val.clone()
            else:
                new_state[key] = val
        
        del optimizer.state[old_param]
        optimizer.state[new_param] = new_state
    
    @torch.no_grad()
    def grow_connections(self, optimizer: Optimizer,
                         new_indices: torch.Tensor,
                         init_strategy: str = 'noise',
                         noise_scale: float = 1e-4) -> int:
        """
        物理添加新连接
        
        Args:
            optimizer: 优化器
            new_indices: [4, num_new] 新连接的 (out_c, in_c, kh, kw) 索引
            init_strategy: 'noise' 或 'zero'
            noise_scale: 噪声初始化的标准差
            
        Returns:
            成功添加的连接数
        """
        num_new = new_indices.size(1)
        if num_new == 0:
            return 0
        
        device = self.connection_weights.device
        new_indices = new_indices.to(device)
        
        # 检查新连接是否已存在
        existing = set()
        for i in range(self.connection_indices.size(1)):
            key = tuple(self.connection_indices[:, i].tolist())
            existing.add(key)
        
        valid_new = []
        kh, kw = self.kernel_size
        for i in range(num_new):
            key = tuple(new_indices[:, i].tolist())
            oc, ic, h, w = key
            # 边界检查
            if oc < self.out_channels and ic < self.in_channels and h < kh and w < kw:
                if key not in existing:
                    valid_new.append(i)
                    existing.add(key)
        
        if len(valid_new) == 0:
            return 0
        
        valid_indices = torch.tensor(valid_new, device=device)
        new_indices = new_indices[:, valid_indices]
        num_new = new_indices.size(1)
        
        # 保存旧参数
        old_weights = self.connection_weights
        
        # 创建新连接权重
        if init_strategy == 'noise':
            new_weights = torch.randn(num_new, device=device) * noise_scale
        else:
            new_weights = torch.zeros(num_new, device=device)
        
        # 物理拼接
        new_connection_indices = torch.cat([self.connection_indices, new_indices], dim=1)
        new_connection_weights = torch.cat([old_weights.data, new_weights])
        new_importance = torch.cat([
            self.connection_importance,
            torch.zeros(num_new, device=device)
        ])
        
        # 更新参数
        self.connection_indices = new_connection_indices
        self.connection_weights = nn.Parameter(new_connection_weights)
        self.connection_importance = new_importance
        
        # 优化器状态迁移
        self._migrate_optimizer_state_grow(optimizer, old_weights, self.connection_weights, num_new)
        
        self._grown_count += num_new
        return num_new
    
    def _migrate_optimizer_state_grow(self, optimizer: Optimizer,
                                       old_param: nn.Parameter,
                                       new_param: nn.Parameter,
                                       num_new: int):
        """生长时的优化器状态迁移"""
        for group in optimizer.param_groups:
            for i, p in enumerate(group['params']):
                if p is old_param:
                    group['params'][i] = new_param
                    break
        
        if old_param not in optimizer.state:
            return
        
        old_state = optimizer.state[old_param]
        new_state = {}
        device = new_param.device
        
        for key, val in old_state.items():
            if isinstance(val, torch.Tensor):
                if val.dim() == 0:
                    new_state[key] = val.clone()
                elif val.shape == old_param.shape:
                    if 'exp_avg_sq' in key:
                        mean_var = val.mean()
                        extension = mean_var.expand(num_new).clone()
                    else:
                        extension = torch.zeros(num_new, device=device, dtype=val.dtype)
                    new_state[key] = torch.cat([val, extension])
                else:
                    new_state[key] = val.clone()
            else:
                new_state[key] = val
        
        del optimizer.state[old_param]
        optimizer.state[new_param] = new_state
    
    @torch.no_grad()
    def get_pruning_candidates(self, prune_ratio: float) -> torch.Tensor:
        """
        获取剪枝候选（基于连接重要性）
        
        Args:
            prune_ratio: 剪枝比例 (0.0-1.0)
            
        Returns:
            keep_mask: 布尔张量，True 表示保留
        """
        if prune_ratio <= 0:
            return torch.ones(self.num_connections, dtype=torch.bool,
                            device=self.connection_weights.device)
        
        importance = self.connection_importance
        
        if importance.sum() == 0:
            importance = self.connection_weights.abs()
        
        k = int(self.num_connections * prune_ratio)
        if k == 0:
            return torch.ones(self.num_connections, dtype=torch.bool,
                            device=self.connection_weights.device)
        
        threshold = torch.topk(importance, k, largest=False).values.max()
        keep_mask = importance > threshold
        
        if keep_mask.sum() == 0:
            best_idx = torch.argmax(importance)
            keep_mask[best_idx] = True
        
        return keep_mask
    
    @torch.no_grad()
    def get_growth_candidates(self, num_grow: int, strategy: str = 'random') -> torch.Tensor:
        """
        获取生长候选连接
        
        Args:
            num_grow: 要添加的连接数
            strategy: 'random' 随机选择
            
        Returns:
            new_indices: [4, num_grow] 新连接索引
        """
        if num_grow <= 0:
            return torch.empty((4, 0), dtype=torch.long, device=self.connection_weights.device)
        
        device = self.connection_weights.device
        kh, kw = self.kernel_size
        
        # 获取当前存在的连接
        existing = set()
        for i in range(self.connection_indices.size(1)):
            key = tuple(self.connection_indices[:, i].tolist())
            existing.add(key)
        
        # 计算所有可能的连接
        possible = []
        for oc in range(self.out_channels):
            for ic in range(self.in_channels):
                for h in range(kh):
                    for w in range(kw):
                        key = (oc, ic, h, w)
                        if key not in existing:
                            possible.append(key)
        
        if len(possible) == 0:
            return torch.empty((4, 0), dtype=torch.long, device=device)
        
        # 随机选择
        num_grow = min(num_grow, len(possible))
        selected = random.sample(possible, num_grow)
        
        indices = torch.tensor(selected, dtype=torch.long, device=device).T
        return indices
    
    @torch.no_grad()
    def prune_in_channels(self, optimizer: Optimizer, keep_indices: torch.Tensor) -> int:
        """
        输入通道剪枝（级联模式下使用）
        
        Args:
            optimizer: 优化器
            keep_indices: 要保留的输入通道索引
            
        Returns:
            删除的连接数
        """
        if keep_indices.numel() == self.in_channels:
            return 0
        
        device = self.connection_weights.device
        keep_indices = keep_indices.to(device)
        keep_set = set(keep_indices.tolist())
        
        # 找出需要保留的连接
        in_c_indices = self.connection_indices[1]
        keep_mask = torch.tensor(
            [c.item() in keep_set for c in in_c_indices],
            dtype=torch.bool, device=device
        )
        
        num_before = self.num_connections
        
        if keep_mask.sum() == 0:
            print("[SparseLifeConv2d] 警告：prune_in_channels 会删除所有连接")
            keep_mask[0] = True
        
        # 保存旧参数
        old_weights = self.connection_weights
        
        # 物理切片
        keep_conn_indices = torch.where(keep_mask)[0]
        new_connection_indices = self.connection_indices[:, keep_conn_indices].clone()
        new_connection_weights = old_weights.data[keep_conn_indices].clone()
        new_importance = self.connection_importance[keep_conn_indices].clone()
        
        # 重新映射输入通道索引
        old_to_new = torch.zeros(self.in_channels, dtype=torch.long, device=device)
        old_to_new[keep_indices] = torch.arange(keep_indices.numel(), device=device)
        new_in_c = old_to_new[new_connection_indices[1]]
        new_connection_indices = torch.stack([
            new_connection_indices[0],
            new_in_c,
            new_connection_indices[2],
            new_connection_indices[3]
        ])
        
        # 更新参数
        self.in_channels = keep_indices.numel()
        self.connection_indices = new_connection_indices
        self.connection_weights = nn.Parameter(new_connection_weights)
        self.connection_importance = new_importance
        
        # 优化器状态迁移
        self._migrate_optimizer_state_prune(optimizer, old_weights, self.connection_weights, keep_conn_indices)
        
        return num_before - self.num_connections
    
    @torch.no_grad()
    def grow_in_channels(self, optimizer: Optimizer, n_new: int,
                         strategy: str = 'noise', noise_scale: float = 1e-4,
                         parent_indices: Optional[torch.Tensor] = None) -> int:
        """
        输入通道生长（级联模式下使用）
        当上一层增加了滤波器，本层需要增加对应的输入通道。
        
        Args:
            optimizer: 优化器
            n_new: 新增的输入通道数量
            strategy: 'noise' 或 'zero'
            noise_scale: 噪声初始化的标准差
            parent_indices: 父滤波器索引（用于有丝分裂，可选）
            
        Returns:
            添加的连接数
        """
        if n_new <= 0:
            return 0
        
        device = self.connection_weights.device
        kh, kw = self.kernel_size
        old_in_channels = self.in_channels
        new_in_channels = old_in_channels + n_new
        
        # 为每个输出滤波器的每个新输入通道创建连接
        new_indices_list = []
        for oc in range(self.out_channels):
            for new_ic in range(old_in_channels, new_in_channels):
                for h in range(kh):
                    for w in range(kw):
                        new_indices_list.append([oc, new_ic, h, w])
        
        if len(new_indices_list) == 0:
            self.in_channels = new_in_channels
            return 0
        
        new_indices = torch.tensor(new_indices_list, dtype=torch.long, device=device).T
        
        # 保存旧参数
        old_weights = self.connection_weights
        
        # 创建新连接权重
        num_new_connections = new_indices.size(1)
        if strategy == 'noise':
            new_weights = torch.randn(num_new_connections, device=device) * noise_scale
        else:
            new_weights = torch.zeros(num_new_connections, device=device)
        
        # 物理拼接
        new_connection_indices = torch.cat([self.connection_indices, new_indices], dim=1)
        new_connection_weights = torch.cat([old_weights.data, new_weights])
        new_importance = torch.cat([
            self.connection_importance,
            torch.zeros(num_new_connections, device=device)
        ])
        
        # 更新参数
        self.in_channels = new_in_channels
        self.connection_indices = new_connection_indices
        self.connection_weights = nn.Parameter(new_connection_weights)
        self.connection_importance = new_importance
        
        # 优化器状态迁移
        self._migrate_optimizer_state_grow(optimizer, old_weights, self.connection_weights, num_new_connections)
        
        self._grown_count += num_new_connections
        return num_new_connections
    
    def extra_repr(self) -> str:
        return (f'in_channels={self.in_channels}, out_channels={self.out_channels}, '
                f'kernel_size={self.kernel_size}, stride={self.stride}, padding={self.padding}, '
                f'connections={self.num_connections}, sparsity={self.sparsity:.1%}, '
                f'bias={self.bias is not None}')


class ConvConnectionImportanceEvaluator:
    """
    卷积层连接重要性评估器
    
    与 ConnectionImportanceEvaluator 类似，但专门用于 SparseLifeConv2d。
    """
    
    def __init__(self, layer: SparseLifeConv2d, beta: float = 0.99):
        self.layer = layer
        self.beta = beta
        self.hook_handle = None
        self._is_attached = False
        
    def attach(self):
        """挂载梯度钩子"""
        if self._is_attached:
            return
        
        def hook(grad: torch.Tensor) -> torch.Tensor:
            with torch.no_grad():
                importance = (self.layer.connection_weights.abs() * grad.abs()).detach()
                current = self.layer.connection_importance
                
                if current.sum() == 0:
                    self.layer.connection_importance = importance
                else:
                    if current.shape == importance.shape:
                        self.layer.connection_importance = (
                            self.beta * current + (1 - self.beta) * importance
                        )
                    else:
                        self.layer.connection_importance = importance
            
            return grad
        
        self.hook_handle = self.layer.connection_weights.register_hook(hook)
        self._is_attached = True
        
    def detach(self):
        """移除梯度钩子"""
        if self.hook_handle is not None:
            self.hook_handle.remove()
            self.hook_handle = None
        self._is_attached = False
        
    def reset(self):
        """重置重要性分数"""
        device = self.layer.connection_weights.device
        self.layer.connection_importance = torch.zeros(
            self.layer.num_connections, device=device
        )
        
    def get_importance(self) -> torch.Tensor:
        """获取当前连接重要性分数"""
        importance = self.layer.connection_importance
        
        if importance.sum() == 0:
            return self.layer.connection_weights.abs().detach()
        
        return importance.detach()
    
    @property
    def is_attached(self) -> bool:
        return self._is_attached

