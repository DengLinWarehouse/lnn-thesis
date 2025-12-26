"""
SparseLifeLinear - 基于 COO 稀疏张量的生命线性层
=================================================

实现连接级物理剪枝，支持训练中真实删除/添加单个连接。

核心特性：
1. 使用 COO 格式存储权重，仅保存非零连接
2. 支持连接级物理剪枝（真实删除，非置零）
3. 支持连接级物理生长（添加新连接）
4. 自动检测并删除死亡神经元

创建日期: 2025-12-16
版本: v1.0
"""

import torch
import torch.nn as nn
from torch.optim import Optimizer
from typing import Optional, Tuple, Union


class SparseLifeLinear(nn.Module):
    """
    稀疏生命线性层 - 支持连接级物理剪枝
    
    使用 COO 格式稀疏张量存储权重，实现真正的连接物理删除。
    
    Attributes:
        in_features: 输入特征维度
        out_features: 输出特征维度（可变）
        edge_indices: [2, num_connections] 连接索引 (row, col)
        weight_values: [num_connections] 连接权重（可训练参数）
        bias: [out_features] 偏置（可选）
        connection_importance: [num_connections] 连接重要性分数
    """
    
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self._original_out_features = out_features  # 记录原始维度
        
        # 初始化为全连接（稠密状态的稀疏表示）
        # 行索引：[0,0,0,...,0, 1,1,1,...,1, ..., out-1,out-1,...]
        row_indices = torch.arange(out_features).repeat_interleave(in_features)
        # 列索引：[0,1,2,...,in-1, 0,1,2,...,in-1, ...]
        col_indices = torch.arange(in_features).repeat(out_features)
        
        # 索引张量 [2, num_connections] - 作为 buffer 不参与梯度
        self.register_buffer('edge_indices', torch.stack([row_indices, col_indices]))
        
        # 权重值（可训练参数）
        num_connections = out_features * in_features
        weight_values = torch.empty(num_connections)
        # Kaiming 初始化
        nn.init.kaiming_normal_(weight_values.view(out_features, in_features), nonlinearity='relu')
        weight_values = weight_values.view(-1)
        self.weight_values = nn.Parameter(weight_values)
        
        # Bias
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter('bias', None)
        
        # 连接重要性分数（用于剪枝决策）- 作为 buffer
        self.register_buffer('connection_importance', torch.zeros(num_connections))
        
        # 统计信息
        self._pruned_count = 0
        self._grown_count = 0
        
    @property
    def num_connections(self) -> int:
        """当前活跃连接数"""
        return self.weight_values.numel()
    
    @property
    def max_connections(self) -> int:
        """最大可能连接数"""
        return self._original_out_features * self.in_features
    
    @property
    def sparsity(self) -> float:
        """稀疏度 = 1 - (当前连接数 / 最大连接数)"""
        return 1.0 - (self.num_connections / self.max_connections)
    
    @property
    def density(self) -> float:
        """密度 = 当前连接数 / 最大连接数"""
        return self.num_connections / self.max_connections
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        稀疏前向传播
        
        Args:
            x: [batch, in_features] 或 [*, in_features]
            
        Returns:
            output: [batch, out_features] 或 [*, out_features]
        """
        # 保存原始形状
        original_shape = x.shape[:-1]
        x_2d = x.view(-1, self.in_features)  # [batch, in_features]
        
        # 构建稀疏权重矩阵
        sparse_weight = torch.sparse_coo_tensor(
            self.edge_indices,
            self.weight_values,
            size=(self.out_features, self.in_features),
            device=x.device
        ).coalesce()
        
        # 稀疏矩阵乘法: [out, in] @ [in, batch]^T = [out, batch]
        # 然后转置得到 [batch, out]
        output = torch.sparse.mm(sparse_weight, x_2d.T).T
        
        if self.bias is not None:
            output = output + self.bias
        
        # 恢复原始形状
        output = output.view(*original_shape, self.out_features)
        
        return output
    
    def get_dense_weight(self) -> torch.Tensor:
        """获取稠密格式的权重矩阵（用于调试和可视化）"""
        sparse_weight = torch.sparse_coo_tensor(
            self.edge_indices,
            self.weight_values,
            size=(self.out_features, self.in_features),
            device=self.weight_values.device
        ).coalesce()
        return sparse_weight.to_dense()
    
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
            print("[SparseLifeLinear] 警告：尝试删除所有连接，保留重要性最高的连接")
            best_idx = torch.argmax(self.connection_importance)
            keep_indices = best_idx.unsqueeze(0)
        
        # 1. 保存旧参数引用
        old_values = self.weight_values
        
        # 2. 物理切片 - 真正删除连接
        new_edge_indices = self.edge_indices[:, keep_indices].clone()
        new_weight_values = old_values.data[keep_indices].clone()
        new_importance = self.connection_importance[keep_indices].clone()
        
        # 3. 更新 buffer 和参数
        self.edge_indices = new_edge_indices
        self.weight_values = nn.Parameter(new_weight_values)
        self.connection_importance = new_importance
        
        # 4. 优化器状态迁移
        self._migrate_optimizer_state_prune(optimizer, old_values, self.weight_values, keep_indices)
        
        # 5. 检查是否有神经元完全死亡
        # 注意：这里只检测，不删除。实际删除由外部调用 prune_dead_neurons_with_callback() 处理
        # 这样可以确保级联同步在正确的时机执行
        dead_neurons = self._check_dead_neurons()
        if dead_neurons > 0:
            print(f"[SparseLifeLinear] 检测到 {dead_neurons} 个死亡神经元 (待后续级联同步时删除)")
        
        num_pruned = num_before - self.num_connections
        self._pruned_count += num_pruned
        
        return num_pruned
    
    def _check_dead_neurons(self) -> int:
        """检查有多少神经元的所有输出连接都被删除"""
        row_indices = self.edge_indices[0]
        alive_neurons = torch.unique(row_indices)
        return self.out_features - alive_neurons.numel()
    
    @torch.no_grad()
    def _prune_dead_neurons(self, optimizer: Optimizer):
        """物理删除死亡神经元（所有连接都被删除的神经元）"""
        row_indices = self.edge_indices[0]
        alive_neurons = torch.unique(row_indices)
        
        if alive_neurons.numel() >= self.out_features:
            return  # 无死亡神经元
        
        dead_count = self.out_features - alive_neurons.numel()
        print(f"[SparseLifeLinear] 检测到 {dead_count} 个死亡神经元，执行物理删除...")
        
        # 创建旧索引到新索引的映射
        device = self.edge_indices.device
        old_to_new = torch.zeros(self.out_features, dtype=torch.long, device=device)
        old_to_new[alive_neurons] = torch.arange(alive_neurons.numel(), device=device)
        
        # 更新边索引中的行索引
        new_row_indices = old_to_new[self.edge_indices[0]]
        self.edge_indices = torch.stack([new_row_indices, self.edge_indices[1]])
        
        # 更新维度
        old_out_features = self.out_features
        self.out_features = alive_neurons.numel()
        
        # 更新 bias
        if self.bias is not None:
            old_bias = self.bias
            new_bias_data = old_bias.data[alive_neurons].clone()
            self.bias = nn.Parameter(new_bias_data)
            
            # 迁移 bias 的优化器状态
            self._migrate_optimizer_state_prune(
                optimizer, old_bias, self.bias, 
                alive_neurons
            )
    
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
                    # 标量（如 step）
                    new_state[key] = val.clone()
                elif val.shape == old_param.shape:
                    # 与参数同形状的状态张量
                    new_state[key] = val[keep_indices].clone()
                else:
                    new_state[key] = val.clone()
            else:
                new_state[key] = val
        
        del optimizer.state[old_param]
        optimizer.state[new_param] = new_state
    
    @torch.no_grad()
    def grow_connections(self, optimizer: Optimizer, 
                         new_edges: torch.Tensor,
                         init_strategy: str = 'noise',
                         noise_scale: float = 1e-4) -> int:
        """
        物理添加新连接
        
        Args:
            optimizer: 优化器
            new_edges: [2, num_new] 新连接的 (row, col) 索引
            init_strategy: 'noise' 或 'zero'
            noise_scale: 噪声初始化的标准差
            
        Returns:
            成功添加的连接数
        """
        num_new = new_edges.size(1)
        if num_new == 0:
            return 0
        
        device = self.weight_values.device
        new_edges = new_edges.to(device)
        
        # 检查新边是否已存在（去重）
        existing_edges = set()
        for i in range(self.edge_indices.size(1)):
            r, c = self.edge_indices[0, i].item(), self.edge_indices[1, i].item()
            existing_edges.add((r, c))
        
        valid_new_edges = []
        for i in range(num_new):
            r, c = new_edges[0, i].item(), new_edges[1, i].item()
            # 检查边界
            if r < self.out_features and c < self.in_features and (r, c) not in existing_edges:
                valid_new_edges.append(i)
                existing_edges.add((r, c))
        
        if len(valid_new_edges) == 0:
            return 0
        
        valid_indices = torch.tensor(valid_new_edges, device=device)
        new_edges = new_edges[:, valid_indices]
        num_new = new_edges.size(1)
        
        # 1. 保存旧参数
        old_values = self.weight_values
        
        # 2. 创建新连接权重
        if init_strategy == 'noise':
            new_weights = torch.randn(num_new, device=device) * noise_scale
        else:
            new_weights = torch.zeros(num_new, device=device)
        
        # 3. 物理拼接
        new_edge_indices = torch.cat([self.edge_indices, new_edges], dim=1)
        new_weight_values = torch.cat([old_values.data, new_weights])
        new_importance = torch.cat([
            self.connection_importance, 
            torch.zeros(num_new, device=device)
        ])
        
        # 4. 更新参数
        self.edge_indices = new_edge_indices
        self.weight_values = nn.Parameter(new_weight_values)
        self.connection_importance = new_importance
        
        # 5. 优化器状态迁移（生长）
        self._migrate_optimizer_state_grow(optimizer, old_values, self.weight_values, num_new)
        
        self._grown_count += num_new
        return num_new
    
    def _migrate_optimizer_state_grow(self, optimizer: Optimizer,
                                       old_param: nn.Parameter,
                                       new_param: nn.Parameter,
                                       num_new: int):
        """生长时的优化器状态迁移"""
        # 替换参数引用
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
                    # 标量
                    new_state[key] = val.clone()
                elif val.shape == old_param.shape:
                    # 与参数同形状
                    if 'exp_avg_sq' in key:
                        # 方差：继承均值（避免梯度爆炸）
                        mean_var = val.mean()
                        extension = mean_var.expand(num_new).clone()
                    else:
                        # 动量：新连接为 0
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
                            device=self.weight_values.device)
        
        importance = self.connection_importance
        
        # 如果重要性全为 0，使用权重绝对值作为替代
        if importance.sum() == 0:
            importance = self.weight_values.abs()
        
        # 计算阈值
        k = int(self.num_connections * prune_ratio)
        if k == 0:
            return torch.ones(self.num_connections, dtype=torch.bool,
                            device=self.weight_values.device)
        
        # 保留重要性高于阈值的连接
        threshold = torch.topk(importance, k, largest=False).values.max()
        keep_mask = importance > threshold
        
        # 确保至少保留一些连接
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
            new_edges: [2, num_grow] 新连接索引
        """
        if num_grow <= 0:
            return torch.empty((2, 0), dtype=torch.long, device=self.weight_values.device)
        
        device = self.weight_values.device
        
        # 获取当前存在的边
        existing_edges = set()
        for i in range(self.edge_indices.size(1)):
            r, c = self.edge_indices[0, i].item(), self.edge_indices[1, i].item()
            existing_edges.add((r, c))
        
        # 计算可添加的边
        possible_edges = []
        for r in range(self.out_features):
            for c in range(self.in_features):
                if (r, c) not in existing_edges:
                    possible_edges.append((r, c))
        
        if len(possible_edges) == 0:
            return torch.empty((2, 0), dtype=torch.long, device=device)
        
        # 随机选择
        num_grow = min(num_grow, len(possible_edges))
        import random
        selected = random.sample(possible_edges, num_grow)
        
        rows = torch.tensor([e[0] for e in selected], dtype=torch.long, device=device)
        cols = torch.tensor([e[1] for e in selected], dtype=torch.long, device=device)
        
        return torch.stack([rows, cols])
    
    @torch.no_grad()
    def prune_in_dim(self, optimizer: Optimizer, keep_indices: torch.Tensor) -> int:
        """
        输入维度剪枝（级联模式下使用）
        当上一层删除了神经元，本层需要删除对应的输入列。
        
        Args:
            optimizer: 优化器
            keep_indices: 要保留的输入维度索引
            
        Returns:
            删除的连接数
        """
        if keep_indices.numel() == self.in_features:
            return 0  # 无需剪枝
        
        device = self.weight_values.device
        keep_indices = keep_indices.to(device)
        keep_set = set(keep_indices.tolist())
        
        # 找出需要保留的连接（列索引在 keep_set 中的连接）
        col_indices = self.edge_indices[1]
        keep_mask = torch.tensor(
            [c.item() in keep_set for c in col_indices],
            dtype=torch.bool, device=device
        )
        
        num_before = self.num_connections
        
        if keep_mask.sum() == 0:
            print("[SparseLifeLinear] 警告：prune_in_dim 会删除所有连接，保留一个")
            keep_mask[0] = True
        
        # 1. 保存旧参数
        old_values = self.weight_values
        
        # 2. 物理切片
        keep_conn_indices = torch.where(keep_mask)[0]
        new_edge_indices = self.edge_indices[:, keep_conn_indices].clone()
        new_weight_values = old_values.data[keep_conn_indices].clone()
        new_importance = self.connection_importance[keep_conn_indices].clone()
        
        # 3. 重新映射列索引（因为输入维度变化）
        old_to_new = torch.zeros(self.in_features, dtype=torch.long, device=device)
        old_to_new[keep_indices] = torch.arange(keep_indices.numel(), device=device)
        new_col_indices = old_to_new[new_edge_indices[1]]
        new_edge_indices = torch.stack([new_edge_indices[0], new_col_indices])
        
        # 4. 更新参数
        self.in_features = keep_indices.numel()
        self.edge_indices = new_edge_indices
        self.weight_values = nn.Parameter(new_weight_values)
        self.connection_importance = new_importance
        
        # 5. 优化器状态迁移
        self._migrate_optimizer_state_prune(optimizer, old_values, self.weight_values, keep_conn_indices)
        
        num_removed = num_before - self.num_connections
        return num_removed
    
    @torch.no_grad()
    def prune_dead_neurons_with_callback(self, optimizer: Optimizer) -> Tuple[int, Optional[torch.Tensor]]:
        """
        物理删除死亡神经元，并返回存活神经元索引供级联同步
        
        Returns:
            (删除的神经元数, 存活神经元索引) 或 (0, None) 如果无需删除
        """
        row_indices = self.edge_indices[0]
        alive_neurons = torch.unique(row_indices).sort().values
        
        if alive_neurons.numel() >= self.out_features:
            return 0, None  # 无死亡神经元
        
        dead_count = self.out_features - alive_neurons.numel()
        print(f"[SparseLifeLinear] 物理删除 {dead_count} 个死亡神经元...")
        
        device = self.edge_indices.device
        
        # 创建旧索引到新索引的映射
        old_to_new = torch.zeros(self.out_features, dtype=torch.long, device=device)
        old_to_new[alive_neurons] = torch.arange(alive_neurons.numel(), device=device)
        
        # 更新边索引中的行索引
        new_row_indices = old_to_new[self.edge_indices[0]]
        self.edge_indices = torch.stack([new_row_indices, self.edge_indices[1]])
        
        # 更新维度
        old_out_features = self.out_features
        self.out_features = alive_neurons.numel()
        
        # 更新 bias
        if self.bias is not None:
            old_bias = self.bias
            new_bias_data = old_bias.data[alive_neurons].clone()
            self.bias = nn.Parameter(new_bias_data)
            
            # 迁移 bias 的优化器状态
            self._migrate_optimizer_state_prune(
                optimizer, old_bias, self.bias, 
                alive_neurons
            )
        
        return dead_count, alive_neurons
    
    @torch.no_grad()
    def grow_in_dim(self, optimizer: Optimizer, n_new: int,
                    strategy: str = 'noise', noise_scale: float = 1e-4,
                    parent_indices: Optional[torch.Tensor] = None) -> int:
        """
        输入维度生长（级联模式下使用）
        当上一层增加了神经元，本层需要增加对应的输入维度。
        
        Args:
            optimizer: 优化器
            n_new: 新增的输入维度数量
            strategy: 'noise' 或 'zero'
            noise_scale: 噪声初始化的标准差
            parent_indices: 父神经元索引（用于有丝分裂，可选）
            
        Returns:
            添加的连接数
        """
        if n_new <= 0:
            return 0
        
        device = self.weight_values.device
        old_in_features = self.in_features
        new_in_features = old_in_features + n_new
        
        # 为每个输出神经元添加到新输入的连接
        new_edges = []
        for out_idx in range(self.out_features):
            for new_in_idx in range(old_in_features, new_in_features):
                new_edges.append([out_idx, new_in_idx])
        
        if len(new_edges) == 0:
            self.in_features = new_in_features
            return 0
        
        new_edges_tensor = torch.tensor(new_edges, dtype=torch.long, device=device).T
        
        # 保存旧参数
        old_values = self.weight_values
        
        # 创建新连接权重
        num_new_connections = new_edges_tensor.size(1)
        if strategy == 'noise':
            new_weights = torch.randn(num_new_connections, device=device) * noise_scale
        else:
            new_weights = torch.zeros(num_new_connections, device=device)
        
        # 物理拼接
        new_edge_indices = torch.cat([self.edge_indices, new_edges_tensor], dim=1)
        new_weight_values = torch.cat([old_values.data, new_weights])
        new_importance = torch.cat([
            self.connection_importance,
            torch.zeros(num_new_connections, device=device)
        ])
        
        # 更新参数
        self.in_features = new_in_features
        self.edge_indices = new_edge_indices
        self.weight_values = nn.Parameter(new_weight_values)
        self.connection_importance = new_importance
        
        # 优化器状态迁移
        self._migrate_optimizer_state_grow(optimizer, old_values, self.weight_values, num_new_connections)
        
        self._grown_count += num_new_connections
        return num_new_connections
    
    def extra_repr(self) -> str:
        return (f'in_features={self.in_features}, out_features={self.out_features}, '
                f'connections={self.num_connections}, sparsity={self.sparsity:.1%}, '
                f'bias={self.bias is not None}')

