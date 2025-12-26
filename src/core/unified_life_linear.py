"""
UnifiedLifeLinear - 统一进化层
==============================

在同一个层上同时支持神经元级进化和连接级进化。

核心创新：
- 使用稀疏存储（COO 格式），同时保留神经元的概念
- 主动神经元级剪枝：基于 Fisher 信息评估整个神经元
- 主动连接级剪枝：基于 Taylor 近似评估单个连接
- 神经元级生长：Mitosis（有丝分裂）
- 连接级生长：添加新连接

这是 LNN 的完整形态：神经元级和连接级进化在同一层协同工作。

创建日期: 2025-12-21
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Optimizer
from typing import Optional, Tuple, Dict, List
import math


class UnifiedLifeLinear(nn.Module):
    """
    统一进化线性层 - 神经元级 + 连接级融合
    
    在同一个层上同时支持：
    1. 主动神经元级剪枝（Fisher 信息）
    2. 主动连接级剪枝（Taylor 一阶近似）
    3. 神经元级生长（Mitosis）
    4. 连接级生长（添加新连接）
    5. 被动神经元死亡检测
    
    存储格式：COO 稀疏张量
    - edge_indices: [2, num_connections] 连接索引 (neuron_idx, input_idx)
    - weight_values: [num_connections] 可训练权重
    
    重要性评估：
    - 神经元重要性：aggregated Fisher score per neuron
    - 连接重要性：|w| * |∂L/∂w| (Taylor first-order)
    """
    
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self._original_out_features = out_features
        self._original_in_features = in_features
        
        # ============================================================
        # 稀疏存储（初始为全连接）
        # ============================================================
        row_indices = torch.arange(out_features).repeat_interleave(in_features)
        col_indices = torch.arange(in_features).repeat(out_features)
        self.register_buffer('edge_indices', torch.stack([row_indices, col_indices]))
        
        # 权重值（可训练参数）
        num_connections = out_features * in_features
        weight_values = torch.empty(num_connections)
        # Kaiming 初始化
        std = math.sqrt(2.0 / in_features)
        nn.init.normal_(weight_values, 0, std)
        self.weight_values = nn.Parameter(weight_values)
        
        # 偏置
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter('bias', None)
        
        # ============================================================
        # 重要性评估缓存
        # ============================================================
        # 连接级重要性（Taylor 一阶近似）
        self.register_buffer('connection_importance', torch.ones(num_connections))
        
        # 神经元级重要性（Fisher 信息聚合）
        self.register_buffer('neuron_importance', torch.ones(out_features))
        
        # Fisher 信息累积器
        self.register_buffer('fisher_accumulator', torch.zeros(out_features))
        self.fisher_count = 0
        
        # 梯度钩子
        self._grad_hook = None
        
        # 统计
        self._pruned_connections = 0
        self._pruned_neurons = 0
        self._grown_connections = 0
        self._grown_neurons = 0
    
    # ============================================================
    # 属性
    # ============================================================
    
    @property
    def num_connections(self) -> int:
        return self.weight_values.numel()
    
    @property
    def max_connections(self) -> int:
        return self.out_features * self.in_features
    
    @property
    def sparsity(self) -> float:
        """连接稀疏度"""
        if self.max_connections == 0:
            return 0.0
        return 1.0 - (self.num_connections / self.max_connections)
    
    @property
    def neuron_sparsity(self) -> float:
        """神经元稀疏度（相对于原始维度）"""
        return 1.0 - (self.out_features / self._original_out_features)
    
    # ============================================================
    # 前向传播
    # ============================================================
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播：使用稀疏矩阵乘法"""
        batch_size = x.size(0)
        
        # 构建稀疏权重矩阵
        sparse_weight = torch.sparse_coo_tensor(
            self.edge_indices,
            self.weight_values,
            size=(self.out_features, self.in_features),
            device=x.device,
            dtype=x.dtype,
        ).coalesce()
        
        # 稀疏矩阵乘法: [B, in] @ [in, out]^T -> [B, out]
        output = torch.sparse.mm(sparse_weight, x.t()).t()
        
        if self.bias is not None:
            output = output + self.bias
        
        return output
    
    # ============================================================
    # 重要性评估
    # ============================================================
    
    def attach_importance_hooks(self):
        """挂载梯度钩子用于计算重要性"""
        if self._grad_hook is not None:
            return
        
        def hook(grad):
            if grad is not None:
                # 连接级重要性：|w| * |∂L/∂w|
                importance = self.weight_values.detach().abs() * grad.abs()
                # EMA 平滑
                self.connection_importance = 0.9 * self.connection_importance + 0.1 * importance
                
                # 神经元级 Fisher 信息：聚合每个神经元的梯度平方和
                row_indices = self.edge_indices[0]
                fisher_per_neuron = torch.zeros(self.out_features, device=grad.device)
                fisher_per_neuron.scatter_add_(0, row_indices, grad.pow(2))
                
                self.fisher_accumulator += fisher_per_neuron
                self.fisher_count += 1
            return grad
        
        self._grad_hook = self.weight_values.register_hook(hook)
    
    def detach_importance_hooks(self):
        """移除梯度钩子"""
        if self._grad_hook is not None:
            self._grad_hook.remove()
            self._grad_hook = None
    
    def update_neuron_importance(self):
        """更新神经元重要性分数"""
        if self.fisher_count > 0:
            avg_fisher = self.fisher_accumulator / self.fisher_count
            self.neuron_importance = 0.9 * self.neuron_importance + 0.1 * avg_fisher
            self.fisher_accumulator.zero_()
            self.fisher_count = 0
    
    def get_connection_importance(self) -> torch.Tensor:
        """获取连接级重要性"""
        return self.connection_importance.clone()
    
    def get_neuron_importance(self) -> torch.Tensor:
        """获取神经元级重要性"""
        self.update_neuron_importance()
        return self.neuron_importance.clone()
    
    # ============================================================
    # 神经元级剪枝（主动）
    # ============================================================
    
    @torch.no_grad()
    def prune_neurons(self, optimizer: Optimizer, prune_ratio: float = 0.1) -> int:
        """
        主动神经元级剪枝：基于 Fisher 信息删除不重要的神经元
        
        Args:
            optimizer: 优化器
            prune_ratio: 剪枝比例
            
        Returns:
            删除的神经元数
        """
        if prune_ratio <= 0 or self.out_features <= 1:
            return 0
        
        # 获取神经元重要性
        importance = self.get_neuron_importance()
        
        # 计算要删除的神经元数
        n_prune = max(1, int(self.out_features * prune_ratio))
        n_keep = max(1, self.out_features - n_prune)
        
        # 找出要保留的神经元
        _, keep_indices = torch.topk(importance, n_keep, largest=True)
        keep_indices = keep_indices.sort().values
        
        # 执行剪枝
        return self._prune_neurons_by_indices(optimizer, keep_indices)
    
    @torch.no_grad()
    def _prune_neurons_by_indices(self, optimizer: Optimizer, keep_indices: torch.Tensor) -> int:
        """根据索引删除神经元"""
        if keep_indices.numel() >= self.out_features:
            return 0
        
        n_prune = self.out_features - keep_indices.numel()
        device = self.weight_values.device
        keep_indices = keep_indices.to(device)
        keep_set = set(keep_indices.tolist())
        
        # 1. 找出要保留的连接（神经元在 keep_set 中）
        row_indices = self.edge_indices[0]
        keep_mask = torch.tensor(
            [r.item() in keep_set for r in row_indices],
            dtype=torch.bool, device=device
        )
        
        # 2. 删除连接
        self._prune_connections_by_mask(optimizer, keep_mask)
        
        # 3. 重新映射神经元索引
        old_to_new = torch.zeros(self.out_features, dtype=torch.long, device=device)
        old_to_new[keep_indices] = torch.arange(keep_indices.numel(), device=device)
        self.edge_indices[0] = old_to_new[self.edge_indices[0]]
        
        # 4. 更新维度和 bias
        old_out = self.out_features
        self.out_features = keep_indices.numel()
        
        if self.bias is not None:
            old_bias = self.bias
            new_bias = nn.Parameter(old_bias.data[keep_indices].clone())
            self._migrate_param_state(optimizer, old_bias, new_bias, keep_indices, dim=0)
            self.bias = new_bias
        
        # 5. 更新神经元重要性
        self.neuron_importance = self.neuron_importance[keep_indices].clone()
        self.fisher_accumulator = torch.zeros(self.out_features, device=device)
        
        self._pruned_neurons += n_prune
        print(f"[UnifiedLifeLinear] 主动神经元剪枝: {old_out} -> {self.out_features} (-{n_prune})")
        
        return n_prune
    
    # ============================================================
    # 连接级剪枝（主动）
    # ============================================================
    
    @torch.no_grad()
    def prune_connections(self, optimizer: Optimizer, prune_ratio: float = 0.1) -> int:
        """
        主动连接级剪枝：基于 Taylor 近似删除不重要的连接
        
        Args:
            optimizer: 优化器
            prune_ratio: 剪枝比例
            
        Returns:
            删除的连接数
        """
        if prune_ratio <= 0 or self.num_connections <= 1:
            return 0
        
        importance = self.get_connection_importance()
        
        n_prune = max(1, int(self.num_connections * prune_ratio))
        n_keep = max(1, self.num_connections - n_prune)
        
        # 找出要保留的连接
        threshold = torch.topk(importance, n_prune, largest=False).values.max()
        keep_mask = importance > threshold
        
        # 确保至少保留一定数量的连接
        if keep_mask.sum() < n_keep:
            _, top_indices = torch.topk(importance, n_keep, largest=True)
            keep_mask = torch.zeros_like(keep_mask)
            keep_mask[top_indices] = True
        
        return self._prune_connections_by_mask(optimizer, keep_mask)
    
    @torch.no_grad()
    def _prune_connections_by_mask(self, optimizer: Optimizer, keep_mask: torch.Tensor) -> int:
        """根据 mask 删除连接"""
        num_before = self.num_connections
        keep_indices = torch.where(keep_mask)[0]
        
        if keep_indices.numel() >= num_before:
            return 0
        
        if keep_indices.numel() == 0:
            # 至少保留一个连接
            best_idx = torch.argmax(self.connection_importance)
            keep_indices = best_idx.unsqueeze(0)
        
        # 保存旧参数
        old_weights = self.weight_values
        
        # 物理切片
        new_indices = self.edge_indices[:, keep_indices].clone()
        new_weights = old_weights.data[keep_indices].clone()
        new_importance = self.connection_importance[keep_indices].clone()
        
        # 更新
        self.edge_indices = new_indices
        self.weight_values = nn.Parameter(new_weights)
        self.connection_importance = new_importance
        
        # 优化器状态迁移
        self._migrate_param_state(optimizer, old_weights, self.weight_values, keep_indices, dim=0)
        
        num_pruned = num_before - self.num_connections
        self._pruned_connections += num_pruned
        
        if num_pruned > 0:
            print(f"[UnifiedLifeLinear] 连接剪枝: -{num_pruned} 连接, 剩余 {self.num_connections}")
        
        return num_pruned
    
    # ============================================================
    # 被动神经元死亡检测
    # ============================================================
    
    def check_dead_neurons(self) -> int:
        """检查死亡神经元数量（所有连接都被删除的神经元）"""
        row_indices = self.edge_indices[0]
        alive_neurons = torch.unique(row_indices)
        return self.out_features - alive_neurons.numel()
    
    @torch.no_grad()
    def prune_dead_neurons(self, optimizer: Optimizer) -> Tuple[int, Optional[torch.Tensor]]:
        """
        删除死亡神经元（被动触发）
        
        Returns:
            (删除数量, 存活神经元索引)
        """
        row_indices = self.edge_indices[0]
        alive_neurons = torch.unique(row_indices).sort().values
        
        if alive_neurons.numel() >= self.out_features:
            return 0, None
        
        dead_count = self.out_features - alive_neurons.numel()
        print(f"[UnifiedLifeLinear] 被动神经元死亡: 检测到 {dead_count} 个死亡神经元")
        
        # 重新映射索引
        device = self.edge_indices.device
        old_to_new = torch.zeros(self.out_features, dtype=torch.long, device=device)
        old_to_new[alive_neurons] = torch.arange(alive_neurons.numel(), device=device)
        self.edge_indices[0] = old_to_new[self.edge_indices[0]]
        
        # 更新维度
        old_out = self.out_features
        self.out_features = alive_neurons.numel()
        
        # 更新 bias
        if self.bias is not None:
            old_bias = self.bias
            new_bias = nn.Parameter(old_bias.data[alive_neurons].clone())
            self._migrate_param_state(optimizer, old_bias, new_bias, alive_neurons, dim=0)
            self.bias = new_bias
        
        # 更新神经元重要性
        self.neuron_importance = self.neuron_importance[alive_neurons].clone()
        self.fisher_accumulator = torch.zeros(self.out_features, device=device)
        
        self._pruned_neurons += dead_count
        print(f"[UnifiedLifeLinear] 被动删除完成: {old_out} -> {self.out_features}")
        
        return dead_count, alive_neurons
    
    # ============================================================
    # 神经元级生长（Mitosis）
    # ============================================================
    
    @torch.no_grad()
    def grow_neurons(self, optimizer: Optimizer, n_new: int, 
                     strategy: str = 'mitosis') -> int:
        """
        神经元级生长：通过有丝分裂添加新神经元
        
        Args:
            optimizer: 优化器
            n_new: 要添加的神经元数
            strategy: 生长策略 ('mitosis', 'random', 'orthogonal')
            
        Returns:
            实际添加的神经元数
        """
        if n_new <= 0:
            return 0
        
        device = self.weight_values.device
        old_out = self.out_features
        
        if strategy == 'mitosis':
            # 选择重要性最高的神经元进行分裂
            importance = self.get_neuron_importance()
            _, parent_indices = torch.topk(importance, min(n_new, self.out_features))
            
            # 为每个父神经元创建子神经元
            new_connections_list = []
            new_weights_list = []
            
            for i, parent_idx in enumerate(parent_indices):
                # 找到父神经元的所有连接
                mask = self.edge_indices[0] == parent_idx
                parent_cols = self.edge_indices[1, mask]
                parent_weights = self.weight_values[mask]
                
                if parent_cols.numel() == 0:
                    continue
                
                # 子神经元索引
                child_idx = self.out_features + i
                
                # 创建子神经元的连接（继承父神经元 + 正交扰动）
                child_rows = torch.full((parent_cols.numel(),), child_idx, device=device)
                new_connections_list.append(torch.stack([child_rows, parent_cols]))
                
                # 权重：继承父神经元 + 正交扰动
                noise_scale = 0.1 * parent_weights.std()
                child_weights = parent_weights.clone() + noise_scale * torch.randn_like(parent_weights)
                new_weights_list.append(child_weights)
            
            if not new_connections_list:
                return 0
            
            # 合并新连接
            new_indices = torch.cat(new_connections_list, dim=1)
            new_weights = torch.cat(new_weights_list)
            
        else:  # random / orthogonal
            # 随机连接到所有输入
            n_new_connections = n_new * self.in_features
            new_rows = torch.arange(n_new, device=device).repeat_interleave(self.in_features) + self.out_features
            new_cols = torch.arange(self.in_features, device=device).repeat(n_new)
            new_indices = torch.stack([new_rows, new_cols])
            
            # 随机初始化权重
            std = math.sqrt(2.0 / self.in_features)
            new_weights = torch.randn(n_new_connections, device=device) * std
        
        # 添加连接
        old_weights = self.weight_values
        self.edge_indices = torch.cat([self.edge_indices, new_indices], dim=1)
        self.weight_values = nn.Parameter(torch.cat([old_weights.data, new_weights]))
        
        # 更新维度
        actual_new = new_indices[0].max().item() - old_out + 1
        self.out_features = old_out + actual_new
        
        # 更新 bias
        if self.bias is not None:
            old_bias = self.bias
            new_bias_values = torch.zeros(actual_new, device=device)
            self.bias = nn.Parameter(torch.cat([old_bias.data, new_bias_values]))
            self._init_new_param_state(optimizer, self.bias, start_idx=old_out)
        
        # 更新重要性缓存
        self.connection_importance = torch.cat([
            self.connection_importance,
            torch.ones(new_weights.numel(), device=device)
        ])
        self.neuron_importance = torch.cat([
            self.neuron_importance,
            torch.ones(actual_new, device=device)
        ])
        self.fisher_accumulator = torch.zeros(self.out_features, device=device)
        
        # 初始化新权重的优化器状态
        self._init_new_param_state(optimizer, self.weight_values, start_idx=old_weights.numel())
        
        self._grown_neurons += actual_new
        print(f"[UnifiedLifeLinear] 神经元生长 (Mitosis): {old_out} -> {self.out_features} (+{actual_new})")
        
        return actual_new
    
    # ============================================================
    # 连接级生长
    # ============================================================
    
    @torch.no_grad()
    def grow_connections(self, optimizer: Optimizer, n_new: int) -> int:
        """
        连接级生长：在现有神经元之间添加新连接
        
        Args:
            optimizer: 优化器
            n_new: 要添加的连接数
            
        Returns:
            实际添加的连接数
        """
        if n_new <= 0:
            return 0
        
        device = self.weight_values.device
        
        # 找出不存在的连接
        existing = set(zip(
            self.edge_indices[0].tolist(),
            self.edge_indices[1].tolist()
        ))
        
        candidates = []
        for i in range(self.out_features):
            for j in range(self.in_features):
                if (i, j) not in existing:
                    candidates.append((i, j))
        
        if not candidates:
            return 0
        
        # 随机选择
        import random
        n_actual = min(n_new, len(candidates))
        selected = random.sample(candidates, n_actual)
        
        new_rows = torch.tensor([c[0] for c in selected], device=device)
        new_cols = torch.tensor([c[1] for c in selected], device=device)
        new_indices = torch.stack([new_rows, new_cols])
        
        # 初始化新权重
        std = math.sqrt(2.0 / self.in_features) * 0.1  # 小幅度初始化
        new_weights = torch.randn(n_actual, device=device) * std
        
        # 添加连接
        old_weights = self.weight_values
        self.edge_indices = torch.cat([self.edge_indices, new_indices], dim=1)
        self.weight_values = nn.Parameter(torch.cat([old_weights.data, new_weights]))
        
        # 更新重要性
        self.connection_importance = torch.cat([
            self.connection_importance,
            torch.ones(n_actual, device=device)
        ])
        
        # 初始化优化器状态
        self._init_new_param_state(optimizer, self.weight_values, start_idx=old_weights.numel())
        
        self._grown_connections += n_actual
        print(f"[UnifiedLifeLinear] 连接生长: +{n_actual} 连接, 总计 {self.num_connections}")
        
        return n_actual
    
    # ============================================================
    # 统一进化接口
    # ============================================================
    
    @torch.no_grad()
    def evolve(self, optimizer: Optimizer,
               neuron_prune_ratio: float = 0.1,
               connection_prune_ratio: float = 0.1,
               neuron_grow_ratio: float = 0.05,
               connection_grow_ratio: float = 0.05,
               enable_passive_death: bool = True) -> Dict:
        """
        统一进化接口：同时执行神经元级和连接级的剪枝/生长
        
        执行顺序：
        1. 连接级剪枝（精细粒度）
        2. 被动神经元死亡检测（可选）
        3. 主动神经元剪枝（粗粒度）
        4. 连接级生长
        5. 神经元级生长（Mitosis）
        
        Args:
            optimizer: 优化器
            neuron_prune_ratio: 神经元剪枝比例
            connection_prune_ratio: 连接剪枝比例
            neuron_grow_ratio: 神经元生长比例
            connection_grow_ratio: 连接生长比例
            enable_passive_death: 是否启用被动神经元死亡检测（禁用可避免级联问题）
            
        Returns:
            进化统计信息
        """
        stats = {
            'before_neurons': self.out_features,
            'before_connections': self.num_connections,
            'pruned_connections': 0,
            'pruned_neurons_passive': 0,
            'pruned_neurons_active': 0,
            'grown_connections': 0,
            'grown_neurons': 0,
        }
        
        # 1. 连接级剪枝
        if connection_prune_ratio > 0:
            stats['pruned_connections'] = self.prune_connections(optimizer, connection_prune_ratio)
        
        # 2. 被动神经元死亡检测（可选）
        if enable_passive_death:
            dead_count, alive_indices = self.prune_dead_neurons(optimizer)
            stats['pruned_neurons_passive'] = dead_count
        
        # 3. 主动神经元剪枝（如果启用）
        if neuron_prune_ratio > 0:
            stats['pruned_neurons_active'] = self.prune_neurons(optimizer, neuron_prune_ratio)
        
        # 4. 连接级生长
        if connection_grow_ratio > 0 and stats['pruned_connections'] > 0:
            n_grow = int(stats['pruned_connections'] * connection_grow_ratio)
            stats['grown_connections'] = self.grow_connections(optimizer, n_grow)
        
        # 5. 神经元级生长
        if neuron_grow_ratio > 0:
            total_pruned_neurons = stats['pruned_neurons_passive'] + stats['pruned_neurons_active']
            if total_pruned_neurons > 0:
                n_grow = max(1, int(total_pruned_neurons * neuron_grow_ratio))
                stats['grown_neurons'] = self.grow_neurons(optimizer, n_grow, strategy='mitosis')
        
        stats['after_neurons'] = self.out_features
        stats['after_connections'] = self.num_connections
        stats['sparsity'] = self.sparsity
        stats['neuron_sparsity'] = self.neuron_sparsity
        
        return stats
    
    # ============================================================
    # 级联同步（供外部调用）
    # ============================================================
    
    @torch.no_grad()
    def prune_in_dim(self, optimizer: Optimizer, keep_indices: torch.Tensor) -> int:
        """
        输入维度剪枝（级联触发）
        
        当上游层删除神经元时，本层需要同步删除对应的输入连接。
        """
        if keep_indices.numel() >= self.in_features:
            return 0
        
        device = self.edge_indices.device
        keep_indices = keep_indices.to(device)
        keep_set = set(keep_indices.tolist())
        
        # 找出要保留的连接
        col_indices = self.edge_indices[1]
        keep_mask = torch.tensor(
            [c.item() in keep_set for c in col_indices],
            dtype=torch.bool, device=device
        )
        
        # 删除连接
        num_pruned = self._prune_connections_by_mask(optimizer, keep_mask)
        
        # 重新映射列索引
        old_to_new = torch.zeros(self.in_features, dtype=torch.long, device=device)
        old_to_new[keep_indices] = torch.arange(keep_indices.numel(), device=device)
        self.edge_indices[1] = old_to_new[self.edge_indices[1]]
        
        # 更新维度
        self.in_features = keep_indices.numel()
        
        print(f"[UnifiedLifeLinear] 输入维度级联同步: in_features={self.in_features}, 删除 {num_pruned} 连接")
        
        return num_pruned
    
    @torch.no_grad()
    def grow_in_dim(self, optimizer: Optimizer, n_new: int) -> int:
        """输入维度生长（级联触发）"""
        # 不添加新连接，只更新维度
        self.in_features += n_new
        return 0
    
    # ============================================================
    # 优化器状态管理
    # ============================================================
    
    def _migrate_param_state(self, optimizer: Optimizer, 
                             old_param: nn.Parameter, new_param: nn.Parameter,
                             keep_indices: torch.Tensor, dim: int = 0):
        """迁移优化器状态"""
        if old_param not in optimizer.state:
            return
        
        old_state = optimizer.state[old_param]
        new_state = {}
        
        for key, value in old_state.items():
            if isinstance(value, torch.Tensor) and value.shape == old_param.shape:
                new_state[key] = value.index_select(dim, keep_indices).clone()
            else:
                new_state[key] = value
        
        # 更新 param_groups
        for group in optimizer.param_groups:
            for i, p in enumerate(group['params']):
                if p is old_param:
                    group['params'][i] = new_param
                    break
        
        del optimizer.state[old_param]
        optimizer.state[new_param] = new_state
    
    def _init_new_param_state(self, optimizer: Optimizer, 
                              param: nn.Parameter, start_idx: int):
        """为新增参数初始化优化器状态"""
        if param not in optimizer.state:
            return
        
        state = optimizer.state[param]
        device = param.device
        
        # 对于 Adam 类优化器，初始化 exp_avg 和 exp_avg_sq
        if 'exp_avg' in state:
            old_exp_avg = state['exp_avg']
            if old_exp_avg.numel() < param.numel():
                n_new = param.numel() - old_exp_avg.numel()
                state['exp_avg'] = torch.cat([
                    old_exp_avg,
                    torch.zeros(n_new, device=device)
                ])
        
        if 'exp_avg_sq' in state:
            old_exp_avg_sq = state['exp_avg_sq']
            if old_exp_avg_sq.numel() < param.numel():
                n_new = param.numel() - old_exp_avg_sq.numel()
                # 使用平均方差初始化（避免 Adam 方差陷阱）
                avg_var = old_exp_avg_sq.mean().item()
                state['exp_avg_sq'] = torch.cat([
                    old_exp_avg_sq,
                    torch.full((n_new,), avg_var, device=device)
                ])
    
    # ============================================================
    # 辅助方法
    # ============================================================
    
    def get_stats(self) -> Dict:
        """获取层统计信息"""
        return {
            'in_features': self.in_features,
            'out_features': self.out_features,
            'num_connections': self.num_connections,
            'max_connections': self.max_connections,
            'sparsity': f'{self.sparsity:.1%}',
            'neuron_sparsity': f'{self.neuron_sparsity:.1%}',
            'pruned_connections': self._pruned_connections,
            'pruned_neurons': self._pruned_neurons,
            'grown_connections': self._grown_connections,
            'grown_neurons': self._grown_neurons,
        }
    
    def extra_repr(self) -> str:
        return (f'in_features={self.in_features}, out_features={self.out_features}, '
                f'connections={self.num_connections}, sparsity={self.sparsity:.1%}, '
                f'bias={self.bias is not None}')

