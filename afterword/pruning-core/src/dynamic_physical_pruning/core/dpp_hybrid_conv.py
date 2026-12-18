# -*- coding: utf-8 -*-
"""
DPPHybridConv2d - 双粒度动态物理剪枝卷积层
=============================================

同时支持 Filter 级 + Connection 级的双粒度进化。

核心创新：
1. 使用稀疏存储，同时保留Filter的概念
2. 主动Filter级剪枝：基于Fisher信息
3. 主动连接级剪枝：基于Taylor近似
4. Filter级生长：Mitosis（有丝分裂）
5. 连接级生长：添加新连接
6. 被动Filter死亡检测

创建日期: 2025-12-25
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Optimizer
from typing import Union, Tuple, Optional, Dict, List, Any
import random
import math


class DPPHybridConv2d(nn.Module):
    """
    DPPHybrid 双粒度卷积层 - Filter级 + Connection级协同进化

    在同一层上同时支持 Filter 级和 Connection 级进化，是DPP技术的完整形态。
    
    存储格式：COO稀疏张量
    - connection_indices: [4, num_connections] (out_c, in_c, kh, kw)
    - connection_weights: [num_connections] 可训练权重
    
    Args:
        in_channels: 输入通道数
        out_channels: 输出通道数
        kernel_size: 卷积核大小
        stride: 步长
        padding: 填充
        bias: 是否使用偏置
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
        self._original_in_channels = in_channels
        
        self.kernel_size = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size)
        self.stride = stride if isinstance(stride, tuple) else (stride, stride)
        self.padding = padding if isinstance(padding, tuple) else (padding, padding)
        self.dilation = dilation if isinstance(dilation, tuple) else (dilation, dilation)
        # 当前稀疏索引布局按普通卷积设计；分组卷积需要独立的组内通道映射，先显式拒绝以避免静默错误。
        if groups != 1:
            raise NotImplementedError("DPPHybridConv2d 当前仅支持 groups=1")
        self.groups = groups

        kh, kw = self.kernel_size
        
        # 生成全连接索引
        # 使用 meshgrid 替代四重循环，性能提升 100-1000x
        oc_idx = torch.arange(out_channels)
        ic_idx = torch.arange(in_channels)
        h_idx = torch.arange(kh)
        w_idx = torch.arange(kw)
        
        oc, ic, h, w = torch.meshgrid(oc_idx, ic_idx, h_idx, w_idx, indexing='ij')
        indices = torch.stack([oc.flatten(), ic.flatten(), h.flatten(), w.flatten()])
        self.register_buffer('connection_indices', indices)
        
        # 权重值
        num_connections = out_channels * in_channels * kh * kw
        weight_values = torch.empty(num_connections)
        fan_in = in_channels * kh * kw
        std = math.sqrt(2.0 / fan_in)
        nn.init.normal_(weight_values, 0, std)
        self.connection_weights = nn.Parameter(weight_values)
        
        # Bias
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_channels))
        else:
            self.register_parameter('bias', None)
        
        # 重要性缓存 - 初始化为权重绝对值（而不是全1）
        # 这让第一次剪枝就有意义的重要性分数
        self.register_buffer('connection_importance', weight_values.abs().detach().clone())
        self.register_buffer('filter_importance', torch.ones(out_channels))
        self.register_buffer('fisher_accumulator', torch.zeros(out_channels))
        self.fisher_count = 0
        self._importance_initialized = False  # 标记是否已经从梯度更新过
        self._last_prune_summary = None       # 记录最近一次剪枝事件
        self._last_passive_deaths: Optional[List[int]] = None
        
        # 梯度钩子
        self._grad_hook = None
        
        # 统计
        self._pruned_connections = 0
        self._pruned_filters = 0
        self._grown_connections = 0
        self._grown_filters = 0
    
    @property
    def num_connections(self) -> int:
        return self.connection_weights.numel()
    
    @property
    def max_connections(self) -> int:
        kh, kw = self.kernel_size
        return self.out_channels * self.in_channels * kh * kw
    
    @property
    def sparsity(self) -> float:
        if self.max_connections == 0:
            return 0.0
        return 1.0 - (self.num_connections / self.max_connections)
    
    @property
    def filter_sparsity(self) -> float:
        return 1.0 - (self.out_channels / self._original_out_channels)
    
    def _build_dense_weight(self) -> torch.Tensor:
        """从稀疏表示构建稠密权重"""
        kh, kw = self.kernel_size
        device = self.connection_weights.device
        dtype = self.connection_weights.dtype
        
        weight = torch.zeros(self.out_channels, self.in_channels, kh, kw,
                            device=device, dtype=dtype)
        
        oc = self.connection_indices[0]
        ic = self.connection_indices[1]
        h = self.connection_indices[2]
        w = self.connection_indices[3]
        
        weight[oc, ic, h, w] = self.connection_weights
        
        return weight
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self._build_dense_weight()
        return F.conv2d(x, weight, self.bias, self.stride, self.padding, self.dilation, self.groups)
    
    def attach_importance_hooks(self):
        """挂载梯度钩子"""
        if self._grad_hook is not None:
            return
        
        def hook(grad):
            if grad is not None:
                # 连接级重要性: Taylor一阶近似 |w * g|
                importance = self.connection_weights.detach().abs() * grad.abs()
                
                # 使用动态EMA：第一次更新时直接使用新值，之后用EMA
                if not self._importance_initialized:
                    self.connection_importance = importance.clone()
                    self._importance_initialized = True
                else:
                    # EMA因子0.7（比0.9更激进，让重要性分数更快反映真实情况）
                    self.connection_importance = 0.7 * self.connection_importance + 0.3 * importance
                
                # Filter级Fisher信息
                out_c = self.connection_indices[0]
                fisher_per_filter = torch.zeros(self.out_channels, device=grad.device)
                fisher_per_filter.scatter_add_(0, out_c, grad.pow(2))
                
                self.fisher_accumulator += fisher_per_filter
                self.fisher_count += 1
            return grad
        
        self._grad_hook = self.connection_weights.register_hook(hook)
    
    def detach_importance_hooks(self):
        if self._grad_hook is not None:
            self._grad_hook.remove()
            self._grad_hook = None
    
    def update_filter_importance(self):
        if self.fisher_count > 0:
            avg_fisher = self.fisher_accumulator / self.fisher_count
            self.filter_importance = 0.9 * self.filter_importance + 0.1 * avg_fisher
            self.fisher_accumulator.zero_()
            self.fisher_count = 0
    
    def get_connection_importance(self) -> torch.Tensor:
        return self.connection_importance.clone()
    
    def get_filter_importance(self) -> torch.Tensor:
        self.update_filter_importance()
        return self.filter_importance.clone()
    
    # ============================================================
    # Filter级剪枝（主动）
    # ============================================================
    
    @torch.no_grad()
    def prune_filters(self, optimizer: Optimizer, prune_ratio: float = 0.1) -> int:
        """主动Filter级剪枝"""
        if prune_ratio <= 0 or self.out_channels <= 1:
            return 0
        
        importance = self.get_filter_importance()
        
        n_prune = max(1, int(self.out_channels * prune_ratio))
        n_keep = max(1, self.out_channels - n_prune)
        
        _, keep_indices = torch.topk(importance, n_keep, largest=True)
        keep_indices = keep_indices.sort().values
        
        return self._prune_filters_by_indices(optimizer, keep_indices)
    
    @torch.no_grad()
    def _prune_filters_by_indices(self, optimizer: Optimizer, 
                                   keep_indices: torch.Tensor) -> int:
        """根据索引删除Filter"""
        if keep_indices.numel() >= self.out_channels:
            return 0
        
        n_prune = self.out_channels - keep_indices.numel()
        device = self.connection_weights.device
        keep_indices = keep_indices.to(device)
        
        # 高效方法：使用张量操作创建查找表
        out_c = self.connection_indices[0]
        keep_lookup = torch.zeros(self.out_channels, dtype=torch.bool, device=device)
        keep_lookup[keep_indices] = True
        keep_mask = keep_lookup[out_c]
        
        self._prune_connections_by_mask(optimizer, keep_mask)
        
        # 重新映射Filter索引
        old_to_new = torch.zeros(self.out_channels, dtype=torch.long, device=device)
        old_to_new[keep_indices] = torch.arange(keep_indices.numel(), device=device)
        self.connection_indices[0] = old_to_new[self.connection_indices[0]]
        
        # 更新维度
        old_out = self.out_channels
        self.out_channels = keep_indices.numel()
        
        # 更新bias
        if self.bias is not None:
            old_bias = self.bias
            new_bias = nn.Parameter(old_bias.data[keep_indices].clone())
            self._migrate_param_state(optimizer, old_bias, new_bias, keep_indices, dim=0)
            self.bias = new_bias
        
        # 更新重要性
        self.filter_importance = self.filter_importance[keep_indices].clone()
        self.fisher_accumulator = torch.zeros(self.out_channels, device=device)
        
        self._pruned_filters += n_prune
        
        return n_prune
    
    # ============================================================
    # 连接级剪枝（主动）
    # ============================================================
    
    @torch.no_grad()
    def prune_connections(self, optimizer: Optimizer, prune_ratio: float = 0.1) -> int:
        """
        主动连接级剪枝 - 完全基于连接重要性
        
        DPP原则：剪枝必须完全基于权重重要性，不做任何均匀化处理
        
        Args:
            optimizer: 优化器
            prune_ratio: 剪枝比例
        """
        if prune_ratio <= 0 or self.num_connections <= 1:
            return 0
        
        importance = self.get_connection_importance()
        
        n_prune = max(1, int(self.num_connections * prune_ratio))
        n_keep = max(1, self.num_connections - n_prune)
        
        # 完全基于重要性剪枝：删除重要性最低的连接
        threshold = torch.topk(importance, n_prune, largest=False).values.max()
        keep_mask = importance > threshold
        
        if keep_mask.sum() < n_keep:
            _, top_indices = torch.topk(importance, n_keep, largest=True)
            keep_mask = torch.zeros_like(keep_mask)
            keep_mask[top_indices] = True
        
        return self._prune_connections_by_mask(optimizer, keep_mask)
    
    @torch.no_grad()
    def _prune_connections_by_mask(self, optimizer: Optimizer, 
                                    keep_mask: torch.Tensor) -> int:
        """根据mask删除连接"""
        num_before = self.num_connections
        keep_indices = torch.where(keep_mask)[0]
        
        if keep_indices.numel() >= num_before:
            return 0
        
        if keep_indices.numel() == 0:
            best_idx = torch.argmax(self.connection_importance)
            keep_indices = best_idx.unsqueeze(0)
        
        old_weights = self.connection_weights
        
        pruned_mask = ~keep_mask
        out_c = self.connection_indices[0]
        pruned_counts = torch.zeros(self.out_channels, device=keep_mask.device)
        if pruned_mask.any():
            pruned_indices = torch.where(pruned_mask)[0]
            ones = torch.ones_like(pruned_indices, dtype=pruned_counts.dtype)
            pruned_counts.scatter_add_(0, out_c[pruned_indices], ones)
        else:
            pruned_indices = torch.empty(0, dtype=torch.long, device=keep_mask.device)

        new_indices = self.connection_indices[:, keep_indices].clone()
        new_weights = old_weights.data[keep_indices].clone()
        new_importance = self.connection_importance[keep_indices].clone()
        
        self.connection_indices = new_indices
        self.connection_weights = nn.Parameter(new_weights)
        self.connection_importance = new_importance
        
        self._migrate_param_state(optimizer, old_weights, self.connection_weights, keep_indices, dim=0)
        
        num_pruned = num_before - self.num_connections
        self._pruned_connections += num_pruned

        self._last_prune_summary = {
            'num_connections_before': int(num_before),
            'num_pruned': int(num_pruned),
            'pruned_filter_counts': pruned_counts.detach().cpu().tolist(),
        }
        
        return num_pruned

    def consume_last_prune_summary(self) -> Optional[Dict[str, Any]]:
        summary = getattr(self, '_last_prune_summary', None)
        self._last_prune_summary = None
        return summary
    
    # ============================================================
    # 预算化定向灭活（Budget-based Targeted Deactivation）
    # ============================================================

    @torch.no_grad()
    def budget_targeted_connection_pruning(
        self,
        optimizer: Optimizer,
        base_prune_ratio: float = 0.1,
        target_filter_ratio: float = 0.05,
        target_prune_intensity: float = 0.9,
        trigger_passive_death: bool = True,
        max_deaths: int = -1,
        min_filters: int = 1,
    ) -> Dict:
        """
        方案A'：预算化定向灭活

        核心思想：把 Filter 被动死亡从"概率事件"变为"可控事件"。
        每次手术选出少量弱 Filter 作为目标集合，对其施加高剪枝预算
        （接近清零），使严格被动死亡（0 连接才死）可稳定触发。
        非目标 Filter 仍按常规剪枝率处理。

        与方案A的区别：
        - 方案A（Filter-aware）通过混合重要性做"软偏置"，弱Filter的连接
          更*可能*被剪，但不保证剪到 0；
        - 方案A'对目标集合施加"硬配额"，几乎必然将其剪至 0 连接。

        Args:
            optimizer: 优化器
            base_prune_ratio: 非目标 Filter 的常规连接剪枝率
            target_filter_ratio: 每次选为灭活目标的 Filter 比例 (如 0.05 = 5%)
            target_prune_intensity: 目标 Filter 连接的剪枝强度 (0.9 = 剪掉 90%)
            trigger_passive_death: 是否在内部触发被动死亡（Bottleneck 调用时设 False）
            max_deaths: 每次允许的最大 Filter 死亡数（-1 = 使用默认上限 5%）

        Returns:
            stats: 包含 total_pruned, passive_deaths, target_filters 等
        """
        stats = {
            'total_pruned': 0,
            'passive_deaths': 0,
            'target_filters': 0,
            'target_prune_intensity': target_prune_intensity,
            'target_filter_ratio': target_filter_ratio,
            'pruned_in_target': 0,
            'pruned_in_non_target': 0,
            'target_indices': [],
            'target_filter_importance': [],
        }

        if base_prune_ratio <= 0 or self.num_connections <= 1 or self.out_channels <= min_filters:
            return stats

        device = self.connection_weights.device
        out_c = self.connection_indices[0]

        # ── 1. 选择目标 Filter（重要性最低的 r%）──
        filter_importance = self.get_filter_importance()
        n_target = max(1, int(self.out_channels * target_filter_ratio))
        # 定向灭活不能突破局部最小 Filter 下限，否则单层容量会被一次手术剪穿。
        n_target = min(n_target, max(0, self.out_channels - min_filters))
        if n_target <= 0:
            return stats
        _, target_indices = torch.topk(filter_importance, n_target, largest=False)
        stats['target_filters'] = n_target
        stats['target_indices'] = target_indices.detach().cpu().tolist()
        stats['target_filter_importance'] = filter_importance[target_indices].detach().cpu().tolist()

        # 构建"是否属于目标 Filter"的布尔掩码（逐连接）
        target_lookup = torch.zeros(self.out_channels, dtype=torch.bool, device=device)
        target_lookup[target_indices] = True
        is_target_conn = target_lookup[out_c]  # [num_connections]

        n_target_conn = is_target_conn.sum().item()
        n_non_target_conn = self.num_connections - n_target_conn

        # ── 2. 分别计算两组的剪枝数量 ──
        n_prune_target = int(n_target_conn * target_prune_intensity) if n_target_conn > 0 else 0
        n_prune_non_target = int(n_non_target_conn * base_prune_ratio) if n_non_target_conn > 0 else 0

        # ── 3. 构建全局保留掩码 ──
        keep_mask = torch.ones(self.num_connections, dtype=torch.bool, device=device)
        connection_importance = self.get_connection_importance()

        # 目标组：按重要性排序，剪掉最不重要的 n_prune_target 条
        if n_prune_target > 0 and n_target_conn > 0:
            target_flat = torch.where(is_target_conn)[0]
            target_imp = connection_importance[target_flat]
            n_keep_t = max(0, n_target_conn - n_prune_target)
            if n_keep_t == 0:
                keep_mask[target_flat] = False
            else:
                _, keep_in_t = torch.topk(target_imp, n_keep_t, largest=True)
                prune_bitmask = torch.ones(len(target_flat), dtype=torch.bool, device=device)
                prune_bitmask[keep_in_t] = False
                keep_mask[target_flat[prune_bitmask]] = False
            stats['pruned_in_target'] = n_prune_target

        # 非目标组：常规剪枝
        if n_prune_non_target > 0 and n_non_target_conn > 0:
            non_target_flat = torch.where(~is_target_conn)[0]
            non_target_imp = connection_importance[non_target_flat]
            n_keep_nt = max(1, n_non_target_conn - n_prune_non_target)
            _, keep_in_nt = torch.topk(non_target_imp, n_keep_nt, largest=True)
            prune_bitmask_nt = torch.ones(len(non_target_flat), dtype=torch.bool, device=device)
            prune_bitmask_nt[keep_in_nt] = False
            keep_mask[non_target_flat[prune_bitmask_nt]] = False
            stats['pruned_in_non_target'] = n_prune_non_target

        # ── 4. 物理执行连接剪枝 ──
        stats['total_pruned'] = self._prune_connections_by_mask(optimizer, keep_mask)

        # ── 5. 严格被动死亡检查 ──
        if trigger_passive_death:
            effective_max = max_deaths if max_deaths > 0 else max(1, int(self.out_channels * 0.05))
            dead_count, alive_filters = self.prune_dead_filters(
                optimizer,
                death_threshold=0.0,
                max_deaths=effective_max,
                min_filters=min_filters,
            )
            stats['passive_deaths'] = dead_count
        else:
            stats['passive_deaths'] = self.check_dead_filters(death_threshold=0.0)

        return stats

    # ============================================================
    # 被动Filter死亡检测
    # ============================================================
    
    def check_dead_filters(self, death_threshold: float = 0.01) -> int:
        """
        检查死亡Filter数量
        
        Args:
            death_threshold: 死亡阈值，当Filter的存活连接数低于原始连接数的
                            这个比例时，认为是"功能性死亡"
        """
        out_c = self.connection_indices[0]
        kh, kw = self.kernel_size
        connections_per_filter = self.in_channels * kh * kw
        min_connections = max(1, int(connections_per_filter * death_threshold))
        
        # 统计每个Filter的存活连接数
        filter_conn_counts = torch.bincount(out_c, minlength=self.out_channels)
        alive_filters = (filter_conn_counts >= min_connections).sum().item()
        
        return self.out_channels - alive_filters
    
    @torch.no_grad()
    def prune_dead_filters(self, optimizer: Optimizer,
                           death_threshold: float = 0.0,
                           max_deaths: int = -1,
                           min_filters: int = 1) -> Tuple[int, Optional[torch.Tensor]]:
        """
        删除死亡Filter（严格模式：只删除0连接的Filter）
        
        Args:
            optimizer: 优化器
            death_threshold: 死亡阈值，默认0.0（严格DPP原则：只有0连接才死亡）
            max_deaths: 每次最多删除的Filter数量，-1表示不限制
        
        DPP协同原则（严格版）：
        - 只有当Filter的所有连接都死亡时（0连接），才删除该Filter
        - 限制每次最大死亡数量，防止雪崩效应
        """
        out_c = self.connection_indices[0]
        kh, kw = self.kernel_size
        
        # 统计每个Filter的存活连接数
        filter_conn_counts = torch.bincount(out_c, minlength=self.out_channels)
        
        # 死亡条件：连接数为0（严格模式）或低于阈值（宽松模式）
        if death_threshold <= 0:
            # 严格模式：只有0连接的Filter才算死亡
            dead_mask = filter_conn_counts == 0
        else:
            # 宽松模式：低于阈值的Filter算死亡
            original_connections_per_filter = self._original_in_channels * kh * kw
            min_connections = max(1, int(original_connections_per_filter * death_threshold))
            dead_mask = filter_conn_counts < min_connections
        
        dead_indices = torch.where(dead_mask)[0]
        
        if dead_indices.numel() == 0:
            self._last_passive_deaths = []
            return 0, None

        max_allowed_deaths = max(0, self.out_channels - min_filters)
        if max_allowed_deaths <= 0:
            self._last_passive_deaths = []
            return 0, None
        if dead_indices.numel() > max_allowed_deaths:
            dead_conn_counts = filter_conn_counts[dead_indices]
            _, sorted_idx = dead_conn_counts.sort()
            dead_indices = dead_indices[sorted_idx[:max_allowed_deaths]]
            dead_mask = torch.zeros(self.out_channels, dtype=torch.bool, device=dead_mask.device)
            dead_mask[dead_indices] = True

        # 限制每次最大死亡数量，防止雪崩效应
        if max_deaths > 0 and dead_indices.numel() > max_deaths:
            # 选择连接数最少的 max_deaths 个 Filter 删除
            dead_conn_counts = filter_conn_counts[dead_indices]
            _, sorted_idx = dead_conn_counts.sort()
            dead_indices = dead_indices[sorted_idx[:max_deaths]]
            # 重新计算 dead_mask
            dead_mask = torch.zeros(self.out_channels, dtype=torch.bool, device=dead_mask.device)
            dead_mask[dead_indices] = True
        
        alive_mask = ~dead_mask
        alive_filters = torch.where(alive_mask)[0].sort().values
        
        if alive_filters.numel() >= self.out_channels:
            self._last_passive_deaths = []
            return 0, None
        
        dead_count = self.out_channels - alive_filters.numel()
        device = self.connection_indices.device
        
        # 1. 首先删除属于"死亡"Filter的所有剩余连接
        keep_conn_mask = alive_mask[out_c]  # 只保留属于存活Filter的连接
        if keep_conn_mask.sum() < self.connection_indices.shape[1]:
            keep_conn_indices = torch.where(keep_conn_mask)[0]
            self.connection_indices = self.connection_indices[:, keep_conn_indices].clone()
            
            old_weights = self.connection_weights
            new_weights = nn.Parameter(old_weights.data[keep_conn_indices].clone())
            self._migrate_param_state(optimizer, old_weights, new_weights, keep_conn_indices, dim=0)
            self.connection_weights = new_weights
            
            if hasattr(self, 'connection_importance') and self.connection_importance.numel() > 0:
                self.connection_importance = self.connection_importance[keep_conn_indices].clone()
        
        # 2. 重新映射Filter索引
        old_to_new = torch.zeros(self.out_channels, dtype=torch.long, device=device)
        old_to_new[alive_filters] = torch.arange(alive_filters.numel(), device=device)
        self.connection_indices[0] = old_to_new[self.connection_indices[0]]
        
        old_out = self.out_channels
        self.out_channels = alive_filters.numel()
        
        # 3. 更新bias
        if self.bias is not None:
            old_bias = self.bias
            new_bias = nn.Parameter(old_bias.data[alive_filters].clone())
            self._migrate_param_state(optimizer, old_bias, new_bias, alive_filters, dim=0)
            self.bias = new_bias
        
        # 4. 更新重要性缓存
        self.filter_importance = self.filter_importance[alive_filters].clone()
        self.fisher_accumulator = torch.zeros(self.out_channels, device=device)
        
        self._pruned_filters += dead_count
        
        self._last_passive_deaths = dead_indices.detach().cpu().tolist()
        return dead_count, alive_filters
    
    # ============================================================
    # Filter级生长（Mitosis）
    # ============================================================
    
    @torch.no_grad()
    def grow_filters(self, optimizer: Optimizer, n_new: int,
                     strategy: str = 'mitosis') -> int:
        """Filter级生长"""
        if n_new <= 0:
            return 0
        
        device = self.connection_weights.device
        kh, kw = self.kernel_size
        old_out = self.out_channels
        
        if strategy == 'mitosis':
            importance = self.get_filter_importance()
            _, parent_indices = torch.topk(importance, min(n_new, self.out_channels))
            
            new_indices_list = []
            new_weights_list = []
            
            for i, parent_idx in enumerate(parent_indices):
                mask = self.connection_indices[0] == parent_idx
                parent_connections = self.connection_indices[:, mask]
                parent_weights = self.connection_weights[mask]
                
                if parent_connections.numel() == 0:
                    continue
                
                child_idx = self.out_channels + i
                child_connections = parent_connections.clone()
                child_connections[0] = child_idx
                
                new_indices_list.append(child_connections)
                
                noise_scale = 0.1 * parent_weights.std()
                child_weights = parent_weights.clone() + noise_scale * torch.randn_like(parent_weights)
                new_weights_list.append(child_weights)
            
            if not new_indices_list:
                return 0
            
            new_indices = torch.cat(new_indices_list, dim=1)
            new_weights = torch.cat(new_weights_list)
            
        else:
            # 随机初始化 - 使用 meshgrid 替代三重循环
            n_per_filter = self.in_channels * kh * kw
            
            f_indices = torch.arange(self.out_channels, self.out_channels + n_new, device=device)
            ic_indices = torch.arange(self.in_channels, device=device)
            h_indices = torch.arange(kh, device=device)
            w_indices = torch.arange(kw, device=device)
            
            f, ic, h, w = torch.meshgrid(f_indices, ic_indices, h_indices, w_indices, indexing='ij')
            new_indices = torch.stack([f.flatten(), ic.flatten(), h.flatten(), w.flatten()])
            
            fan_in = self.in_channels * kh * kw
            std = math.sqrt(2.0 / fan_in)
            new_weights = torch.randn(n_new * n_per_filter, device=device) * std
        
        old_weights = self.connection_weights
        self.connection_indices = torch.cat([self.connection_indices, new_indices], dim=1)
        new_connection_weights = nn.Parameter(torch.cat([old_weights.data, new_weights]))
        # 生长会创建新的 Parameter；必须替换优化器参数组，否则新增连接不会被更新。
        self._grow_param_state(optimizer, old_weights, new_connection_weights, new_weights.numel(), dim=0)
        self.connection_weights = new_connection_weights

        actual_new = new_indices[0].max().item() - old_out + 1
        self.out_channels = old_out + actual_new

        if self.bias is not None:
            old_bias = self.bias
            new_bias_values = torch.zeros(actual_new, device=device)
            new_bias = nn.Parameter(torch.cat([old_bias.data, new_bias_values]))
            self._grow_param_state(optimizer, old_bias, new_bias, actual_new, dim=0)
            self.bias = new_bias
        
        self.connection_importance = torch.cat([
            self.connection_importance,
            torch.ones(new_weights.numel(), device=device)
        ])
        self.filter_importance = torch.cat([
            self.filter_importance,
            torch.ones(actual_new, device=device)
        ])
        self.fisher_accumulator = torch.zeros(self.out_channels, device=device)
        
        self._grown_filters += actual_new
        
        return actual_new
    
    # ============================================================
    # 连接级生长
    # ============================================================
    
    @torch.no_grad()
    def grow_connections(self, optimizer: Optimizer, n_new: int) -> int:
        """
        连接级生长 (优化版本)
        
        使用随机采样而非遍历所有可能连接，大幅提高效率。
        """
        if n_new <= 0:
            return 0
        
        device = self.connection_weights.device
        kh, kw = self.kernel_size
        max_possible = self.out_channels * self.in_channels * kh * kw
        
        # 如果已经是满连接，无法生长
        if self.num_connections >= max_possible:
            return 0
        
        # 高效方法：将现有连接编码为整数以加速查找
        existing_indices = self.connection_indices
        existing_encoded = (existing_indices[0] * (self.in_channels * kh * kw) +
                           existing_indices[1] * (kh * kw) +
                           existing_indices[2] * kw +
                           existing_indices[3])
        existing_set = set(existing_encoded.tolist())
        
        # 随机采样候选连接
        new_connections = []
        attempts = 0
        max_attempts = n_new * 10
        
        while len(new_connections) < n_new and attempts < max_attempts:
            oc = random.randint(0, self.out_channels - 1)
            ic = random.randint(0, self.in_channels - 1)
            h = random.randint(0, kh - 1)
            w = random.randint(0, kw - 1)
            
            encoded = oc * (self.in_channels * kh * kw) + ic * (kh * kw) + h * kw + w
            
            if encoded not in existing_set:
                existing_set.add(encoded)
                new_connections.append([oc, ic, h, w])
            
            attempts += 1
        
        if not new_connections:
            return 0
        
        n_actual = len(new_connections)
        new_indices = torch.tensor(new_connections, dtype=torch.long, device=device).t()
        
        fan_in = self.in_channels * kh * kw
        std = math.sqrt(2.0 / fan_in) * 0.1
        new_weights = torch.randn(n_actual, device=device) * std
        
        old_weights = self.connection_weights
        self.connection_indices = torch.cat([self.connection_indices, new_indices], dim=1)
        new_connection_weights = nn.Parameter(torch.cat([old_weights.data, new_weights]))
        # 连接级生长同样需要把 optimizer.param_groups 指向新 Parameter。
        self._grow_param_state(optimizer, old_weights, new_connection_weights, n_actual, dim=0)
        self.connection_weights = new_connection_weights

        self.connection_importance = torch.cat([
            self.connection_importance,
            torch.ones(n_actual, device=device)
        ])
        
        self._grown_connections += n_actual
        
        return n_actual
    
    # ============================================================
    # DPPHybrid 双粒度进化接口
    # ============================================================
    
    @torch.no_grad()
    def evolve(self, optimizer: Optimizer,
               connection_prune_ratio: float = 0.1,
               filter_grow_ratio: float = 0.05,
               connection_grow_ratio: float = 0.05,
               enable_passive_death: bool = True,
               target_filter_ratio: float = 0.05,
               target_prune_intensity: float = 0.9,
               max_deaths: int = -1,
               min_filters: int = 1) -> Dict:
        """
        DPPHybrid 双粒度进化接口
        
        连接剪枝策略由 target_filter_ratio 控制：
        - target_filter_ratio > 0：预算化定向灭活（对弱Filter施加硬配额）
        - target_filter_ratio = 0：纯连接重要性剪枝（全局均匀）
        
        进化顺序：
        1. 连接级剪枝（含定向灭活逻辑）
        2. 被动Filter死亡检测
        3. 连接级生长
        4. Filter级生长
        
        Args:
            optimizer: 优化器
            connection_prune_ratio: 连接剪枝比例
            filter_grow_ratio: Filter生长比例
            connection_grow_ratio: 连接生长比例
            enable_passive_death: 是否启用被动死亡检测
            target_filter_ratio: 定向灭活目标Filter比例（0=禁用，>0=启用）
            target_prune_intensity: 目标Filter连接的剪枝强度
            max_deaths: 每步最大Filter死亡数（-1=默认5%）
        
        Returns:
            进化统计字典
        """
        use_targeted = target_filter_ratio > 0

        stats = {
            'before_filters': self.out_channels,
            'before_connections': self.num_connections,
            'pruned_connections': 0,
            'pruned_filters_passive': 0,
            'grown_connections': 0,
            'grown_filters': 0,
            'target_filter_ratio': target_filter_ratio,
            'target_prune_intensity': target_prune_intensity if use_targeted else None,
        }
        
        # 1. 连接级剪枝
        if connection_prune_ratio > 0:
            if use_targeted:
                # 预算化定向灭活：对弱Filter施加"硬配额"，使其连接接近清零→触发严格被动死亡
                prune_stats = self.budget_targeted_connection_pruning(
                    optimizer,
                    base_prune_ratio=connection_prune_ratio,
                    target_filter_ratio=target_filter_ratio,
                    target_prune_intensity=target_prune_intensity,
                    trigger_passive_death=True,
                    max_deaths=max_deaths,
                    min_filters=min_filters,
                )
                stats['pruned_connections'] = prune_stats['total_pruned']
                stats['pruned_filters_passive'] = prune_stats['passive_deaths']
                stats['target_filters_selected'] = prune_stats['target_filters']
                stats['pruned_in_target'] = prune_stats['pruned_in_target']
                stats['pruned_in_non_target'] = prune_stats['pruned_in_non_target']
            else:
                # 纯连接重要性剪枝（target_filter_ratio=0 时的退化行为）
                stats['pruned_connections'] = self.prune_connections(optimizer, connection_prune_ratio)
        
        # 2. 被动Filter死亡（定向灭活模式下已在步骤1内处理）
        if enable_passive_death and not use_targeted:
            dead_count, alive_indices = self.prune_dead_filters(optimizer, min_filters=min_filters)
            stats['pruned_filters_passive'] = dead_count
        
        # 3. 连接级生长
        if connection_grow_ratio > 0 and stats['pruned_connections'] > 0:
            n_grow = int(stats['pruned_connections'] * connection_grow_ratio)
            stats['grown_connections'] = self.grow_connections(optimizer, n_grow)
        
        # 4. Filter级生长（恢复被动死亡损失的容量）
        if filter_grow_ratio > 0 and stats['pruned_filters_passive'] > 0:
            n_grow = max(1, int(stats['pruned_filters_passive'] * filter_grow_ratio))
            stats['grown_filters'] = self.grow_filters(optimizer, n_grow, strategy='mitosis')
        
        stats['after_filters'] = self.out_channels
        stats['after_connections'] = self.num_connections
        stats['sparsity'] = self.sparsity
        stats['filter_sparsity'] = self.filter_sparsity

        return stats

    def consume_last_passive_deaths(self) -> List[int]:
        data = self._last_passive_deaths or []
        self._last_passive_deaths = None
        return data
    
    # ============================================================
    # 级联同步
    # ============================================================
    
    @torch.no_grad()
    def prune_in_channels(self, optimizer: Optimizer, keep_indices: torch.Tensor) -> int:
        """输入通道剪枝（级联触发）"""
        if keep_indices.numel() >= self.in_channels:
            return 0
        
        device = self.connection_indices.device
        keep_indices = keep_indices.to(device)
        
        # 高效方法：使用张量操作创建查找表
        in_c = self.connection_indices[1]
        keep_lookup = torch.zeros(self.in_channels, dtype=torch.bool, device=device)
        keep_lookup[keep_indices] = True
        keep_mask = keep_lookup[in_c]
        
        num_pruned = self._prune_connections_by_mask(optimizer, keep_mask)
        
        old_to_new = torch.zeros(self.in_channels, dtype=torch.long, device=device)
        old_to_new[keep_indices] = torch.arange(keep_indices.numel(), device=device)
        self.connection_indices[1] = old_to_new[self.connection_indices[1]]
        
        self.in_channels = keep_indices.numel()
        
        return num_pruned
    
    @torch.no_grad()
    def grow_in_channels(self, optimizer: Optimizer, n_new: int) -> int:
        self.in_channels += n_new
        return 0
    
    # ============================================================
    # 优化器状态管理
    # ============================================================
    
    def _migrate_param_state(self, optimizer: Optimizer, 
                             old_param: nn.Parameter, new_param: nn.Parameter,
                             keep_indices: torch.Tensor, dim: int = 0):
        if old_param not in optimizer.state:
            return
        
        old_state = optimizer.state[old_param]
        new_state = {}
        
        for key, value in old_state.items():
            if isinstance(value, torch.Tensor) and value.shape == old_param.shape:
                new_state[key] = value.index_select(dim, keep_indices).clone()
            else:
                new_state[key] = value
        
        for group in optimizer.param_groups:
            for i, p in enumerate(group['params']):
                if p is old_param:
                    group['params'][i] = new_param
                    break
        
        del optimizer.state[old_param]
        optimizer.state[new_param] = new_state
    
    def _grow_param_state(self, optimizer: Optimizer,
                          old_param: nn.Parameter, new_param: nn.Parameter,
                          n_new: int, dim: int = 0):
        """生长后迁移优化器状态并替换参数组引用。

        动态物理剪枝会通过拼接张量创建新的 Parameter。若只给新参数写 state、
        不替换 param_groups，Adam/SGD 仍会更新旧 Parameter，新增结构等价于冻结。
        """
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

        for key, value in old_state.items():
            if isinstance(value, torch.Tensor):
                if value.dim() == 0:
                    new_state[key] = value.clone()
                elif value.shape == old_param.shape:
                    ext_shape = list(value.shape)
                    ext_shape[dim] = n_new
                    if 'exp_avg_sq' in key:
                        # Adam 二阶矩继承层内平均方差，避免新生参数获得异常大的有效学习率。
                        extension = torch.full(ext_shape, value.mean().item(), device=device, dtype=value.dtype)
                    else:
                        extension = torch.zeros(ext_shape, device=device, dtype=value.dtype)
                    new_state[key] = torch.cat([value, extension], dim=dim)
                else:
                    new_state[key] = value.clone()
            else:
                new_state[key] = value

        del optimizer.state[old_param]
        optimizer.state[new_param] = new_state
    
    def get_stats(self) -> Dict:
        return {
            'in_channels': self.in_channels,
            'out_channels': self.out_channels,
            'kernel_size': self.kernel_size,
            'num_connections': self.num_connections,
            'max_connections': self.max_connections,
            'sparsity': f'{self.sparsity:.1%}',
            'filter_sparsity': f'{self.filter_sparsity:.1%}',
            'pruned_connections': self._pruned_connections,
            'pruned_filters': self._pruned_filters,
            'grown_connections': self._grown_connections,
            'grown_filters': self._grown_filters,
        }
    
    def extra_repr(self) -> str:
        return (f'in_channels={self.in_channels}, out_channels={self.out_channels}, '
                f'kernel_size={self.kernel_size}, stride={self.stride}, '
                f'dilation={self.dilation}, groups={self.groups}, '
                f'connections={self.num_connections}, sparsity={self.sparsity:.1%}')
