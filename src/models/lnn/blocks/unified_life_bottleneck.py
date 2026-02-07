# -*- coding: utf-8 -*-
"""
UnifiedLifeBottleneck - 统一融合进化 Bottleneck 块
=================================================

ResNet-50/101/152 的核心构建块，同时支持神经元级和连接级进化。

进化策略：
  - 神经元级：mid_channels 自由进化
  - 连接级：各卷积层内部连接稀疏化
  - 被动死亡：连接稀疏化导致的Filter自动删除

创建日期: 2025-12-25
"""

import torch
import torch.nn as nn
from torch.optim import Optimizer
from typing import Optional, Dict

from ..core import UnifiedLifeConv2d, UnifiedLifeBatchNorm2d, UnifiedLifeAdapter


class UnifiedLifeBottleneck(nn.Module):
    """
    统一融合进化 Bottleneck 块
    
    完整支持双粒度进化：
    1. 神经元级：Filter剪枝/生长（Mitosis）
    2. 连接级：权重稀疏化/重连接
    3. 被动死亡：Filter的所有连接被剪除后自动删除
    """
    
    expansion = 4
    
    def __init__(
        self,
        in_channels: int,
        mid_channels: int,
        out_channels: int,
        stride: int = 1,
        groups: int = 1,
        base_width: int = 64
    ):
        super().__init__()
        
        self.in_channels = in_channels
        self.mid_channels = mid_channels
        self.out_channels = out_channels
        self._original_mid_channels = mid_channels
        self.stride = stride
        self.groups = groups
        self.base_width = base_width
        
        # 宽度计算
        width = int(mid_channels * (base_width / 64.0)) * groups
        
        # conv1: 1×1 降维
        self.conv1 = UnifiedLifeConv2d(in_channels, width, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn1 = UnifiedLifeBatchNorm2d(width)
        
        # conv2: 3×3 卷积
        self.conv2 = UnifiedLifeConv2d(width, width, kernel_size=3, stride=stride, 
                                        padding=1, bias=False)
        self.bn2 = UnifiedLifeBatchNorm2d(width)
        
        # conv3: 1×1 升维
        self.conv3 = UnifiedLifeConv2d(width, out_channels, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn3 = UnifiedLifeBatchNorm2d(out_channels)
        
        # 残差适配器
        if stride != 1 or in_channels != out_channels:
            self.downsample = UnifiedLifeAdapter(in_channels, out_channels, stride=stride, use_bn=True)
        else:
            self.downsample = None
        
        self.relu = nn.ReLU(inplace=True)
        
        self._width = width
        self._evolution_count = 0
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)
        
        out = self.conv3(out)
        out = self.bn3(out)
        
        if self.downsample is not None:
            identity = self.downsample(x)
        
        out = out + identity
        out = self.relu(out)
        
        return out
    
    def attach_importance_hooks(self):
        self.conv1.attach_importance_hooks()
        self.conv2.attach_importance_hooks()
        self.conv3.attach_importance_hooks()
        if self.downsample is not None:
            self.downsample.attach_importance_hooks()
    
    def detach_importance_hooks(self):
        self.conv1.detach_importance_hooks()
        self.conv2.detach_importance_hooks()
        self.conv3.detach_importance_hooks()
        if self.downsample is not None:
            self.downsample.detach_importance_hooks()
    
    @property
    def total_connections(self) -> int:
        total = (self.conv1.num_connections + 
                 self.conv2.num_connections + 
                 self.conv3.num_connections)
        if self.downsample is not None:
            total += self.downsample.num_connections
        return total
    
    @property
    def max_connections(self) -> int:
        total = (self.conv1.max_connections + 
                 self.conv2.max_connections + 
                 self.conv3.max_connections)
        if self.downsample is not None:
            total += self.downsample.max_connections
        return total
    
    @property
    def connection_sparsity(self) -> float:
        if self.max_connections == 0:
            return 0.0
        return 1.0 - (self.total_connections / self.max_connections)
    
    @property
    def filter_sparsity(self) -> float:
        return 1.0 - (self.mid_channels / self._original_mid_channels)
    
    # ============================================================
    # 统一进化接口
    # ============================================================
    
    @torch.no_grad()
    def evolve_with_filter_aware_pruning(
        self, 
        optimizer: Optimizer,
        connection_prune_ratio: float = 0.1,
        filter_importance_weight: float = 0.5,
        filter_grow_ratio: float = 0.05,
        connection_grow_ratio: float = 0.05
    ) -> Dict:
        """
        【方案A】使用Filter感知连接剪枝的统一进化
        
        核心创新：连接剪枝时考虑Filter重要性，使弱Filter的连接更容易被剪除，
        从而更频繁地触发被动死亡机制。
        
        组合重要性 = (1-α) × 连接重要性 + α × Filter重要性
        
        Args:
            optimizer: 优化器
            connection_prune_ratio: 连接剪枝比例
            filter_importance_weight: Filter重要性权重 α∈[0,1]
            filter_grow_ratio: Filter生长比例
            connection_grow_ratio: 连接生长比例
        
        Returns:
            进化统计信息
        """
        stats = {
            'before_mid_channels': self.conv1.out_channels,
            'before_connections': self.total_connections,
            'conv1_stats': {},
            'conv2_stats': {},
            'conv3_stats': {},
            'downsample_stats': {},
            'passive_deaths': 0,
            'mid_channel_grown': 0,
            'filter_importance_weight': filter_importance_weight,
        }
        
        # ============================================================
        # 策略：只对 conv2 使用 Filter 感知剪枝
        # ============================================================
        # 
        # 在 Bottleneck 块中，各层的通道数是链式依赖的：
        #   conv1输出 = conv2输入 = mid_channels
        #   conv2输出 = conv3输入 = mid_channels  
        #   conv3输出 = out_channels (与残差绑定，不可变)
        #
        # 为避免复杂的级联同步问题，我们采用以下策略：
        # - conv1/conv3：只做普通连接剪枝，不触发被动死亡
        # - conv2：使用 Filter 感知剪枝，触发被动死亡
        # - 被动死亡后统一级联同步 conv1→bn1→conv2→bn2→conv3
        # ============================================================
        
        # 1. conv1: 普通连接剪枝（不触发被动死亡）
        pruned_conn1 = self.conv1.prune_connections(optimizer, connection_prune_ratio)
        stats['conv1_stats'] = {
            'total_pruned': pruned_conn1 if isinstance(pruned_conn1, int) else 0,
            'passive_deaths': 0
        }
        
        # 2. conv2: Filter感知连接剪枝（核心！）
        # 注意：设置 trigger_passive_death=False，在块级别统一处理被动死亡
        if hasattr(self.conv2, 'filter_aware_connection_pruning'):
            stats['conv2_stats'] = self.conv2.filter_aware_connection_pruning(
                optimizer,
                base_prune_ratio=connection_prune_ratio,
                filter_importance_weight=filter_importance_weight,
                trigger_passive_death=False  # 块级别统一处理
            )
        else:
            self.conv2.prune_connections(optimizer, connection_prune_ratio)
            stats['conv2_stats'] = {'total_pruned': 0, 'passive_deaths': 0}
        
        # 3. conv3: 普通连接剪枝（不触发被动死亡，与残差绑定）
        pruned_conn3 = self.conv3.prune_connections(optimizer, connection_prune_ratio)
        stats['conv3_stats'] = {
            'total_pruned': pruned_conn3 if isinstance(pruned_conn3, int) else 0,
            'passive_deaths': 0
        }
        
        # downsample层
        if self.downsample is not None:
            stats['downsample_stats'] = self.downsample.evolve_connections(
                optimizer,
                prune_ratio=connection_prune_ratio,
                grow_ratio=connection_grow_ratio
            )
        
        # 4. 处理 conv2 的被动死亡（块级别统一执行）
        # check_dead_filters 只返回潜在死亡数量，实际执行需要调用 prune_dead_filters
        potential_deaths = stats['conv2_stats'].get('passive_deaths', 0)
        actual_deaths = 0
        
        if potential_deaths > 0:
            # 在块级别执行被动死亡，然后立即级联同步
            dead_count, alive_filters = self.conv2.prune_dead_filters(
                optimizer,
                death_threshold=0.0,
                max_deaths=max(1, int(self.conv2.out_channels * 0.05))
            )
            actual_deaths = dead_count
            
            if dead_count > 0 and alive_filters is not None:
                # 级联同步：conv1输出 → bn1 → conv2输入 → bn2 → conv3输入
                self.conv1._prune_filters_by_indices(optimizer, alive_filters)
                self.bn1.sync_prune(optimizer, alive_filters)
                
                self.conv2.prune_in_channels(optimizer, alive_filters)
                self.bn2.sync_prune(optimizer, alive_filters)
                
                self.conv3.prune_in_channels(optimizer, alive_filters)
        
        stats['passive_deaths'] = actual_deaths
        
        # 4. 连接生长
        if connection_grow_ratio > 0:
            self.conv1.grow_connections(optimizer, connection_grow_ratio)
            self.conv2.grow_connections(optimizer, connection_grow_ratio)
            self.conv3.grow_connections(optimizer, connection_grow_ratio)
        
        # 5. Filter生长（恢复因被动死亡损失的容量）
        if filter_grow_ratio > 0 and stats['passive_deaths'] > 0:
            grow_stats = self._grow_mid_filters(optimizer, filter_grow_ratio)
            stats['mid_channel_grown'] = grow_stats.get('grown', 0)
        
        # 更新统计
        stats['after_mid_channels'] = self.conv1.out_channels
        stats['after_connections'] = self.total_connections
        stats['connection_sparsity'] = self.connection_sparsity
        stats['filter_sparsity'] = self.filter_sparsity
        
        self.mid_channels = self.conv1.out_channels
        self._width = self.mid_channels
        self._evolution_count += 1
        
        return stats
    
    def _get_alive_filter_indices(self, conv_layer) -> Optional[torch.Tensor]:
        """获取存活的Filter索引"""
        if not hasattr(conv_layer, 'connection_indices'):
            return None
        
        out_c = conv_layer.connection_indices[0]
        filter_conn_counts = torch.bincount(out_c, minlength=conv_layer.out_channels)
        alive_mask = filter_conn_counts > 0
        alive_indices = torch.where(alive_mask)[0]
        
        if alive_indices.numel() == conv_layer.out_channels:
            return None  # 没有死亡的Filter
        
        return alive_indices.sort().values
    
    @torch.no_grad()
    def evolve(self, optimizer: Optimizer,
               filter_prune_ratio: float = 0.1,  # 保留参数但不用于主动剪枝
               connection_prune_ratio: float = 0.1,
               filter_grow_ratio: float = 0.05,
               connection_grow_ratio: float = 0.05,
               enable_passive_death: bool = True) -> Dict:
        """
        统一进化接口 (符合LNN协同进化原则)
        
        LNN核心原则：
        - 神经元级进化与连接级进化是互补的，不是互斥的
        - 不能因为神经元重要性低就直接删除神经元
        - 只有当神经元的所有连接都死亡时，才能删除该神经元（被动死亡）
        - 神经元级进化负责：生长新Filter + 被动死亡检测
        - 连接级进化负责：连接剪枝 + 连接生长
        
        进化顺序：
        1. 各层连接级进化（剪枝+生长）
        2. 检查被动Filter死亡并级联同步
        3. Filter生长（恢复网络容量）
        """
        stats = {
            'before_mid_channels': self.conv1.out_channels,
            'before_connections': self.total_connections,
            'conv1_stats': {},
            'conv2_stats': {},
            'conv3_stats': {},
            'downsample_stats': {},
            'passive_filter_deaths': 0,
            'mid_channel_grown': 0,
        }
        
        # 1. 各层连接级进化（只做连接剪枝/生长，不做Filter剪枝）
        stats['conv1_stats'] = self.conv1.evolve(
            optimizer,
            filter_prune_ratio=0,  # 不主动剪枝Filter
            connection_prune_ratio=connection_prune_ratio,
            filter_grow_ratio=0,
            connection_grow_ratio=connection_grow_ratio,
            enable_passive_death=False  # 被动死亡统一在Block级处理
        )
        
        stats['conv2_stats'] = self.conv2.evolve(
            optimizer,
            filter_prune_ratio=0,
            connection_prune_ratio=connection_prune_ratio,
            filter_grow_ratio=0,
            connection_grow_ratio=connection_grow_ratio,
            enable_passive_death=False
        )
        
        stats['conv3_stats'] = self.conv3.evolve(
            optimizer,
            filter_prune_ratio=0,
            connection_prune_ratio=connection_prune_ratio,
            filter_grow_ratio=0,
            connection_grow_ratio=connection_grow_ratio,
            enable_passive_death=False
        )
        
        if self.downsample is not None:
            stats['downsample_stats'] = self.downsample.evolve_connections(
                optimizer,
                prune_ratio=connection_prune_ratio,
                grow_ratio=connection_grow_ratio
            )
        
        # 2. 主动Filter剪枝（保守模式）+ 被动死亡检测
        # 
        # 重新设计的LNN协同原则：
        # - 连接剪枝：完全基于连接重要性（已在上面完成）
        # - Filter剪枝：主动基于Filter重要性，但使用极保守的剪枝率（1%）
        # - 被动死亡：只删除真正0连接的Filter（作为补充）
        #
        # 这样两者可以真正协同工作：
        # - 连接剪枝提供细粒度压缩
        # - Filter剪枝提供粗粒度压缩（但很温和，不会破坏模型）
        
        filter_pruned = 0
        if filter_prune_ratio > 0:
            # 使用极保守的剪枝率：原始的1/10
            conservative_prune_ratio = filter_prune_ratio * 0.1  # 0.1 * 0.1 = 0.01 (1%)
            prune_stats = self._prune_mid_filters_conservative(optimizer, conservative_prune_ratio)
            filter_pruned = prune_stats.get('pruned', 0)
            stats['filter_pruned_active'] = filter_pruned
        
        # 被动死亡检测：只删除真正0连接的Filter（作为补充）
        if enable_passive_death:
            death_stats = self._sync_passive_filter_death(
                optimizer, 
                death_threshold=0.0,  # 严格模式
                max_deaths=max(1, int(self.conv2.out_channels * 0.02))  # 最多2%
            )
            stats['passive_filter_deaths'] = death_stats.get('total_deaths', 0)
        
        # 3. Filter生长（恢复因剪枝损失的网络容量）
        # 修复：不仅基于被动死亡，也基于主动剪枝数量
        total_filter_pruned = filter_pruned + stats.get('passive_filter_deaths', 0)
        stats['mid_channel_grown'] = 0
        if filter_grow_ratio > 0 and total_filter_pruned > 0:
            grow_stats = self._grow_mid_filters(optimizer, filter_grow_ratio)
            stats['mid_channel_grown'] = grow_stats.get('grown', 0)
        
        stats['after_mid_channels'] = self.conv1.out_channels
        stats['after_connections'] = self.total_connections
        stats['connection_sparsity'] = self.connection_sparsity
        stats['filter_sparsity'] = self.filter_sparsity
        
        self.mid_channels = self.conv1.out_channels
        self._width = self.mid_channels
        self._evolution_count += 1
        
        return stats
    
    @torch.no_grad()
    def _sync_passive_filter_death(self, optimizer: Optimizer,
                                    death_threshold: float = 0.0,
                                    max_deaths: int = -1) -> Dict:
        """
        被动Filter死亡检测与级联同步
        
        LNN协同原则（严格版）：
        - 只有当 Filter 的所有连接都死亡时才删除（death_threshold=0）
        - 限制每次最大死亡数量，防止雪崩效应
        
        Args:
            optimizer: 优化器
            death_threshold: 死亡阈值，默认0.0（严格模式：只有0连接才死亡）
            max_deaths: 每次进化最多删除的Filter数量，-1表示不限制
        
        Returns:
            统计信息，包含死亡的Filter数量
        """
        stats = {'total_deaths': 0}
        
        # conv2 死亡检测：会影响conv1输出和conv3输入
        dead_count, alive_indices = self.conv2.prune_dead_filters(
            optimizer, death_threshold=death_threshold, max_deaths=max_deaths
        )
        if dead_count > 0 and alive_indices is not None:
            stats['total_deaths'] += dead_count
            
            # conv1输出同步
            self.conv1._prune_filters_by_indices(optimizer, alive_indices)
            self.bn1.sync_prune(optimizer, alive_indices)
            
            # conv2输入同步（已在prune_dead_filters中处理输出）
            self.conv2.prune_in_channels(optimizer, alive_indices)
            self.bn2.sync_prune(optimizer, alive_indices)
            
            # conv3输入同步
            self.conv3.prune_in_channels(optimizer, alive_indices)
        
        return stats
    
    @torch.no_grad()
    def _prune_mid_filters_conservative(self, optimizer: Optimizer, 
                                         prune_ratio: float) -> Dict:
        """
        保守的中间层Filter主动剪枝
        
        LNN协同原则（重新设计）：
        - 连接剪枝：细粒度，基于连接重要性
        - Filter剪枝：粗粒度，基于Filter重要性，但使用极保守的剪枝率
        - 两者协同：连接剪枝为主，Filter剪枝为辅
        
        Args:
            optimizer: 优化器
            prune_ratio: 剪枝比例（建议使用1%左右的极保守值）
        """
        stats = {'pruned': 0}
        
        if prune_ratio <= 0 or self.conv2.out_channels <= 4:
            return stats
        
        # 计算剪枝数量（至少保留4个Filter）
        n_prune = max(1, int(self.conv2.out_channels * prune_ratio))
        n_keep = max(4, self.conv2.out_channels - n_prune)
        n_prune = self.conv2.out_channels - n_keep
        
        if n_prune <= 0:
            return stats
        
        # 基于Filter重要性选择保留的Filter
        importance = self.conv2.get_filter_importance()
        _, keep_indices = torch.topk(importance, n_keep, largest=True)
        keep_indices = keep_indices.sort().values
        
        # 剪枝conv1输出
        self.conv1._prune_filters_by_indices(optimizer, keep_indices)
        self.bn1.sync_prune(optimizer, keep_indices)
        
        # 剪枝conv2输入和输出
        self.conv2.prune_in_channels(optimizer, keep_indices)
        self.conv2._prune_filters_by_indices(optimizer, keep_indices)
        self.bn2.sync_prune(optimizer, keep_indices)
        
        # 剪枝conv3输入
        self.conv3.prune_in_channels(optimizer, keep_indices)
        
        stats['pruned'] = n_prune
        return stats
    
    @torch.no_grad()
    def _grow_mid_filters(self, optimizer: Optimizer, grow_ratio: float) -> Dict:
        """
        中间层Filter生长（仅生长，不剪枝）
        
        用于恢复因被动死亡损失的网络容量
        """
        stats = {'grown': 0}
        
        if grow_ratio <= 0:
            return stats
        
        # 计算生长数量（基于当前通道数）
        n_grow = max(1, int(self.conv2.out_channels * grow_ratio))
        
        # 生长新Filter（Mitosis策略）
        actual_grown = self.conv1.grow_filters(optimizer, n_grow, strategy='mitosis')
        
        if actual_grown > 0:
            self.bn1.sync_grow(optimizer, actual_grown)
            self.conv2.grow_in_channels(optimizer, actual_grown)
            self.conv2.grow_filters(optimizer, actual_grown, strategy='mitosis')
            self.bn2.sync_grow(optimizer, actual_grown)
            self.conv3.grow_in_channels(optimizer, actual_grown)
        
        stats['grown'] = actual_grown
        return stats
    
    @torch.no_grad()
    def _evolve_mid_filters(self, optimizer: Optimizer,
                            prune_ratio: float, grow_ratio: float) -> Dict:
        """
        [已废弃] 中间层Filter主动进化
        
        ⚠️ 警告：此方法违反LNN协同进化原则，已被废弃！
        
        LNN原则：不能因为Filter重要性低就删除，只能通过被动死亡删除。
        请使用 _sync_passive_filter_death() + _grow_mid_filters() 替代。
        
        保留此方法仅为向后兼容，将在未来版本中移除。
        """
        import warnings
        warnings.warn(
            "_evolve_mid_filters() 已废弃，违反LNN协同进化原则。"
            "请使用被动死亡机制替代。",
            DeprecationWarning,
            stacklevel=2
        )
        
        stats = {'pruned': 0, 'grown': 0}
        
        if self.conv2.out_channels <= 1:
            return stats
        
        # 以下代码已被注释，保留结构供参考
        # 基于conv2的Filter重要性
        # importance = self.conv2.get_filter_importance()
        # n_prune = max(1, int(self.conv2.out_channels * prune_ratio))
        # n_keep = max(1, self.conv2.out_channels - n_prune)
        # _, keep_indices = torch.topk(importance, n_keep, largest=True)
        # ...
        
        # 返回空统计，不执行任何操作
        return stats
    
    @torch.no_grad()
    def _evolve_mid_filters_legacy(self, optimizer: Optimizer,
                            prune_ratio: float, grow_ratio: float) -> Dict:
        """
        [遗留代码] 原始的主动Filter剪枝实现，仅供参考
        
        此方法不应该被调用，保留仅为代码历史记录。
        """
        stats = {'pruned': 0, 'grown': 0}
        
        if self.conv2.out_channels <= 1:
            return stats
        
        # 基于conv2的Filter重要性
        importance = self.conv2.get_filter_importance()
        n_prune = max(1, int(self.conv2.out_channels * prune_ratio))
        n_keep = max(1, self.conv2.out_channels - n_prune)
        
        _, keep_indices = torch.topk(importance, n_keep, largest=True)
        keep_indices = keep_indices.sort().values
        
        old_mid = self.conv2.out_channels
        
        # 级联剪枝
        self.conv1._prune_filters_by_indices(optimizer, keep_indices)
        self.bn1.sync_prune(optimizer, keep_indices)
        self.conv2.prune_in_channels(optimizer, keep_indices)
        self.conv2._prune_filters_by_indices(optimizer, keep_indices)
        self.bn2.sync_prune(optimizer, keep_indices)
        self.conv3.prune_in_channels(optimizer, keep_indices)
        
        stats['pruned'] = old_mid - self.conv2.out_channels
        
        # 生长（Mitosis）
        if grow_ratio > 0 and stats['pruned'] > 0:
            n_grow = max(1, int(stats['pruned'] * grow_ratio))
            
            old_mid = self.conv1.out_channels
            actual_grown = self.conv1.grow_filters(optimizer, n_grow, strategy='mitosis')
            new_mid = self.conv1.out_channels
            
            if actual_grown > 0:
                self.bn1.sync_grow(optimizer, actual_grown)
                self.conv2.grow_in_channels(optimizer, actual_grown)
                self.conv2.grow_filters(optimizer, actual_grown, strategy='mitosis')
                self.bn2.sync_grow(optimizer, actual_grown)
                self.conv3.grow_in_channels(optimizer, actual_grown)
            
            stats['grown'] = actual_grown
        
        return stats
    
    # ============================================================
    # 输入/输出维度同步（被动）
    # ============================================================
    
    @torch.no_grad()
    def sync_input_prune(self, optimizer: Optimizer, 
                         keep_indices: torch.Tensor) -> int:
        """被动同步输入维度剪枝"""
        old_in = self.in_channels
        
        self.conv1.prune_in_channels(optimizer, keep_indices)
        
        if self.downsample is not None:
            self.downsample.sync_input_prune(optimizer, keep_indices)
        
        self.in_channels = self.conv1.in_channels
        
        return old_in - self.in_channels
    
    @torch.no_grad()
    def sync_input_grow(self, optimizer: Optimizer, n_new: int) -> int:
        old_in = self.in_channels
        
        self.conv1.grow_in_channels(optimizer, n_new)
        
        if self.downsample is not None:
            self.downsample.sync_input_grow(optimizer, n_new)
        
        self.in_channels = self.conv1.in_channels
        
        return self.in_channels - old_in
    
    @torch.no_grad()
    def sync_output_prune(self, optimizer: Optimizer, 
                          keep_indices: torch.Tensor) -> int:
        old_out = self.out_channels
        
        self.conv3._prune_filters_by_indices(optimizer, keep_indices)
        self.bn3.sync_prune(optimizer, keep_indices)
        
        if self.downsample is not None:
            self.downsample.sync_output_prune(optimizer, keep_indices)
        
        self.out_channels = self.conv3.out_channels
        
        return old_out - self.out_channels
    
    @torch.no_grad()
    def sync_output_grow(self, optimizer: Optimizer, n_new: int) -> int:
        old_out = self.out_channels
        
        self.conv3.grow_filters(optimizer, n_new, strategy='mitosis')
        self.bn3.sync_grow(optimizer, n_new)
        
        if self.downsample is not None:
            self.downsample.sync_output_grow(optimizer, n_new)
        
        self.out_channels = self.conv3.out_channels
        
        return self.out_channels - old_out
    
    def get_stats(self) -> Dict:
        return {
            'in_channels': self.in_channels,
            'mid_channels': self.mid_channels,
            'out_channels': self.out_channels,
            'original_mid': self._original_mid_channels,
            'stride': self.stride,
            'total_connections': self.total_connections,
            'max_connections': self.max_connections,
            'connection_sparsity': f'{self.connection_sparsity:.1%}',
            'filter_sparsity': f'{self.filter_sparsity:.1%}',
            'conv1_stats': self.conv1.get_stats(),
            'conv2_stats': self.conv2.get_stats(),
            'conv3_stats': self.conv3.get_stats(),
            'has_downsample': self.downsample is not None,
            'evolution_count': self._evolution_count,
        }
    
    def extra_repr(self) -> str:
        return (f'in={self.in_channels}, mid={self.mid_channels}, out={self.out_channels}, '
                f'stride={self.stride}, conn_sparsity={self.connection_sparsity:.1%}, '
                f'filter_sparsity={self.filter_sparsity:.1%}')

