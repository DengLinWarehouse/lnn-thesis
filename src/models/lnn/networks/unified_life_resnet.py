# -*- coding: utf-8 -*-
"""
UnifiedLifeResNet - 统一融合进化 ResNet
=======================================

完整实现统一融合进化的ResNet-50/101网络。

核心特性：
1. 双粒度进化：同时支持Filter级和连接级
2. 被动死亡：连接完全剪除后Filter自动删除
3. Mitosis生长：复制重要Filter进行生长

创建日期: 2025-12-25
"""

import torch
import torch.nn as nn
from torch.optim import Optimizer
from typing import List, Dict, Optional

from ..core import UnifiedLifeConv2d, UnifiedLifeBatchNorm2d, UnifiedLifeLinear
from ..blocks import UnifiedLifeBottleneck


class UnifiedLifeResNet(nn.Module):
    """
    统一融合进化 ResNet 基类
    """
    
    def __init__(
        self,
        block,
        layers: List[int],
        num_classes: int = 2,
        in_channels: int = 3,
        groups: int = 1,
        width_per_group: int = 64
    ):
        super().__init__()
        
        self.num_classes = num_classes
        self.in_channels = in_channels
        self.groups = groups
        self.base_width = width_per_group
        
        # stem
        self.conv1 = UnifiedLifeConv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = UnifiedLifeBatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        # stages
        self._current_channels = 64
        self.layer1 = self._make_layer(block, 64, layers[0], stride=1)
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)
        
        # head
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = UnifiedLifeLinear(512 * block.expansion, num_classes)
        
        self._init_weights()
        self._evolution_count = 0
        self._hooks_attached = False
    
    def _make_layer(self, block, mid_channels: int, num_blocks: int, stride: int) -> nn.Sequential:
        layers = []
        out_channels = mid_channels * block.expansion
        
        layers.append(block(
            in_channels=self._current_channels,
            mid_channels=mid_channels,
            out_channels=out_channels,
            stride=stride,
            groups=self.groups,
            base_width=self.base_width
        ))
        
        self._current_channels = out_channels
        
        for _ in range(1, num_blocks):
            layers.append(block(
                in_channels=self._current_channels,
                mid_channels=mid_channels,
                out_channels=out_channels,
                stride=1,
                groups=self.groups,
                base_width=self.base_width
            ))
        
        return nn.Sequential(*layers)
    
    def _init_weights(self):
        pass  # 稀疏层已在构造时初始化
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        
        return x
    
    def attach_importance_hooks(self):
        if self._hooks_attached:
            return
        
        self.conv1.attach_importance_hooks()
        
        for layer in [self.layer1, self.layer2, self.layer3, self.layer4]:
            for block in layer:
                block.attach_importance_hooks()
        
        self.fc.attach_importance_hooks()
        self._hooks_attached = True
    
    def detach_importance_hooks(self):
        self.conv1.detach_importance_hooks()
        
        for layer in [self.layer1, self.layer2, self.layer3, self.layer4]:
            for block in layer:
                block.detach_importance_hooks()
        
        self.fc.detach_importance_hooks()
        self._hooks_attached = False
    
    @property
    def total_connections(self) -> int:
        total = self.conv1.num_connections + self.fc.num_connections
        
        for layer in [self.layer1, self.layer2, self.layer3, self.layer4]:
            for block in layer:
                total += block.total_connections
        
        return total
    
    @property
    def max_connections(self) -> int:
        total = self.conv1.max_connections + self.fc.max_connections
        
        for layer in [self.layer1, self.layer2, self.layer3, self.layer4]:
            for block in layer:
                total += block.max_connections
        
        return total
    
    @property
    def connection_sparsity(self) -> float:
        if self.max_connections == 0:
            return 0.0
        return 1.0 - (self.total_connections / self.max_connections)
    
    @property
    def filter_sparsity(self) -> float:
        """计算整体Filter稀疏度"""
        total_original = 0
        total_current = 0
        
        # stem
        total_original += self.conv1._original_out_channels
        total_current += self.conv1.out_channels
        
        # blocks
        for layer in [self.layer1, self.layer2, self.layer3, self.layer4]:
            for block in layer:
                total_original += block._original_mid_channels
                total_current += block.mid_channels
        
        if total_original == 0:
            return 0.0
        return 1.0 - (total_current / total_original)
    
    @torch.no_grad()
    def evolve(self, optimizer: Optimizer,
               filter_prune_ratio: float = 0.0,  # 默认不主动剪枝Filter（遵循LNN原则）
               connection_prune_ratio: float = 0.1,
               filter_grow_ratio: float = 0.05,
               connection_grow_ratio: float = 0.05,
               enable_passive_death: bool = True,
               evolve_stem: bool = False,
               evolve_fc: bool = False,
               use_filter_aware_pruning: bool = False,
               filter_importance_weight: float = 0.5) -> Dict:
        """
        执行一次完整的网络进化 (符合LNN协同进化原则)
        
        LNN核心原则：
        - 神经元级进化与连接级进化是互补的，不是互斥的
        - 不能因为神经元重要性低就直接删除神经元
        - 只有当神经元的所有连接都死亡时，才能删除该神经元（被动死亡）
        
        Args:
            optimizer: 优化器
            filter_prune_ratio: Filter剪枝比例（默认0，不主动剪枝）
            connection_prune_ratio: 连接剪枝比例
            filter_grow_ratio: Filter生长比例（用于恢复被动死亡损失的容量）
            connection_grow_ratio: 连接生长比例
            enable_passive_death: 是否启用被动死亡检测
            evolve_stem: 是否进化stem层
            evolve_fc: 是否进化FC层
            use_filter_aware_pruning: 【方案A】是否启用Filter感知连接剪枝
            filter_importance_weight: Filter重要性权重 α∈[0,1]，越大越倾向剪枝弱Filter的连接
        """
        stats = {
            'before_connections': self.total_connections,
            'before_connection_sparsity': self.connection_sparsity,
            'before_filter_sparsity': self.filter_sparsity,
            'use_filter_aware_pruning': use_filter_aware_pruning,
            'filter_importance_weight': filter_importance_weight if use_filter_aware_pruning else None,
            'stem': {},
            'layer1': [],
            'layer2': [],
            'layer3': [],
            'layer4': [],
            'fc': {},
            'total_passive_deaths': 0,  # 统计总被动死亡数
        }
        
        # stem进化
        if evolve_stem:
            if use_filter_aware_pruning and hasattr(self.conv1, 'filter_aware_connection_pruning'):
                # 使用方案A：Filter感知连接剪枝
                stem_stats = self.conv1.evolve_with_filter_aware_pruning(
                    optimizer,
                    connection_prune_ratio=connection_prune_ratio,
                    filter_importance_weight=filter_importance_weight,
                    filter_grow_ratio=filter_grow_ratio,
                    connection_grow_ratio=connection_grow_ratio
                )
            else:
                stem_stats = self.conv1.evolve(
                    optimizer,
                    filter_prune_ratio=filter_prune_ratio,
                    connection_prune_ratio=connection_prune_ratio,
                    filter_grow_ratio=filter_grow_ratio,
                    connection_grow_ratio=connection_grow_ratio,
                    enable_passive_death=enable_passive_death
                )
            stats['stem'] = stem_stats
            stats['total_passive_deaths'] += stem_stats.get('passive_deaths', 0)
            
            # 级联到layer1
            if stem_stats.get('pruned_filters_active', 0) > 0 or stem_stats.get('pruned_filters_passive', 0) > 0:
                # 需要获取新的stem输出通道并同步
                pass  # 在实际应用中需要更复杂的级联逻辑
        
        # 各stage进化
        for layer_name in ['layer1', 'layer2', 'layer3', 'layer4']:
            layer = getattr(self, layer_name)
            for i, block in enumerate(layer):
                if use_filter_aware_pruning:
                    # 使用方案A：Filter感知连接剪枝
                    block_stats = block.evolve_with_filter_aware_pruning(
                        optimizer,
                        connection_prune_ratio=connection_prune_ratio,
                        filter_importance_weight=filter_importance_weight,
                        filter_grow_ratio=filter_grow_ratio,
                        connection_grow_ratio=connection_grow_ratio
                    )
                else:
                    block_stats = block.evolve(
                        optimizer,
                        filter_prune_ratio=filter_prune_ratio,
                        connection_prune_ratio=connection_prune_ratio,
                        filter_grow_ratio=filter_grow_ratio,
                        connection_grow_ratio=connection_grow_ratio,
                        enable_passive_death=enable_passive_death
                    )
                stats[layer_name].append(block_stats)
                stats['total_passive_deaths'] += block_stats.get('passive_deaths', 0)
        
        # FC层进化
        if evolve_fc:
            fc_stats = self.fc.evolve(
                optimizer,
                neuron_prune_ratio=0,  # 不剪枝FC输出
                connection_prune_ratio=connection_prune_ratio,
                neuron_grow_ratio=0,
                connection_grow_ratio=connection_grow_ratio,
                enable_passive_death=False
            )
            stats['fc'] = fc_stats
        
        self._evolution_count += 1
        stats['after_connections'] = self.total_connections
        stats['after_connection_sparsity'] = self.connection_sparsity
        stats['after_filter_sparsity'] = self.filter_sparsity
        stats['evolution_count'] = self._evolution_count
        
        return stats
    
    def get_sparsity_stats(self) -> Dict:
        """获取整体稀疏度统计"""
        return {
            'total_connections': self.total_connections,
            'max_connections': self.max_connections,
            'connection_sparsity': self.connection_sparsity,
            'filter_sparsity': self.filter_sparsity,
            'evolution_count': self._evolution_count,
        }
    
    def get_layer_stats(self) -> Dict:
        """获取各层详细统计"""
        stats = {
            'stem': {
                'conv1': self.conv1.get_stats(),
                'bn1': self.bn1.get_stats(),
            },
            'layers': {},
        }
        
        for layer_name in ['layer1', 'layer2', 'layer3', 'layer4']:
            layer = getattr(self, layer_name)
            stats['layers'][layer_name] = [
                block.get_stats() for block in layer
            ]
        
        stats['fc'] = self.fc.get_stats()
        
        return stats


def UnifiedLifeResNet50(num_classes: int = 2, in_channels: int = 3, **kwargs) -> UnifiedLifeResNet:
    """
    统一融合进化 ResNet-50
    """
    return UnifiedLifeResNet(
        UnifiedLifeBottleneck,
        [3, 4, 6, 3],
        num_classes=num_classes,
        in_channels=in_channels,
        **kwargs
    )


def UnifiedLifeResNet101(num_classes: int = 2, in_channels: int = 3, **kwargs) -> UnifiedLifeResNet:
    """统一融合进化 ResNet-101"""
    return UnifiedLifeResNet(
        UnifiedLifeBottleneck,
        [3, 4, 23, 3],
        num_classes=num_classes,
        in_channels=in_channels,
        **kwargs
    )

