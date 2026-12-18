# -*- coding: utf-8 -*-
"""
DPPConnectionResNet - 连接级进化 ResNet
====================================

完整实现连接级进化的ResNet-50/101网络。

核心特性：
1. 连接级剪枝：基于Taylor近似删除不重要的连接
2. 连接级生长：添加新连接
3. 维度保持：Filter数量固定，仅减少有效参数

创建日期: 2025-12-25
"""

import torch
import torch.nn as nn
from torch.optim import Optimizer
from typing import List, Dict, Optional

from ..core import DPPConnectionConv2d, DPPConnectionBatchNorm2d, DPPConnectionLinear
from ..blocks import DPPConnectionBottleneck


class DPPConnectionResNet(nn.Module):
    """
    连接级进化 ResNet 基类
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
        self.conv1 = DPPConnectionConv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = DPPConnectionBatchNorm2d(64)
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
        self.fc = DPPConnectionLinear(512 * block.expansion, num_classes)
        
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
        for m in self.modules():
            if isinstance(m, DPPConnectionConv2d):
                # 稀疏层已在构造时初始化
                pass
            elif isinstance(m, DPPConnectionBatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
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
    
    @property
    def connection_sparsity(self) -> float:
        """便捷属性：返回连接级稀疏度（0-1之间）。"""
        return max(0.0, min(1.0, float(self.sparsity)))
    
    @property
    def filter_sparsity(self) -> float:
        """连接级网络默认Filter稀疏度为0，用于统一接口。"""
        return 0.0
    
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
        """总连接数"""
        total = self.conv1.num_connections + self.fc.num_connections
        
        for layer in [self.layer1, self.layer2, self.layer3, self.layer4]:
            for block in layer:
                total += block.total_connections
        
        return total
    
    @property
    def max_connections(self) -> int:
        """最大连接数"""
        total = self.conv1.max_connections + self.fc.max_connections
        
        for layer in [self.layer1, self.layer2, self.layer3, self.layer4]:
            for block in layer:
                total += block.max_connections
        
        return total
    
    @property
    def sparsity(self) -> float:
        """整体稀疏度"""
        if self.max_connections == 0:
            return 0.0
        return 1.0 - (self.total_connections / self.max_connections)
    
    @torch.no_grad()
    def evolve(self, optimizer: Optimizer,
               prune_ratio: float = 0.1,
               grow_ratio: float = 0.05,
               evolve_stem: bool = True,
               evolve_fc: bool = True,
               # 参数别名，保持API一致性
               connection_prune_ratio: Optional[float] = None,
               connection_grow_ratio: Optional[float] = None) -> Dict:
        """
        执行一次完整的网络进化
        
        Args:
            optimizer: 优化器
            prune_ratio: 连接剪枝比例 (别名: connection_prune_ratio)
            grow_ratio: 连接生长比例 (别名: connection_grow_ratio)
            evolve_stem: 是否进化stem层
            evolve_fc: 是否进化FC层
            connection_prune_ratio: prune_ratio的别名，优先使用
            connection_grow_ratio: grow_ratio的别名，优先使用
        """
        # 支持参数别名
        if connection_prune_ratio is not None:
            prune_ratio = connection_prune_ratio
        if connection_grow_ratio is not None:
            grow_ratio = connection_grow_ratio
        stats = {
            'before_connections': self.total_connections,
            'before_sparsity': self.sparsity,
            'stem': {},
            'layer1': [],
            'layer2': [],
            'layer3': [],
            'layer4': [],
            'fc': {},
        }
        
        # stem进化 - 禁用被动死亡，避免与 bn1 和 layer1 的维度不匹配
        if evolve_stem:
            stem_stats = self.conv1.evolve(
                optimizer, 
                connection_prune_ratio=prune_ratio, 
                connection_grow_ratio=grow_ratio,
                enable_passive_death=False
            )
            stats['stem'] = stem_stats
        
        # 各stage进化
        for layer_name in ['layer1', 'layer2', 'layer3', 'layer4']:
            layer = getattr(self, layer_name)
            for i, block in enumerate(layer):
                block_stats = block.evolve(
                    optimizer, 
                    connection_prune_ratio=prune_ratio, 
                    connection_grow_ratio=grow_ratio
                )
                stats[layer_name].append(block_stats)
        
        # FC层进化
        if evolve_fc:
            fc_stats = self.fc.evolve(
                optimizer, 
                connection_prune_ratio=prune_ratio, 
                connection_grow_ratio=grow_ratio
            )
            stats['fc'] = fc_stats
        
        self._evolution_count += 1
        stats['after_connections'] = self.total_connections
        stats['after_sparsity'] = self.sparsity
        stats['evolution_count'] = self._evolution_count
        
        return stats
    
    def get_sparsity_stats(self) -> Dict:
        """获取整体稀疏度统计
        
        注意：DPPConnectionResNet 执行的是连接级剪枝，
        因此返回 connection_sparsity 而非 filter_sparsity。
        """
        return {
            'total_connections': self.total_connections,
            'max_connections': self.max_connections,
            # DPPConnectionResNet 是连接级稀疏，返回 connection_sparsity
            'connection_sparsity': self.sparsity,
            # Filter 稀疏度为 0（DPPConnectionResNet 不做主动 Filter 剪枝）
            'filter_sparsity': 0.0,
            # 保持向后兼容
            'sparsity': self.sparsity,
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


def DPPConnectionResNet50(num_classes: int = 2, in_channels: int = 3, **kwargs) -> DPPConnectionResNet:
    """
    连接级进化 ResNet-50
    """
    return DPPConnectionResNet(
        DPPConnectionBottleneck,
        [3, 4, 6, 3],
        num_classes=num_classes,
        in_channels=in_channels,
        **kwargs
    )


def DPPConnectionResNet101(num_classes: int = 2, in_channels: int = 3, **kwargs) -> DPPConnectionResNet:
    """连接级进化 ResNet-101"""
    return DPPConnectionResNet(
        DPPConnectionBottleneck,
        [3, 4, 23, 3],
        num_classes=num_classes,
        in_channels=in_channels,
        **kwargs
    )

