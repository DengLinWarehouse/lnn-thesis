# -*- coding: utf-8 -*-
"""
DPPUnitResNet - 神经元级进化 ResNet
================================

完整实现神经元级（Filter级）进化的ResNet-50/101网络。

核心特性：
1. Filter级剪枝：基于Fisher信息删除不重要的Filter
2. Filter级生长：Mitosis策略复制重要Filter
3. 级联同步：自动处理维度变化的传播

创建日期: 2025-12-25
"""

import torch
import torch.nn as nn
from torch.optim import Optimizer
from typing import List, Dict, Optional, Tuple

from ..core import DPPUnitConv2d, DPPUnitBatchNorm2d, DPPUnitLinear
from ..blocks import DPPUnitBottleneck


class DPPUnitResNet(nn.Module):
    """
    神经元级进化 ResNet 基类
    
    Args:
        block: Bottleneck类
        layers: 每个stage的block数量
        num_classes: 分类数
        in_channels: 输入图像通道数
        groups: 分组卷积组数
        width_per_group: 每组宽度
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
        self.conv1 = DPPUnitConv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = DPPUnitBatchNorm2d(64)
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
        self.fc = DPPUnitLinear(512 * block.expansion, num_classes)
        
        # 初始化
        self._init_weights()
        
        # 进化统计
        self._evolution_count = 0
        self._hooks_attached = False
    
    def _make_layer(self, block, mid_channels: int, num_blocks: int, stride: int) -> nn.Sequential:
        """构建一个stage"""
        layers = []
        
        out_channels = mid_channels * block.expansion
        
        # 第一个block可能需要下采样
        layers.append(block(
            in_channels=self._current_channels,
            mid_channels=mid_channels,
            out_channels=out_channels,
            stride=stride,
            groups=self.groups,
            base_width=self.base_width
        ))
        
        self._current_channels = out_channels
        
        # 后续blocks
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
        """初始化权重"""
        for m in self.modules():
            if isinstance(m, DPPUnitConv2d):
                nn.init.kaiming_normal_(
                    m.weight.view(m.out_channels, m.in_channels, *m.kernel_size),
                    mode='fan_out', nonlinearity='relu'
                )
            elif isinstance(m, DPPUnitBatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # stem
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        # stages
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        # head
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        
        return x
    
    @property
    def filter_sparsity(self) -> float:
        """便捷属性：返回整体Filter级稀疏度（0-1之间）。"""
        stats = self.get_sparsity_stats()
        return stats.get('filter_sparsity', 0.0)
    
    @property
    def connection_sparsity(self) -> float:
        """DPPUnitResNet不执行连接级剪枝，兼容接口返回0。"""
        return 0.0
    
    def attach_importance_hooks(self):
        """挂载所有层的重要性计算钩子"""
        if self._hooks_attached:
            return
        
        self.conv1.attach_importance_hooks()
        
        for layer in [self.layer1, self.layer2, self.layer3, self.layer4]:
            for block in layer:
                block.attach_importance_hooks()
        
        self.fc.attach_importance_hooks()
        self._hooks_attached = True
    
    def detach_importance_hooks(self):
        """移除所有钩子"""
        self.conv1.detach_importance_hooks()
        
        for layer in [self.layer1, self.layer2, self.layer3, self.layer4]:
            for block in layer:
                block.detach_importance_hooks()
        
        self.fc.detach_importance_hooks()
        self._hooks_attached = False
    
    @torch.no_grad()
    def evolve(self, optimizer: Optimizer,
               prune_ratio: float = 0.1,
               grow_ratio: float = 0.05,
               evolve_stem: bool = False,
               evolve_fc: bool = False,
               min_filters: int = 1) -> Dict:
        """
        执行一次完整的网络进化
        
        Args:
            optimizer: 优化器
            prune_ratio: 剪枝比例
            grow_ratio: 生长比例
            evolve_stem: 是否进化stem层
            evolve_fc: 是否进化全连接层
        """
        stats = {
            'stem': {},
            'layer1': [],
            'layer2': [],
            'layer3': [],
            'layer4': [],
            'fc': {},
        }
        
        # stem进化
        if evolve_stem:
            stem_stats = self._evolve_stem(optimizer, prune_ratio, grow_ratio, min_filters=min_filters)
            stats['stem'] = stem_stats
        
        # 各stage进化
        for layer_name in ['layer1', 'layer2', 'layer3', 'layer4']:
            layer = getattr(self, layer_name)
            for i, block in enumerate(layer):
                block_stats = block.evolve(optimizer, prune_ratio, grow_ratio, min_filters=min_filters)
                stats[layer_name].append(block_stats)
        
        # FC层进化（通常不建议）
        if evolve_fc:
            fc_stats = self._evolve_fc(optimizer, prune_ratio, grow_ratio)
            stats['fc'] = fc_stats
        
        self._evolution_count += 1
        stats['evolution_count'] = self._evolution_count
        
        return stats
    
    @torch.no_grad()
    def _evolve_stem(self, optimizer: Optimizer,
                     prune_ratio: float, grow_ratio: float,
                     min_filters: int = 1) -> Dict:
        """进化stem层"""
        stats = {'before': self.conv1.out_channels, 'pruned': 0, 'grown': 0}
        
        if prune_ratio > 0 and self.conv1.out_channels > min_filters:
            importance = self.conv1.get_importance_scores()
            n_prune = max(1, int(self.conv1.out_channels * prune_ratio))
            n_keep = max(min_filters, self.conv1.out_channels - n_prune)
            
            _, keep_indices = torch.topk(importance, n_keep, largest=True)
            keep_indices = keep_indices.sort().values
            
            # stem剪枝并级联到layer1
            self.conv1.prune_out_channels(optimizer, keep_indices)
            self.bn1.sync_prune(optimizer, keep_indices)
            
            # 级联到layer1第一个block
            self.layer1[0].sync_input_prune(optimizer, keep_indices)
            
            stats['pruned'] = n_prune
        
        if grow_ratio > 0 and stats['pruned'] > 0:
            n_grow = max(1, int(stats['pruned'] * grow_ratio))
            old_out = self.conv1.out_channels
            
            self.conv1.grow_out_channels(optimizer, n_grow)
            actual_grown = self.conv1.out_channels - old_out
            
            self.bn1.sync_grow(optimizer, actual_grown)
            self.layer1[0].sync_input_grow(optimizer, actual_grown)
            
            stats['grown'] = actual_grown
        
        stats['after'] = self.conv1.out_channels
        return stats
    
    @torch.no_grad()
    def _evolve_fc(self, optimizer: Optimizer,
                   prune_ratio: float, grow_ratio: float) -> Dict:
        """进化FC层"""
        # 通常不进化FC层，因为输出维度固定为num_classes
        return {'note': 'FC layer evolution skipped - output dimension fixed'}
    
    def get_sparsity_stats(self) -> Dict:
        """获取整体稀疏度统计
        
        注意：DPPUnitResNet 执行的是 Filter 级（神经元级）剪枝，
        因此返回 filter_sparsity 而非 connection_sparsity。
        """
        # 计算 Filter 稀疏度（基于 Filter 数量变化）
        total_original_filters = 0
        current_filters = 0
        
        # 计算参数量（用于统计）
        total_params = 0
        current_params = 0
        
        for name, module in self.named_modules():
            if isinstance(module, DPPUnitConv2d):
                # Filter 稀疏度统计
                total_original_filters += module._original_out_channels
                current_filters += module.out_channels
                
                # 参数量统计
                total_params += module._original_out_channels * module.in_channels * \
                               module.kernel_size[0] * module.kernel_size[1]
                current_params += module.out_channels * module.in_channels * \
                                 module.kernel_size[0] * module.kernel_size[1]
            elif isinstance(module, DPPUnitLinear):
                # Filter/Neuron 稀疏度统计
                total_original_filters += module._original_out_features
                current_filters += module.out_features
                
                # 参数量统计
                total_params += module._original_out_features * module.in_features
                current_params += module.out_features * module.in_features
        
        base_ratio = 1.0 - (current_filters / total_original_filters) if total_original_filters > 0 else 0.0
        filter_sparsity = max(0.0, min(1.0, float(base_ratio)))
        
        return {
            'total_params': total_params,
            'current_params': current_params,
            # DPPUnitResNet 是 Filter 级稀疏，返回 filter_sparsity
            'filter_sparsity': filter_sparsity,
            # 连接稀疏度为 0（DPPUnitResNet 不做连接级剪枝）
            'connection_sparsity': 0.0,
            # 保持向后兼容：sparsity 也返回 filter_sparsity
            'sparsity': filter_sparsity,
            'total_original_filters': total_original_filters,
            'current_filters': current_filters,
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


def DPPUnitResNet50(num_classes: int = 2, in_channels: int = 3, **kwargs) -> DPPUnitResNet:
    """
    神经元级进化 ResNet-50
    
    Args:
        num_classes: 分类数量
        in_channels: 输入通道数
    """
    return DPPUnitResNet(
        DPPUnitBottleneck,
        [3, 4, 6, 3],
        num_classes=num_classes,
        in_channels=in_channels,
        **kwargs
    )


def DPPUnitResNet101(num_classes: int = 2, in_channels: int = 3, **kwargs) -> DPPUnitResNet:
    """神经元级进化 ResNet-101"""
    return DPPUnitResNet(
        DPPUnitBottleneck,
        [3, 4, 23, 3],
        num_classes=num_classes,
        in_channels=in_channels,
        **kwargs
    )

