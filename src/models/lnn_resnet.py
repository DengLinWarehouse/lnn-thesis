"""
LNNResNet - 统一进化版 ResNet
==============================

使用 UnifiedLifeXxx 层实现完整的 ResNet 系列模型。
支持神经元级（filter级）+ 连接级的双粒度进化。

支持的模型：
- LNNResNet18: 使用 LNNBasicBlock，layers=[2,2,2,2]
- LNNResNet34: 使用 LNNBasicBlock，layers=[3,4,6,3]
- LNNResNet50: 使用 LNNBottleneck，layers=[3,4,6,3]
- LNNResNet101: 使用 LNNBottleneck，layers=[3,4,23,3]
- LNNResNet152: 使用 LNNBottleneck，layers=[3,8,36,3]

创建日期: 2025-12-23
"""

import torch
import torch.nn as nn
from torch.optim import Optimizer
from typing import Dict, List, Type, Optional, Union

from ..core.unified_life_conv import UnifiedLifeConv2d
from ..core.unified_life_batchnorm import UnifiedLifeBatchNorm2d
from ..core.unified_life_linear import UnifiedLifeLinear
from .lnn_bottleneck import LNNBottleneck
from .lnn_basic_block import LNNBasicBlock


class LNNResNet(nn.Module):
    """
    统一进化版 ResNet
    
    支持 ResNet-18, 34, 50, 101, 152 等变体。
    所有层支持神经元级 + 连接级统一进化。
    
    Args:
        block: Block 类型（LNNBasicBlock 或 LNNBottleneck）
        layers: 每个 Stage 的 Block 数量列表
        num_classes: 分类数
        in_channels: 输入通道数（默认 3）
        base_width: 基础通道宽度（默认 64）
        stem_type: Stem 类型（'cifar' 或 'imagenet'）
    
    使用示例：
    ```python
    # 创建 ResNet-50
    model = LNNResNet50(num_classes=1000)
    
    # 创建适合 CIFAR 的 ResNet-18
    model = LNNResNet18(num_classes=10, stem_type='cifar')
    
    # 执行统一进化
    stats = model.evolve(optimizer, connection_prune_ratio=0.1)
    ```
    """
    
    def __init__(
        self, 
        block: Type[Union[LNNBasicBlock, LNNBottleneck]],
        layers: List[int],
        num_classes: int = 1000,
        in_channels: int = 3,
        base_width: int = 64,
        stem_type: str = 'imagenet'
    ):
        super().__init__()
        
        self.block = block
        self.num_classes = num_classes
        self.base_width = base_width
        self.stem_type = stem_type
        
        # 当前输入通道（用于构建 Stage）
        self.in_planes = base_width
        
        # ============================================================
        # Stem（输入层）
        # ============================================================
        
        if stem_type == 'cifar':
            # CIFAR 专用 Stem：3×3 Conv，无 MaxPool
            self.conv1 = UnifiedLifeConv2d(
                in_channels, base_width,
                kernel_size=3, stride=1, padding=1, bias=False
            )
            self.bn1 = UnifiedLifeBatchNorm2d(base_width)
            self.maxpool = None
        else:
            # ImageNet 标准 Stem：7×7 Conv + MaxPool
            self.conv1 = UnifiedLifeConv2d(
                in_channels, base_width,
                kernel_size=7, stride=2, padding=3, bias=False
            )
            self.bn1 = UnifiedLifeBatchNorm2d(base_width)
            self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        self.relu = nn.ReLU(inplace=False)
        
        # ============================================================
        # Stages
        # ============================================================
        
        # Stage 1: 输出 base_width * expansion
        self.layer1 = self._make_layer(block, base_width, layers[0], stride=1)
        
        # Stage 2: 输出 base_width * 2 * expansion
        self.layer2 = self._make_layer(block, base_width * 2, layers[1], stride=2)
        
        # Stage 3: 输出 base_width * 4 * expansion
        self.layer3 = self._make_layer(block, base_width * 4, layers[2], stride=2)
        
        # Stage 4: 输出 base_width * 8 * expansion
        self.layer4 = self._make_layer(block, base_width * 8, layers[3], stride=2)
        
        # ============================================================
        # Classifier（输出层）
        # ============================================================
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        
        final_channels = base_width * 8 * block.expansion
        self.fc = UnifiedLifeLinear(final_channels, num_classes)
        
        # 初始化
        self._init_weights()
        
        # 统计
        self._evolution_count = 0
    
    def _make_layer(
        self, 
        block: Type[Union[LNNBasicBlock, LNNBottleneck]],
        planes: int,
        blocks: int,
        stride: int = 1
    ) -> nn.Sequential:
        """构建一个 Stage"""
        layers = []
        
        # 第一个 Block（可能有下采样）
        out_channels = planes * block.expansion
        layers.append(block(self.in_planes, out_channels, stride=stride))
        
        # 更新 in_planes
        self.in_planes = out_channels
        
        # 后续 Block
        for _ in range(1, blocks):
            layers.append(block(self.in_planes, out_channels, stride=1))
        
        return nn.Sequential(*layers)
    
    def _init_weights(self):
        """初始化权重"""
        for m in self.modules():
            if isinstance(m, UnifiedLifeConv2d):
                # Kaiming 初始化已在 UnifiedLifeConv2d 内部完成
                pass
            elif isinstance(m, UnifiedLifeBatchNorm2d):
                if m.affine:
                    nn.init.ones_(m.weight)
                    nn.init.zeros_(m.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播"""
        # Stem
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        
        if self.maxpool is not None:
            x = self.maxpool(x)
        
        # Stages
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        # Classifier
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        
        return x
    
    # ============================================================
    # 重要性评估钩子
    # ============================================================
    
    def attach_importance_hooks(self):
        """挂载所有层的重要性评估钩子"""
        self.conv1.attach_importance_hooks()
        
        for layer in [self.layer1, self.layer2, self.layer3, self.layer4]:
            for block in layer:
                block.attach_importance_hooks()
        
        self.fc.attach_importance_hooks()
    
    def detach_importance_hooks(self):
        """移除所有层的重要性评估钩子"""
        self.conv1.detach_importance_hooks()
        
        for layer in [self.layer1, self.layer2, self.layer3, self.layer4]:
            for block in layer:
                block.detach_importance_hooks()
        
        self.fc.detach_importance_hooks()
    
    # ============================================================
    # 统一进化接口
    # ============================================================
    
    @torch.no_grad()
    def evolve(self, optimizer: Optimizer,
               connection_prune_ratio: float = 0.0,
               connection_grow_ratio: float = 0.0,
               filter_prune_ratio: float = 0.0,
               filter_grow_ratio: float = 0.0,
               evolve_stem: bool = False,
               evolve_classifier: bool = False,
               evolve_internal_dims: bool = True) -> Dict:
        """
        执行统一进化
        
        进化策略：
        1. Stem（conv1）：默认不进化（保持输入兼容）
        2. 各 Stage 的 Block：
           - 连接级：对所有 Conv 进行稀疏化
           - Filter 级：对内部维度（Bottleneck 的 mid_channels）进行进化
        3. Classifier（fc）：默认不进化（保持输出兼容）
        
        Args:
            optimizer: 优化器
            connection_prune_ratio: 连接剪枝比例
            connection_grow_ratio: 连接生长比例
            filter_prune_ratio: Filter 剪枝比例
            filter_grow_ratio: Filter 生长比例
            evolve_stem: 是否进化 Stem（默认 False）
            evolve_classifier: 是否进化 Classifier（默认 False）
            evolve_internal_dims: 是否进化内部维度（默认 True）
        
        Returns:
            进化统计字典
        """
        stats = {
            'stem': None,
            'layer1': [],
            'layer2': [],
            'layer3': [],
            'layer4': [],
            'classifier': None,
            'total_pruned_connections': 0,
            'total_grown_connections': 0,
        }
        
        # ============================================================
        # 1. Stem 进化（可选）
        # ============================================================
        
        if evolve_stem and connection_prune_ratio > 0:
            stats['stem'] = self.conv1.evolve(
                optimizer,
                filter_prune_ratio=0,  # Stem 不进化 filter
                connection_prune_ratio=connection_prune_ratio,
                filter_grow_ratio=0,
                connection_grow_ratio=connection_grow_ratio,
                enable_passive_death=False
            )
        
        # ============================================================
        # 2. Stages 进化
        # ============================================================
        
        for layer_name, layer in [
            ('layer1', self.layer1),
            ('layer2', self.layer2),
            ('layer3', self.layer3),
            ('layer4', self.layer4),
        ]:
            for block in layer:
                block_stats = block.evolve(
                    optimizer,
                    connection_prune_ratio=connection_prune_ratio,
                    connection_grow_ratio=connection_grow_ratio,
                    filter_prune_ratio=filter_prune_ratio if evolve_internal_dims else 0,
                    filter_grow_ratio=filter_grow_ratio if evolve_internal_dims else 0,
                    evolve_internal=evolve_internal_dims,
                    evolve_output=False  # 输出维度不进化，保持 Stage 边界稳定
                )
                stats[layer_name].append(block_stats)
        
        # ============================================================
        # 3. Classifier 进化（可选）
        # ============================================================
        
        if evolve_classifier and connection_prune_ratio > 0:
            stats['classifier'] = self.fc.evolve(
                optimizer,
                neuron_prune_ratio=0,  # 不进化神经元（保持输出维度）
                connection_prune_ratio=connection_prune_ratio,
                neuron_grow_ratio=0,
                connection_grow_ratio=connection_grow_ratio,
                enable_passive_death=False
            )
        
        self._evolution_count += 1
        return stats
    
    # ============================================================
    # 统计信息
    # ============================================================
    
    def get_all_unified_layers(self) -> List[Union[UnifiedLifeConv2d, UnifiedLifeLinear]]:
        """获取所有统一进化层"""
        layers = [self.conv1]
        
        for layer in [self.layer1, self.layer2, self.layer3, self.layer4]:
            for block in layer:
                layers.extend([block.conv1, block.conv2])
                if hasattr(block, 'conv3'):  # Bottleneck
                    layers.append(block.conv3)
                if block.adapter is not None:
                    layers.append(block.adapter.projection)
        
        layers.append(self.fc)
        return layers
    
    @property
    def total_sparsity(self) -> float:
        """总连接稀疏度"""
        layers = self.get_all_unified_layers()
        total_conns = sum(l.num_connections for l in layers if hasattr(l, 'num_connections'))
        max_conns = sum(l.max_connections for l in layers if hasattr(l, 'max_connections'))
        
        if max_conns == 0:
            return 0.0
        return 1.0 - (total_conns / max_conns)
    
    @property
    def num_parameters(self) -> int:
        """参数数量"""
        return sum(p.numel() for p in self.parameters())
    
    def get_stats(self) -> Dict:
        """获取统计信息"""
        return {
            'model': f'LNNResNet-{self._get_depth()}',
            'block_type': self.block.__name__,
            'num_classes': self.num_classes,
            'stem_type': self.stem_type,
            'total_sparsity': f'{self.total_sparsity:.1%}',
            'num_parameters': self.num_parameters,
            'evolution_count': self._evolution_count,
        }
    
    def _get_depth(self) -> int:
        """推断模型深度"""
        total_blocks = sum(len(layer) for layer in [
            self.layer1, self.layer2, self.layer3, self.layer4
        ])
        
        if self.block == LNNBasicBlock:
            # ResNet-18: 2+2+2+2=8 blocks -> 16 conv layers + 2 (stem + fc)
            # ResNet-34: 3+4+6+3=16 blocks -> 32 conv layers + 2
            if total_blocks == 8:
                return 18
            elif total_blocks == 16:
                return 34
        else:  # Bottleneck
            # ResNet-50: 3+4+6+3=16 blocks -> 48 conv layers + 2
            # ResNet-101: 3+4+23+3=33 blocks -> 99 conv layers + 2
            # ResNet-152: 3+8+36+3=50 blocks -> 150 conv layers + 2
            if total_blocks == 16:
                return 50
            elif total_blocks == 33:
                return 101
            elif total_blocks == 50:
                return 152
        
        return -1
    
    def extra_repr(self) -> str:
        return (f'depth={self._get_depth()}, num_classes={self.num_classes}, '
                f'sparsity={self.total_sparsity:.1%}')


# ============================================================
# 工厂函数
# ============================================================

def LNNResNet18(num_classes: int = 1000, **kwargs) -> LNNResNet:
    """创建 LNNResNet-18"""
    return LNNResNet(LNNBasicBlock, [2, 2, 2, 2], num_classes=num_classes, **kwargs)


def LNNResNet34(num_classes: int = 1000, **kwargs) -> LNNResNet:
    """创建 LNNResNet-34"""
    return LNNResNet(LNNBasicBlock, [3, 4, 6, 3], num_classes=num_classes, **kwargs)


def LNNResNet50(num_classes: int = 1000, **kwargs) -> LNNResNet:
    """创建 LNNResNet-50"""
    return LNNResNet(LNNBottleneck, [3, 4, 6, 3], num_classes=num_classes, **kwargs)


def LNNResNet101(num_classes: int = 1000, **kwargs) -> LNNResNet:
    """创建 LNNResNet-101"""
    return LNNResNet(LNNBottleneck, [3, 4, 23, 3], num_classes=num_classes, **kwargs)


def LNNResNet152(num_classes: int = 1000, **kwargs) -> LNNResNet:
    """创建 LNNResNet-152"""
    return LNNResNet(LNNBottleneck, [3, 8, 36, 3], num_classes=num_classes, **kwargs)


# ============================================================
# CIFAR 专用版本
# ============================================================

def LNNResNet18_CIFAR(num_classes: int = 10) -> LNNResNet:
    """创建适合 CIFAR-10/100 的 LNNResNet-18"""
    return LNNResNet(
        LNNBasicBlock, [2, 2, 2, 2],
        num_classes=num_classes,
        base_width=64,
        stem_type='cifar'
    )


def LNNResNet50_CIFAR(num_classes: int = 10) -> LNNResNet:
    """创建适合 CIFAR-10/100 的 LNNResNet-50"""
    return LNNResNet(
        LNNBottleneck, [3, 4, 6, 3],
        num_classes=num_classes,
        base_width=64,
        stem_type='cifar'
    )

