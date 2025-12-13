"""
LifeResNet - Dynamic Sparse ResNet Implementation.

This module provides a complete ResNet-18/34 implementation using dynamic
sparse layers. It supports physical pruning and growth during training
while maintaining architectural integrity through the mandatory adapter pattern.

Key Features:
    - ResNet-18 and ResNet-34 architectures
    - Four-stage structure (layer1-4) with progressive channel expansion
    - Automatic dependency chain construction for cascade synchronization
    - Compatible with EvolutionaryOptimizer for global pruning/growth

Reference:
    He et al., "Deep Residual Learning for Image Recognition", CVPR 2016
    LNN Architecture Whitepaper, Section 4.2

Example:
    >>> from lnn.models import LifeResNet
    >>> from lnn import EvolutionaryOptimizer
    >>> 
    >>> # Create model
    >>> model = LifeResNet(num_classes=10, depth=18)
    >>> 
    >>> # Setup optimizer with dependency tracking
    >>> optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    >>> evo = EvolutionaryOptimizer(optimizer, model)
    >>> model.build_chain(evo)  # Register all dependencies
    >>> 
    >>> # Training with evolution
    >>> evo.attach_hooks()
    >>> # ... training loop ...
    >>> evo.prune_global(0.1)
"""

import torch
import torch.nn as nn
from typing import List, Optional, Union

from lnn.modules.life_conv import LifeConv2d
from lnn.modules.life_batchnorm import LifeBatchNorm2d
from lnn.modules.life_linear import LifeLinear
from lnn.models.life_resnet_block import LifeResNetBlock


class LifeResNet(nn.Module):
    """
    Dynamic Sparse ResNet with Physical Pruning/Growth Support.
    
    This implementation uses LifeResNetBlock with mandatory adapters,
    enabling dynamic structural changes during training while maintaining
    valid network topology.
    
    Architecture Overview:
        - Initial: Conv 3x3 -> BN -> ReLU
        - Stage 1: 2-3 blocks, channels = base_channels
        - Stage 2: 2-4 blocks, channels = base_channels * 2  
        - Stage 3: 2-6 blocks, channels = base_channels * 4
        - Stage 4: 2-3 blocks, channels = base_channels * 8
        - Classifier: AdaptiveAvgPool -> LifeLinear
    
    Args:
        num_classes: Number of output classes (default: 10)
        in_channels: Number of input image channels (default: 3)
        depth: ResNet depth, either 18 or 34 (default: 18)
        base_channels: Base channel count (default: 64)
    
    Attributes:
        conv1: Initial convolutional layer
        bn1: Initial batch normalization
        layer1-4: Four stages of residual blocks
        fc: Final classifier layer
    
    Example:
        >>> model = LifeResNet(num_classes=100, depth=34)
        >>> x = torch.randn(4, 3, 32, 32)
        >>> out = model(x)  # Shape: [4, 100]
        >>> print(f"Parameters: {sum(p.numel() for p in model.parameters())}")
    """
    
    def __init__(
        self,
        num_classes: int = 10,
        in_channels: int = 3, 
        depth: int = 18,
        base_channels: int = 64
    ):
        super().__init__()
        
        self.in_planes = base_channels
        self.base_channels = base_channels
        
        # Determine block configuration based on depth
        if depth == 18:
            layers = [2, 2, 2, 2]
        elif depth == 34:
            layers = [3, 4, 6, 3]
        else:
            raise ValueError(
                f"Unsupported depth {depth}. Only ResNet-18 and ResNet-34 "
                "are supported in this implementation."
            )
        
        # Initial convolution (smaller kernel for CIFAR-style inputs)
        self.conv1 = LifeConv2d(
            in_channels, base_channels, kernel_size=3,
            stride=1, padding=1, bias=False
        )
        self.bn1 = LifeBatchNorm2d(base_channels)
        self.relu = nn.ReLU(inplace=True)
        
        # Four stages of residual blocks
        self.layer1 = self._make_layer(base_channels, layers[0], stride=1)
        self.layer2 = self._make_layer(base_channels * 2, layers[1], stride=2)
        self.layer3 = self._make_layer(base_channels * 4, layers[2], stride=2)
        self.layer4 = self._make_layer(base_channels * 8, layers[3], stride=2)
        
        # Global average pooling and classifier
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = LifeLinear(base_channels * 8, num_classes)
        
        # Store depth for reference
        self.depth = depth
        self._layers_config = layers
    
    def _make_layer(
        self, 
        planes: int, 
        blocks: int, 
        stride: int = 1
    ) -> nn.Sequential:
        """
        Create a stage of residual blocks.
        
        Args:
            planes: Output channels for this stage
            blocks: Number of blocks in this stage
            stride: Stride for the first block (for downsampling)
        
        Returns:
            Sequential container of LifeResNetBlocks
        """
        layers = []
        
        # First block handles stride and dimension change
        layers.append(LifeResNetBlock(self.in_planes, planes, stride))
        self.in_planes = planes
        
        # Remaining blocks maintain dimensions
        for _ in range(1, blocks):
            layers.append(LifeResNetBlock(self.in_planes, planes, stride=1))
        
        return nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the network.
        
        Args:
            x: Input tensor of shape [B, C, H, W]
            
        Returns:
            Logits tensor of shape [B, num_classes]
        """
        # Initial convolution
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        # Four stages
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        
        # Classifier
        out = self.avgpool(out)
        out = torch.flatten(out, 1)
        out = self.fc(out)
        
        return out
    
    def build_chain(self, wrapper) -> None:
        """
        Build the dependency graph for cascade synchronization.
        
        This method registers all layer dependencies with the EvolutionaryOptimizer
        wrapper, enabling automatic cascade updates when layers are pruned or grown.
        
        Dependency Structure:
            1. Initial Conv -> BN -> Layer1.Block0.Conv1
            2. Block Internal: Conv1 -> BN -> Conv2
            3. Block Interface: Conv2 -> BN -> NextBlock (or FC)
            4. Adapter Sync: Conv2 is MASTER -> Adapter is SLAVE
        
        Args:
            wrapper: EvolutionaryOptimizer instance with chain_layers, 
                    register_bn, and register_adapter methods
        
        Example:
            >>> model = LifeResNet(num_classes=10)
            >>> optimizer = torch.optim.Adam(model.parameters())
            >>> evo = EvolutionaryOptimizer(optimizer, model)
            >>> model.build_chain(evo)  # Must call before pruning/growth
        """
        # 1. Initial layer
        wrapper.register_bn(self.conv1, self.bn1)
        
        current_master = self.conv1
        
        def trace_layer(layer_container):
            """Recursively trace dependencies through a stage."""
            nonlocal current_master
            
            for block in layer_container:
                # Block structure:
                # x -> [Conv1] -> BN -> ReLU -> [Conv2] -> BN -> (+)
                # |                                              |
                # |----------------[Adapter]---------------------|
                
                # 1. Link Previous Master -> Block.Conv1 (Input Sync)
                wrapper.chain_layers(current_master, block.conv1)
                
                # 2. Link Previous Master -> Block.Adapter.projection (Input Sync)
                wrapper.chain_layers(current_master, block.adapter.projection)
                
                # 3. Block Internal: Conv1 -> BN
                wrapper.register_bn(block.conv1, block.bn1)
                
                # 4. Block Internal: Conv1 -> Conv2 (Input Sync)
                wrapper.chain_layers(block.conv1, block.conv2)
                
                # 5. Block Internal: Conv2 -> BN
                wrapper.register_bn(block.conv2, block.bn2)
                
                # 6. Block Interface: Conv2 -> Adapter (Output Sync / Slave)
                # Conv2 is MASTER, Adapter is SLAVE
                wrapper.register_adapter(block.conv2, block.adapter)
                
                # 7. Update current_master for next block
                # The output dimension is determined by Conv2 (and synced Adapter)
                current_master = block.conv2
        
        # Trace all four stages
        trace_layer(self.layer1)
        trace_layer(self.layer2)
        trace_layer(self.layer3)
        trace_layer(self.layer4)
        
        # Final transition to FC
        # current_master is Conv2 of the very last block
        wrapper.chain_layers(current_master, self.fc)
    
    def get_life_layers(self) -> List[nn.Module]:
        """
        Get all dynamic sparse layers in the network.
        
        Returns:
            List of LifeConv2d and LifeLinear modules
        """
        layers = [self.conv1]
        
        for stage in [self.layer1, self.layer2, self.layer3, self.layer4]:
            for block in stage:
                layers.extend([
                    block.conv1, 
                    block.conv2, 
                    block.adapter.projection
                ])
        
        layers.append(self.fc)
        return layers
    
    def count_parameters(self) -> int:
        """Count total trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def get_architecture_summary(self) -> str:
        """Get a human-readable architecture summary."""
        lines = [
            f"LifeResNet-{self.depth}",
            f"  Base Channels: {self.base_channels}",
            f"  Blocks per Stage: {self._layers_config}",
            f"  Total Parameters: {self.count_parameters():,}",
            "",
            "Layer Details:",
        ]
        
        lines.append(f"  conv1: {self.conv1.in_channels} -> {self.conv1.out_channels}")
        
        for i, stage in enumerate([self.layer1, self.layer2, self.layer3, self.layer4], 1):
            for j, block in enumerate(stage):
                lines.append(
                    f"  layer{i}.{j}: {block.conv1.in_channels} -> "
                    f"{block.internal_channels} -> {block.output_channels}"
                )
        
        lines.append(f"  fc: {self.fc.in_features} -> {self.fc.out_features}")
        
        return "\n".join(lines)


def resnet18(num_classes: int = 10, **kwargs) -> LifeResNet:
    """Construct a LifeResNet-18 model."""
    return LifeResNet(num_classes=num_classes, depth=18, **kwargs)


def resnet34(num_classes: int = 10, **kwargs) -> LifeResNet:
    """Construct a LifeResNet-34 model."""
    return LifeResNet(num_classes=num_classes, depth=34, **kwargs)


__all__ = ['LifeResNet', 'LifeResNetBlock', 'resnet18', 'resnet34']
