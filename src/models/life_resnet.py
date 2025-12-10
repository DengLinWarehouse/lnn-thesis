import torch
import torch.nn as nn
from typing import List, Dict

from src.core.life_conv import LifeConv2d
from src.core.life_batchnorm import LifeBatchNorm2d
from src.core.life_linear import LifeLinear
from src.models.life_resnet_block import LifeResNetBlock
from src.core.optimizer_wrapper import EvolutionaryOptimizerWrapper

class LifeResNet(nn.Module):
    """
    LifeResNet (Academic v2.1)
    
    Architecture: ResNet-18 / ResNet-34 Variant
    Components: LifeResNetBlock (Mandatory Adapter Mode)
    """
    def __init__(self, num_classes: int = 10, in_channels: int = 3, depth: int = 18, base_channels: int = 64):
        super().__init__()
        
        self.in_planes = base_channels
        
        if depth == 18:
            layers = [2, 2, 2, 2]
        elif depth == 34:
            layers = [3, 4, 6, 3]
        else:
            raise ValueError("Only ResNet18/34 are supported in this demo.")
            
        # Initial Conv
        self.conv1 = LifeConv2d(in_channels, base_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = LifeBatchNorm2d(base_channels)
        self.relu = nn.ReLU(inplace=True)
        
        # Stages
        self.layer1 = self._make_layer(base_channels, layers[0], stride=1)
        self.layer2 = self._make_layer(base_channels * 2, layers[1], stride=2)
        self.layer3 = self._make_layer(base_channels * 4, layers[2], stride=2)
        self.layer4 = self._make_layer(base_channels * 8, layers[3], stride=2)
        
        # Classifier
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = LifeLinear(base_channels * 8, num_classes)
        
    def _make_layer(self, planes: int, blocks: int, stride: int = 1):
        layers = []
        # First block handles stride and dimension change
        layers.append(LifeResNetBlock(self.in_planes, planes, stride))
        self.in_planes = planes
        # Subsequent blocks are identity-ish (same channels)
        for _ in range(1, blocks):
            layers.append(LifeResNetBlock(self.in_planes, planes, stride=1))
            
        return nn.Sequential(*layers)

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        
        out = self.avgpool(out)
        out = torch.flatten(out, 1)
        out = self.fc(out)
        return out

    def build_chain(self, wrapper: EvolutionaryOptimizerWrapper):
        """
        Build dependency graph for ResNet.
        This is complex:
        1. Initial Conv -> BN -> Layer1.Block0.Conv1
        2. Block Internal: Conv1 -> BN -> Conv2
        3. Block Interface: Conv2 -> BN -> (NextBlock.Conv1 OR Output)
        4. Adapter Sync: Block.Conv2 is MASTER -> Block.Adapter is SLAVE
        """
        
        # 1. Initial Layer
        wrapper.register_bn(self.conv1, self.bn1)
        
        current_master = self.conv1
        
        # Helper to traverse blocks
        def trace_layer(layer_container):
            nonlocal current_master
            for block in layer_container:
                # block is LifeResNetBlock
                # Input to block comes from current_master
                
                # Block Structure:
                # x -> [Conv1] -> BN -> ReLU -> [Conv2] -> BN -> (+)
                # |                                              |
                # |----------------[Adapter]---------------------|
                
                # 1. Link Previous Master -> Block.Conv1 (Input Sync)
                wrapper.chain_layers(current_master, block.conv1)
                
                # 2. Link Previous Master -> Block.Adapter (Input Sync)
                # Adapter must accept input from previous layer.
                # Note: Adapter is 1x1 Conv. It can shrink input dim.
                # But Adapter is wrapped in LifeAdapter class.
                # LifeAdapter.projection is the LifeConv2d.
                wrapper.chain_layers(current_master, block.adapter.projection)
                
                # 3. Block Internal: Conv1 -> BN
                wrapper.register_bn(block.conv1, block.bn1)
                
                # 4. Block Internal: Conv1 -> Conv2 (Input Sync)
                wrapper.chain_layers(block.conv1, block.conv2)
                
                # 5. Block Internal: Conv2 -> BN
                wrapper.register_bn(block.conv2, block.bn2)
                
                # 6. Block Interface: Conv2 -> Adapter (Output Sync / Slave)
                # This is the Mandatory Adapter Mode constraint.
                # Conv2 output dim == Adapter output dim.
                wrapper.register_adapter(block.conv2, block.adapter)
                
                # 7. Update current_master
                # The output of the block is the sum. 
                # Effectively, the dimensions are determined by Conv2 (and Adapter).
                # So Conv2 is the master for the NEXT block's input.
                current_master = block.conv2

        trace_layer(self.layer1)
        trace_layer(self.layer2)
        trace_layer(self.layer3)
        trace_layer(self.layer4)
        
        # Final Transition to FC
        # current_master is Conv2 of the very last block
        wrapper.chain_layers(current_master, self.fc)


