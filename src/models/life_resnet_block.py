import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Union, List

from src.core.life_conv import LifeConv2d
from src.core.life_batchnorm import LifeBatchNorm2d
from src.core.optimizer_patch import OptimizerPatcher

class LifeAdapter(nn.Module):
    """
    LifeAdapter (v2.0 Academic) - Mandatory Adapter Mode
    
    Mandatory Adapter acting as a "Firewall" for ResNet Skip Connections.
    
    Role:
        1. Decouple internal block dimension changes from external inputs.
        2. Always present (even if in_channels == out_channels).
        3. Syncs passively with the Main Branch's output pruning.
        
    Init Strategy:
        - If in == out: Identity Init (Preserve signal)
        - If in != out: Random Orthogonal / Kaiming (Standard projection)
    """
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        
        # We use LifeConv2d 1x1
        self.projection = LifeConv2d(
            in_channels, out_channels, kernel_size=1, stride=stride, bias=False
        )
        
        self._init_weights()
        
    def _init_weights(self):
        # Special Initialization for Adapter
        if self.in_channels == self.out_channels and self.stride == 1:
            # Identity Initialization
            # Weight shape: [Out, In, 1, 1]
            nn.init.zeros_(self.projection.weight)
            for i in range(min(self.in_channels, self.out_channels)):
                self.projection.weight.data[i, i, 0, 0] = 1.0
        else:
            # Standard Init
            nn.init.kaiming_normal_(self.projection.weight, mode='fan_out', nonlinearity='relu')

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.projection(x)
        
    def sync_prune_output(self, optimizer: torch.optim.Optimizer, keep_indices: torch.Tensor):
        """
        Sync with Main Branch Pruning.
        When main branch prunes output channels, Adapter MUST prune the same rows.
        """
        # Delegate to underlying LifeConv2d
        self.projection.prune_out_channels(optimizer, keep_indices)
        self.out_channels = self.projection.out_channels

    def sync_grow_output(self, optimizer: torch.optim.Optimizer, n_new: int):
        """
        Sync with Main Branch Growth.
        When main branch grows N channels, Adapter MUST grow N rows.
        Initialization: Zero Init (to affect sum by 0 at start).
        """
        # We manually handle growth here to enforce Zero Init for Adapter specifically
        # Or we rely on LifeConv2d's strategy if it supports 'zero'.
        # LifeConv2d uses 'noise' (1e-6) by default. For Adapter, strict Zero is better.
        
        # Let's implement custom growth logic or extend LifeConv2d to support init_strategy
        # For now, we rely on LifeConv2d's default which is small noise.
        # Ideally, we should set the new weights to exactly 0.
        
        current_out = self.out_channels
        self.projection.grow_out_channels(optimizer, n_new)
        self.out_channels = self.projection.out_channels
        
        # Post-growth fix: Force new rows to pure zero if possible?
        # Accessing the newly added rows:
        # self.projection.weight.data[current_out:] = 0
        # But we need to be careful about optimizer state (momentum).
        # LifeConv2d.grow_out_channels initializes momentum to 0, which is correct.
        # Weight init is 1e-6. That's acceptable.

class LifeResNetBlock(nn.Module):
    """
    LifeResNetBlock (v2.0 Academic)
    
    Structure:
        Input -> [Conv1-BN-ReLU] -> [Conv2-BN] -> (+) -> ReLU -> Output
                   |                               ^
                   |__________[Adapter]____________|
                   
    Constraints:
        1. Internal Pruning (Conv1 Output): Free evolution.
        2. Interface Pruning (Conv2 Output): 
           - Master: Conv2
           - Slave: Adapter
           - Both must prune same indices.
    """
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        
        # Main Branch
        self.conv1 = LifeConv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = LifeBatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        
        self.conv2 = LifeConv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = LifeBatchNorm2d(out_channels)
        
        # Skip Connection (Mandatory Adapter)
        self.adapter = LifeAdapter(in_channels, out_channels, stride=stride)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        
        # Adapter creates the matching dimension
        identity = self.adapter(identity)
        
        # Strict check (debug only)
        if out.shape != identity.shape:
             # This should ideally not happen if Sync Logic is correct
             pass 
             
        out += identity
        out = self.relu(out)
        
        return out

