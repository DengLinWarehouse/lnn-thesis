"""
Lightweight backbones for CIFAR and tabular tasks, plus a small LSTM block.
These are intentionally simple to keep files concise and focused.
"""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
from .life_layers import LifeConv2d, LifeLinear


class CnnSmall(nn.Module):
    """A small CNN for CIFAR (feature dim ~512)."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),  # 16x16
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),  # 8x8
            nn.Conv2d(128, 256, 3, padding=1), nn.ReLU(),
            nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(),
        )
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1)) # Output is (batch_size, 256, 1, 1)
        self.proj = nn.Linear(256, 512) # Projects from 256 to 512

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x) # (batch_size, 256, 8, 8) after the convs
        x = self.global_pool(x) # (batch_size, 256, 1, 1)
        x = x.flatten(1) # (batch_size, 256)
        x = self.proj(x) # (batch_size, 512)
        return x


class TabMLPBackbone(nn.Module):
    """Simple MLP backbone for tabular data; outputs hidden features."""

    def __init__(self, in_features: int, hidden: Tuple[int, int] = (128, 64)) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden[0]), nn.ReLU(),
            nn.Linear(hidden[0], hidden[1]), nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class LstmSmall(nn.Module):
    """Tiny LSTM language model core (exposes hidden for head)."""

    def __init__(self, vocab_size: int, emb: int = 256, hidden: int = 650, num_layers: int = 2) -> None:
        super().__init__()
        self.encoder = nn.Embedding(vocab_size, emb)
        self.lstm = nn.LSTM(emb, hidden, num_layers=num_layers, batch_first=True)
        self.hidden = hidden

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch, seq]
        emb = self.encoder(x)
        out, _ = self.lstm(emb)
        return out  # return all timesteps for language modeling: [batch, seq, hidden]


class LifeCnnBackbone(nn.Module):
    """
    生命卷积神经网络主干，专为CIFAR-100等图像分类任务设计
    
    这个网络使用LifeConv2d层构建，具有以下特点：
    1. 支持动态通道剪枝和再生
    2. 渐进式特征提取：从简单到复杂
    3. 可配置的网络深度和通道数
    4. 自适应池化输出固定维度特征
    
    网络架构：
    - Stage 1: 3->64->64 (32x32 -> 16x16)
    - Stage 2: 64->128->128 (16x16 -> 8x8) 
    - Stage 3: 128->256->256 (8x8 -> 4x4)
    - Stage 4: 256->512->512 (4x4 -> 2x2)
    - Global Pool + Projection: 512 -> output_dim
    """

    def __init__(
        self, 
        output_dim: int = 512,
        life_config: dict = None,
        channels: Tuple[int, int, int, int] = (64, 128, 256, 512),
        use_dropout: bool = True,
        dropout_rate: float = 0.1,
    ) -> None:
        """
        初始化生命卷积主干网络
        
        参数:
            output_dim: 输出特征维度
            life_config: 生命机制配置字典
            channels: 各阶段的通道数配置 (stage1, stage2, stage3, stage4)
            use_dropout: 是否使用dropout
            dropout_rate: dropout比率
        """
        super().__init__()
        
        # 设置默认的生命机制配置
        if life_config is None:
            life_config = {
                'life_init': 1.0,
                'life_decay': 1e-3,
                'death_threshold': 0.1,
                'kill_fraction_max': 0.1,
                'ema_alpha': 0.9,
            }
        
        self.channels = channels
        self.output_dim = output_dim
        
        # Stage 1: 3 -> channels[0] -> channels[0] (32x32 -> 16x16)
        self.stage1 = nn.Sequential(
            LifeConv2d(3, channels[0], kernel_size=3, padding=1, **life_config, name="stage1_conv1"),
            nn.BatchNorm2d(channels[0]),
            nn.ReLU(inplace=True),
            LifeConv2d(channels[0], channels[0], kernel_size=3, padding=1, **life_config, name="stage1_conv2"),
            nn.BatchNorm2d(channels[0]),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 32x32 -> 16x16
        )
        
        # Stage 2: channels[0] -> channels[1] -> channels[1] (16x16 -> 8x8)
        self.stage2 = nn.Sequential(
            LifeConv2d(channels[0], channels[1], kernel_size=3, padding=1, **life_config, name="stage2_conv1"),
            nn.BatchNorm2d(channels[1]),
            nn.ReLU(inplace=True),
            LifeConv2d(channels[1], channels[1], kernel_size=3, padding=1, **life_config, name="stage2_conv2"),
            nn.BatchNorm2d(channels[1]),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 16x16 -> 8x8
        )
        
        # Stage 3: channels[1] -> channels[2] -> channels[2] (8x8 -> 4x4)
        self.stage3 = nn.Sequential(
            LifeConv2d(channels[1], channels[2], kernel_size=3, padding=1, **life_config, name="stage3_conv1"),
            nn.BatchNorm2d(channels[2]),
            nn.ReLU(inplace=True),
            LifeConv2d(channels[2], channels[2], kernel_size=3, padding=1, **life_config, name="stage3_conv2"),
            nn.BatchNorm2d(channels[2]),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 8x8 -> 4x4
        )
        
        # Stage 4: channels[2] -> channels[3] -> channels[3] (4x4 -> 2x2)
        self.stage4 = nn.Sequential(
            LifeConv2d(channels[2], channels[3], kernel_size=3, padding=1, **life_config, name="stage4_conv1"),
            nn.BatchNorm2d(channels[3]),
            nn.ReLU(inplace=True),
            LifeConv2d(channels[3], channels[3], kernel_size=3, padding=1, **life_config, name="stage4_conv2"),
            nn.BatchNorm2d(channels[3]),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 4x4 -> 2x2
        )
        
        # 全局平均池化：将空间维度压缩为1x1
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # 可选的dropout层
        self.dropout = nn.Dropout(dropout_rate) if use_dropout else nn.Identity()
        
        # 投影层：将channels[3]投影到指定的output_dim
        # 这里使用普通Linear层而不是LifeLinear，因为这是最后的特征提取层
        # 主要的动态性体现在卷积层上
        self.projection = nn.Linear(channels[3], output_dim)
        
        # 记录生命层用于统计和手术操作
        self.life_layers = []
        self._collect_life_layers()
        
        # 初始化权重
        self._init_weights()
    
    def _collect_life_layers(self):
        """收集所有的生命层用于统一管理"""
        self.life_layers = []
        for module in self.modules():
            if isinstance(module, LifeConv2d):
                self.life_layers.append(module)
    
    def _init_weights(self):
        """初始化权重"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        参数:
            x: 输入图像张量 [batch_size, 3, 32, 32]
        
        返回:
            特征张量 [batch_size, output_dim]
        """
        # 确保输入是正确的形状
        assert x.dim() == 4 and x.size(1) == 3, f"Expected input shape [B, 3, H, W], got {x.shape}"
        
        # Stage 1: 3 -> 64 -> 64
        x = self.stage1(x)  # [B, 64, 16, 16]
        
        # Stage 2: 64 -> 128 -> 128  
        x = self.stage2(x)  # [B, 128, 8, 8]
        
        # Stage 3: 128 -> 256 -> 256
        x = self.stage3(x)  # [B, 256, 4, 4]
        
        # Stage 4: 256 -> 512 -> 512
        x = self.stage4(x)  # [B, 512, 2, 2]
        
        # 全局平均池化
        x = self.global_pool(x)  # [B, 512, 1, 1]
        x = x.flatten(1)  # [B, 512]
        
        # Dropout和投影
        x = self.dropout(x)
        x = self.projection(x)  # [B, output_dim]
        
        return x
    
    def get_life_stats(self) -> dict:
        """
        获取所有生命层的统计信息
        
        返回:
            包含生命统计信息的字典
        """
        stats = {
            'total_layers': len(self.life_layers),
            'total_channels': 0,
            'alive_channels': 0,
            'dead_channels': 0,
            'avg_life_score': 0.0,
            'layer_stats': []
        }
        
        total_life_sum = 0.0
        for i, layer in enumerate(self.life_layers):
            layer_alive = layer.alive_mask.sum().item()
            layer_total = layer.out_channels
            layer_dead = layer_total - layer_alive
            layer_avg_life = layer.life.mean().item()
            
            layer_stat = {
                'layer_name': layer.name,
                'total_channels': layer_total,
                'alive_channels': layer_alive,
                'dead_channels': layer_dead,
                'alive_ratio': layer_alive / layer_total,
                'avg_life_score': layer_avg_life,
            }
            
            stats['layer_stats'].append(layer_stat)
            stats['total_channels'] += layer_total
            stats['alive_channels'] += layer_alive
            stats['dead_channels'] += layer_dead
            total_life_sum += layer_avg_life * layer_total
        
        if stats['total_channels'] > 0:
            stats['alive_ratio'] = stats['alive_channels'] / stats['total_channels']
            stats['avg_life_score'] = total_life_sum / stats['total_channels']
        
        return stats
    
    def step_all_life(self):
        """更新所有生命层的生命状态"""
        results = []
        for layer in self.life_layers:
            result = layer.step_life()
            results.append(result)
        return results
    
    @property 
    def out_features(self) -> int:
        """返回输出特征维度，兼容现有代码"""
        return self.output_dim


