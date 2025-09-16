# -*- coding: utf-8 -*-
"""
救援层工厂

创建各种救援模式专用层。

作者：DengLinWarehouse
版本：v1.0 - 救援层工厂模块
"""

from typing import Dict, List, Optional, Tuple, Any
import torch
import torch.nn as nn
from life_NN.models.layers.life_linear import LifeLinear
from life_NN.models.layers.life_conv import LifeConv2d


class RescueLayerFactory:
    """救援层工厂"""
    
    def __init__(self):
        """初始化救援层工厂"""
        pass
    
    def create_rescue_attention(self, prev_layer: nn.Module, next_layer: nn.Module) -> nn.Module:
        """创建救援注意力层"""
        # 简化的注意力层实现
        dim = self._get_compatible_dim(prev_layer, next_layer)
        
        class RescueAttention(nn.Module):
            def __init__(self, dim):
                super().__init__()
                self.dim = dim
                self.attention = nn.MultiheadAttention(dim, num_heads=4, batch_first=True)
                self.norm = nn.LayerNorm(dim)
                
            def forward(self, x):
                # 简化的自注意力
                if x.dim() == 2:
                    x = x.unsqueeze(1)  # [B, 1, D]
                    attn_out, _ = self.attention(x, x, x)
                    return self.norm(attn_out.squeeze(1))
                return x
        
        return RescueAttention(dim)
    
    def create_rescue_residual(self, prev_layer: nn.Module, next_layer: nn.Module) -> nn.Module:
        """创建救援残差层"""
        prev_dim = self._get_output_dim(prev_layer)
        next_dim = self._get_input_dim(next_layer)
        
        class RescueResidual(nn.Module):
            def __init__(self, input_dim, output_dim):
                super().__init__()
                self.transform = LifeLinear(
                    in_features=input_dim,
                    out_features=output_dim,
                    bias=True,
                    life_init=3.0,  # 救援层更高的生命值
                    death_threshold=0.05,  # 更低的死亡阈值
                    life_decay=0.0005,
                    name="rescue_residual"
                )
                self.residual_proj = nn.Linear(input_dim, output_dim) if input_dim != output_dim else nn.Identity()
                
            def forward(self, x):
                return self.transform(x) + self.residual_proj(x)
        
        return RescueResidual(prev_dim, next_dim)
    
    def create_universal_rescue_layer(self, prev_layer: nn.Module, next_layer: nn.Module) -> nn.Module:
        """创建通用救援层"""
        prev_dim = self._get_output_dim(prev_layer)
        next_dim = self._get_input_dim(next_layer)
        
        # 如果维度不匹配，使用适配层
        if prev_dim != next_dim:
            return LifeLinear(
                in_features=prev_dim,
                out_features=next_dim,
                bias=True,
                life_init=4.0,  # 通用救援层最高生命值
                death_threshold=0.02,  # 最低死亡阈值
                life_decay=0.0001,  # 最慢衰减
                name="universal_rescue"
            )
        else:
            # 维度匹配时，创建恒等映射增强层
            class UniversalRescue(nn.Module):
                def __init__(self, dim):
                    super().__init__()
                    self.enhance = LifeLinear(dim, dim, bias=True, life_init=4.0, 
                                            death_threshold=0.02, life_decay=0.0001,
                                            name="universal_rescue_enhance")
                    self.gate = nn.Parameter(torch.tensor(0.1))
                    
                def forward(self, x):
                    enhanced = self.enhance(x)
                    gate_val = torch.sigmoid(self.gate)
                    return gate_val * enhanced + (1 - gate_val) * x
            
            return UniversalRescue(prev_dim)
    
    def _get_compatible_dim(self, prev_layer: nn.Module, next_layer: nn.Module) -> int:
        """获取兼容的维度"""
        prev_dim = self._get_output_dim(prev_layer)
        next_dim = self._get_input_dim(next_layer)
        
        if prev_dim and next_dim:
            return min(prev_dim, next_dim)
        elif prev_dim:
            return prev_dim
        elif next_dim:
            return next_dim
        else:
            return 128  # 默认维度
    
    def _get_output_dim(self, layer: nn.Module) -> Optional[int]:
        """获取层的输出维度"""
        if isinstance(layer, (LifeLinear, nn.Linear)):
            return layer.out_features
        elif isinstance(layer, (LifeConv2d, nn.Conv2d)):
            return layer.out_channels
        return None
    
    def _get_input_dim(self, layer: nn.Module) -> Optional[int]:
        """获取层的输入维度"""
        if isinstance(layer, (LifeLinear, nn.Linear)):
            return layer.in_features
        elif isinstance(layer, (LifeConv2d, nn.Conv2d)):
            return layer.in_channels
        return None
