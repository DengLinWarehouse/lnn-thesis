# -*- coding: utf-8 -*-
"""
自适应层实现

根据数据特征动态调整行为的智能层。

作者：DengLinWarehouse
版本：v1.0 - 自适应层模块
"""

from typing import Dict, List, Optional, Tuple, Any
import torch
import torch.nn as nn
from life_NN.models.layers import LifeLinear, LifeConv2d
from .adaptive_activation import AdaptiveActivation, Swish, Mish
from .attention_layer import SimpleSelfAttention


class AdaptiveLayer(nn.Module):
    """自适应层 - 根据数据特征动态调整行为"""
    
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        layer_type: str = "enhanced_linear",
        activation: str = "adaptive",
        use_residual: bool = True,
        use_attention: bool = False,
        life_config: Optional[Dict[str, Any]] = None
    ):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.layer_type = layer_type
        self.use_residual = use_residual
        self.use_attention = use_attention
        
        # 默认生命配置
        if life_config is None:
            life_config = {
                'life_init': 3.0,  # 新层较高的初始生命值
                'life_min': 0.0,
                'life_max': 10.0,
                'life_decay': 0.0005,  # 较慢的衰减
                'death_threshold': 0.15,  # 较低的死亡阈值
                'kill_fraction_max': 0.05  # 较低的杀死比例
            }
        
        # 核心层
        if layer_type == "enhanced_linear":
            self.core_layer = LifeLinear(
                in_features=input_dim,
                out_features=output_dim,
                bias=True,
                **life_config,
                name="adaptive_enhanced_linear"
            )
        elif layer_type == "residual_linear":
            # 残差连接的线性层
            hidden_dim = max(input_dim, output_dim)
            self.core_layer = LifeLinear(
                in_features=input_dim,
                out_features=hidden_dim,
                bias=True,
                **life_config,
                name="adaptive_residual_linear"
            )
            self.projection = LifeLinear(
                in_features=hidden_dim,
                out_features=output_dim,
                bias=True,
                **life_config,
                name="adaptive_projection"
            ) if hidden_dim != output_dim else nn.Identity()
        else:
            # 默认使用增强线性层
            self.core_layer = LifeLinear(
                in_features=input_dim,
                out_features=output_dim,
                bias=True,
                **life_config,
                name="adaptive_default"
            )
        
        # 激活函数
        self.activation = self._create_adaptive_activation(activation)
        
        # 残差连接（如果启用且维度匹配）
        self.residual_connection = None
        if use_residual and input_dim == output_dim:
            self.residual_connection = nn.Identity()
        elif use_residual and input_dim != output_dim:
            self.residual_connection = nn.Linear(input_dim, output_dim, bias=False)
            nn.init.kaiming_normal_(self.residual_connection.weight, nonlinearity="linear")
            self.residual_connection.weight.data *= 0.1  # 小初始化
        
        # 注意力机制（如果启用）
        self.attention = None
        if use_attention:
            self.attention = SimpleSelfAttention(output_dim)
        
        # 层归一化
        self.layer_norm = nn.LayerNorm(output_dim)
        
        # 自适应门控（控制新层的贡献程度）
        self.gate = nn.Parameter(torch.tensor(0.1))  # 初始贡献度较小
        
    def _create_adaptive_activation(self, activation: str) -> nn.Module:
        """创建自适应激活函数"""
        if activation == "adaptive":
            return AdaptiveActivation()
        elif activation == "gelu":
            return nn.GELU()
        elif activation == "relu":
            return nn.ReLU()
        elif activation == "swish":
            return Swish()
        elif activation == "mish":
            return Mish()
        else:
            return nn.ReLU()  # 默认
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 保存输入用于残差连接
        identity = x
        
        # 核心变换
        if self.layer_type == "residual_linear":
            out = self.core_layer(x)
            out = self.activation(out)
            out = self.projection(out)
        else:
            out = self.core_layer(x)
            out = self.activation(out)
        
        # 注意力机制
        if self.attention is not None:
            out = self.attention(out)
        
        # 层归一化
        out = self.layer_norm(out)
        
        # 残差连接
        if self.residual_connection is not None:
            residual = self.residual_connection(identity)
            out = out + residual
        
        # 自适应门控：控制新层的影响程度
        gate_value = torch.sigmoid(self.gate)
        if self.residual_connection is not None:
            # 如果有残差连接，在新层输出和恒等映射之间加权
            identity_transformed = self.residual_connection(identity) if not isinstance(self.residual_connection, nn.Identity) else identity
            out = gate_value * out + (1 - gate_value) * identity_transformed
        
        return out
    
    def grow_influence(self, amount: float = 0.01):
        """逐步增加新层的影响力"""
        with torch.no_grad():
            self.gate.data = torch.clamp(self.gate.data + amount, 0.0, 1.0)
    
    def get_influence(self) -> float:
        """获取当前影响力"""
        return torch.sigmoid(self.gate).item()
    
    def get_layer_info(self) -> Dict[str, Any]:
        """获取层信息"""
        return {
            'input_dim': self.input_dim,
            'output_dim': self.output_dim,
            'layer_type': self.layer_type,
            'use_residual': self.use_residual,
            'use_attention': self.use_attention,
            'current_influence': self.get_influence(),
            'activation_type': type(self.activation).__name__
        }
