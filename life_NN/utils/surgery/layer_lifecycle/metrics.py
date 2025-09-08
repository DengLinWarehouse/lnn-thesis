"""
层级生命指标计算模块

负责计算和维护层级的生命指标，包括活跃度、信息流和结构贡献度。
"""

from typing import Dict, List, Optional
import torch
import torch.nn as nn
import numpy as np

from life_NN.models.layers import LifeLinear, LifeConv2d
from .config import LayerDynamicsConfig


class LayerLifeMetrics:
    """层级生命指标计算器"""
    
    def __init__(self):
        self.activation_history: Dict[int, List[float]] = {}
        self.gradient_history: Dict[int, List[float]] = {}
        self.life_history: Dict[int, List[float]] = {}
        
    def update_layer_metrics(
        self, 
        layer_idx: int, 
        layer: nn.Module,
        activations: Optional[torch.Tensor] = None,
        gradients: Optional[torch.Tensor] = None
    ) -> None:
        """更新层级指标"""
        if layer_idx not in self.activation_history:
            self.activation_history[layer_idx] = []
            self.gradient_history[layer_idx] = []
            self.life_history[layer_idx] = []
        
        # 记录激活统计
        if activations is not None:
            activation_energy = float(torch.mean(torch.abs(activations)).item())
            self.activation_history[layer_idx].append(activation_energy)
            
        # 记录梯度统计
        if gradients is not None:
            gradient_energy = float(torch.mean(torch.abs(gradients)).item())
            self.gradient_history[layer_idx].append(gradient_energy)
            
        # 保持历史记录长度
        max_history = 100
        for history in [self.activation_history, self.gradient_history, self.life_history]:
            if len(history[layer_idx]) > max_history:
                history[layer_idx] = history[layer_idx][-max_history:]
    
    def calculate_layer_activity(self, layer_idx: int, layer: nn.Module) -> float:
        """计算层级活跃度"""
        if isinstance(layer, (LifeLinear, LifeConv2d)):
            if hasattr(layer, 'alive_mask') and hasattr(layer, 'life'):
                alive_count = layer.alive_mask.sum().item()
                total_count = len(layer.alive_mask)
                if total_count > 0:
                    return alive_count / total_count
        return 1.0  # 非生命层默认活跃度为1
    
    def calculate_info_flow(self, layer_idx: int) -> float:
        """计算信息传递效率"""
        if layer_idx not in self.activation_history or layer_idx not in self.gradient_history:
            return 0.5  # 默认值
            
        activation_recent = self.activation_history[layer_idx][-10:] if self.activation_history[layer_idx] else [0.5]
        gradient_recent = self.gradient_history[layer_idx][-10:] if self.gradient_history[layer_idx] else [0.5]
        
        avg_activation = np.mean(activation_recent)
        avg_gradient = np.mean(gradient_recent)
        
        return float(avg_activation * avg_gradient)
    
    def calculate_structure_contribution(self, layer_idx: int, layer: nn.Module) -> float:
        """计算结构贡献度"""
        if isinstance(layer, (LifeLinear, LifeConv2d)) and hasattr(layer, 'life'):
            life_scores = layer.life.detach().cpu().numpy()
            alive_mask = layer.alive_mask.detach().cpu().numpy() if hasattr(layer, 'alive_mask') else np.ones_like(life_scores)
            
            # 只考虑活跃神经元的生命值
            active_life_scores = life_scores[alive_mask]
            if len(active_life_scores) > 0:
                return float(np.mean(active_life_scores))
        return 1.0
    
    def calculate_layer_life(self, layer_idx: int, layer: nn.Module) -> float:
        """计算综合层级生命值"""
        activity = self.calculate_layer_activity(layer_idx, layer)
        info_flow = self.calculate_info_flow(layer_idx)
        structure = self.calculate_structure_contribution(layer_idx, layer)
        
        layer_life = (
            LayerDynamicsConfig.ALPHA_ACTIVITY * activity +
            LayerDynamicsConfig.BETA_INFO_FLOW * info_flow +
            LayerDynamicsConfig.GAMMA_STRUCTURE * structure
        )
        
        # 记录历史
        if layer_idx not in self.life_history:
            self.life_history[layer_idx] = []
        self.life_history[layer_idx].append(layer_life)
        
        return layer_life
