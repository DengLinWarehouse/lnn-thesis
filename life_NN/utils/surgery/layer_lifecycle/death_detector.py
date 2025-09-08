"""
层级死亡检测器模块

负责检测网络中需要移除的层级。
"""

from typing import Dict, List, Optional
import torch
import torch.nn as nn

from .metrics import LayerLifeMetrics
from .config import LayerDynamicsConfig


class LayerDeathDetector:
    """层级死亡检测器"""
    
    def __init__(self):
        self.metrics = LayerLifeMetrics()
        self.death_candidates: Dict[int, int] = {}  # layer_idx -> consecutive_low_periods
        
    def update_metrics(
        self, 
        layer_idx: int, 
        layer: nn.Module,
        activations: Optional[torch.Tensor] = None,
        gradients: Optional[torch.Tensor] = None
    ) -> None:
        """更新层级指标"""
        self.metrics.update_layer_metrics(layer_idx, layer, activations, gradients)
    
    def check_layer_death_conditions(self, layer_idx: int, layer: nn.Module) -> bool:
        """检查层级死亡条件"""
        # 条件1: 神经元大规模死亡
        activity = self.metrics.calculate_layer_activity(layer_idx, layer)
        if activity >= LayerDynamicsConfig.LAYER_DEATH_NEURON_RATIO:
            # 如果活跃度高于阈值，重置死亡候选计数
            if layer_idx in self.death_candidates:
                del self.death_candidates[layer_idx]
            return False
        
        # 条件2: 层级生命值持续低下
        layer_life = self.metrics.calculate_layer_life(layer_idx, layer)
        if layer_life >= LayerDynamicsConfig.LAYER_DEATH_LIFE_THRESHOLD:
            # 如果生命值高于阈值，重置死亡候选计数
            if layer_idx in self.death_candidates:
                del self.death_candidates[layer_idx]
            return False
        
        # 条件3: 信息流断裂
        info_flow = self.metrics.calculate_info_flow(layer_idx)
        if info_flow >= LayerDynamicsConfig.LAYER_DEATH_ACTIVATION_THRESHOLD:
            return False
        
        # 记录连续低生命值的周期
        if layer_idx not in self.death_candidates:
            self.death_candidates[layer_idx] = 0
        self.death_candidates[layer_idx] += 1
        
        # 条件4: 连续低生命值的周期数达到阈值
        if self.death_candidates[layer_idx] >= LayerDynamicsConfig.LAYER_DEATH_CONSECUTIVE_PERIODS:
            return True
        
        return False
    
    def get_death_candidates(self) -> List[int]:
        """获取死亡候选层"""
        candidates = []
        for layer_idx, periods in self.death_candidates.items():
            if periods >= LayerDynamicsConfig.LAYER_DEATH_CONSECUTIVE_PERIODS:
                candidates.append(layer_idx)
        return candidates
