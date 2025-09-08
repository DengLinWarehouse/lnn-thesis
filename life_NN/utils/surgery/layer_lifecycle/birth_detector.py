"""
层级诞生检测器模块

负责检测网络中需要插入新层级的位置和时机。
"""

from typing import Dict, List, Tuple
import torch
import torch.nn as nn
import numpy as np

from life_NN.models.layers import LifeLinear, LifeConv2d, LifeSequential
from .config import LayerDynamicsConfig


class LayerBirthDetector:
    """层级生长检测器"""
    
    def __init__(self):
        self.performance_history: List[Dict[str, float]] = []
        self.gradient_anomalies: Dict[int, int] = {}  # layer_idx -> anomaly_count
        self.unsuitable_position_warned: set = set()  # 记录已经警告过的层位置
        
    def update_performance_metrics(
        self, 
        train_loss: float, 
        val_loss: float,
        metrics: Dict[str, float]
    ) -> None:
        """更新性能指标"""
        performance = {
            'train_loss': train_loss,
            'val_loss': val_loss,
            **metrics
        }
        self.performance_history.append(performance)
        
        # 保持历史记录长度
        if len(self.performance_history) > 100:
            self.performance_history = self.performance_history[-100:]
    
    def check_overfit_signal(self) -> bool:
        """检查过拟合信号"""
        if len(self.performance_history) < LayerDynamicsConfig.LAYER_BIRTH_OVERFIT_SIGNAL + 1:
            return False
        
        recent_history = self.performance_history[-LayerDynamicsConfig.LAYER_BIRTH_OVERFIT_SIGNAL:]
        
        # 检查训练损失下降但验证损失上升的模式
        train_losses = [h['train_loss'] for h in recent_history]
        val_losses = [h['val_loss'] for h in recent_history]
        
        # 训练损失趋势（期望下降）
        train_trend = np.polyfit(range(len(train_losses)), train_losses, 1)[0]
        # 验证损失趋势（过拟合时上升）
        val_trend = np.polyfit(range(len(val_losses)), val_losses, 1)[0]
        
        # 过拟合信号：训练损失下降且验证损失上升
        return train_trend < -0.001 and val_trend > 0.001
    
    def check_gradient_anomalies(self, network: LifeSequential) -> List[int]:
        """检查梯度异常，只在合适的位置（如全连接层之间）检测"""
        anomaly_layers = []
        
        for i, layer in enumerate(network.layers):
            if isinstance(layer, (LifeLinear, LifeConv2d)) and hasattr(layer, 'weight'):
                if layer.weight.grad is not None:
                    grad_norm = torch.norm(layer.weight.grad).item()
                    
                    # 检查梯度爆炸或消失
                    if grad_norm > 10.0 or grad_norm < LayerDynamicsConfig.LAYER_BIRTH_GRADIENT_ANOMALY:
                        if i not in self.gradient_anomalies:
                            self.gradient_anomalies[i] = 0
                        self.gradient_anomalies[i] += 1
                        
                        if self.gradient_anomalies[i] >= 3:  # 连续3次异常
                            # 检查是否适合在此位置插入新层
                            if self._is_suitable_insertion_position(network, i):
                                anomaly_layers.append(i)
                            else:
                                # 只在第一次时显示警告
                                if i not in self.unsuitable_position_warned:
                                    print(f"Layer {i} 梯度异常但位置不适合插入新层，跳过")
                                    self.unsuitable_position_warned.add(i)
                    else:
                        # 重置异常计数
                        if i in self.gradient_anomalies:
                            self.gradient_anomalies[i] = 0
        
        return anomaly_layers
    
    def reset_warning_flags(self) -> None:
        """重置警告标志，当网络结构改变时使用"""
        self.unsuitable_position_warned.clear()
    
    def _is_suitable_insertion_position(self, network: LifeSequential, layer_idx: int) -> bool:
        """检查是否适合在指定位置插入新层"""
        if layer_idx >= len(network.layers) - 1:
            return False  # 不在最后一层之后插入
        
        current_layer = network.layers[layer_idx]
        next_layer = network.layers[layer_idx + 1]
        
        # 只允许在两个全连接层之间插入
        
        if isinstance(current_layer, LifeLinear) and isinstance(next_layer, LifeLinear):
            return True
        
        # 可以在卷积层之间插入，但要确保它们通道数匹配
        if isinstance(current_layer, LifeConv2d) and isinstance(next_layer, LifeConv2d):
            if current_layer.out_channels == next_layer.in_channels:
                return True
        
        return False
    
    def check_capacity_saturation(self, network: LifeSequential) -> List[int]:
        """检查容量饱和"""
        saturated_layers = []
        
        for i, layer in enumerate(network.layers):
            if isinstance(layer, (LifeLinear, LifeConv2d)):
                if hasattr(layer, 'ema_importance'):
                    importance_scores = layer.ema_importance.detach().cpu().numpy()
                    
                    # 检查重要性分数是否接近饱和
                    mean_importance = np.mean(importance_scores)
                    std_importance = np.std(importance_scores)
                    
                    # 如果重要性分数的标准差很小且均值很高，说明接近饱和
                    if (mean_importance > LayerDynamicsConfig.LAYER_BIRTH_CAPACITY_THRESHOLD and 
                        std_importance < 0.1):
                        saturated_layers.append(i)
        
        return saturated_layers
    
    def should_insert_layer(self, network: LifeSequential) -> Tuple[bool, List[int]]:
        """判断是否应该插入新层"""
        insertion_reasons = []
        
        # 检查过拟合信号
        if self.check_overfit_signal():
            insertion_reasons.append("overfit_signal")
        
        # 检查梯度异常
        gradient_anomaly_layers = self.check_gradient_anomalies(network)
        if gradient_anomaly_layers:
            insertion_reasons.extend([f"gradient_anomaly_layer_{i}" for i in gradient_anomaly_layers])
        
        # 检查容量饱和
        saturated_layers = self.check_capacity_saturation(network)
        if saturated_layers:
            insertion_reasons.extend([f"capacity_saturation_layer_{i}" for i in saturated_layers])
        
        # 如果有任何插入理由，返回True
        should_insert = len(insertion_reasons) > 0
        
        return should_insert, insertion_reasons
