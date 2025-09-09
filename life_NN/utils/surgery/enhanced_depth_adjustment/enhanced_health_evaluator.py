"""
增强的层级健康评估器

实现多维度的层级健康评估机制，替代简单的单一指标评估。
评估维度包括：神经元活跃度、信息传递效率、结构贡献度、训练稳定性、泛化贡献。

作者：DengLinWarehouse
"""

from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import math
import numpy as np

from life_NN.models.layers import LifeLinear, LifeConv2d


class EnhancedLayerHealthEvaluator:
    """增强的层级健康评估器"""
    
    def __init__(self, 
                 activity_weight: float = 0.3,      # 神经元活跃度权重
                 info_flow_weight: float = 0.3,     # 信息传递效率权重
                 gradient_weight: float = 0.2,      # 梯度健康权重
                 stability_weight: float = 0.1,     # 训练稳定性权重
                 generalization_weight: float = 0.1 # 泛化贡献权重
                 ):
        """
        初始化增强的层级健康评估器
        
        参数:
            activity_weight: 神经元活跃度评估权重
            info_flow_weight: 信息传递效率评估权重
            gradient_weight: 梯度健康评估权重
            stability_weight: 训练稳定性评估权重
            generalization_weight: 泛化贡献评估权重
        """
        self.weights = {
            'activity_health': activity_weight,
            'info_flow_health': info_flow_weight,
            'gradient_health': gradient_weight,
            'stability_health': stability_weight,
            'generalization_health': generalization_weight
        }
        
        # 历史数据缓存，用于稳定性和泛化性评估
        self.layer_history = {}  # 层级历史数据
        self.performance_history = []  # 性能历史数据
        self.max_history_length = 50  # 最大历史记录长度
    
    def evaluate_layer_health(self, 
                              layer_idx: int, 
                              layer: nn.Module,
                              current_performance: Optional[Dict[str, float]] = None) -> Dict[str, float]:
        """
        多维度层级健康评估
        
        参数:
            layer_idx: 层索引
            layer: 神经网络层
            current_performance: 当前性能指标字典
        
        返回:
            包含各维度健康分数的字典
        """
        metrics = {}
        
        # 1. 神经元活跃度评估
        activity_health = self._evaluate_activity_health(layer)
        if activity_health is not None:
            metrics['activity_health'] = activity_health
        
        # 2. 信息传递效率评估
        info_flow_health = self._evaluate_info_flow_health(layer)
        if info_flow_health is not None:
            metrics['info_flow_health'] = info_flow_health
        
        # 3. 梯度健康评估
        gradient_health = self._evaluate_gradient_health(layer)
        if gradient_health is not None:
            metrics['gradient_health'] = gradient_health
        
        # 4. 训练稳定性评估
        stability_health = self._evaluate_stability_health(layer_idx, layer)
        if stability_health is not None:
            metrics['stability_health'] = stability_health
        
        # 5. 泛化贡献评估
        generalization_health = self._evaluate_generalization_health(
            layer_idx, current_performance
        )
        if generalization_health is not None:
            metrics['generalization_health'] = generalization_health
        
        # 6. 计算综合健康分数
        overall_health = self._calculate_overall_health(metrics)
        metrics['overall_health'] = overall_health
        
        # 7. 更新历史数据
        self._update_layer_history(layer_idx, metrics)
        
        return metrics
    
    def _evaluate_activity_health(self, layer: nn.Module) -> Optional[float]:
        """评估神经元活跃度健康"""
        if not hasattr(layer, 'alive_mask') or not hasattr(layer, 'life'):
            return None
        
        try:
            # 存活神经元比例
            alive_ratio = layer.alive_mask.float().mean().item()
            
            # 生命值统计
            life_mean = layer.life.mean().item()
            # 修复：防止生命值标准差为nan
            life_std_tensor = layer.life.std()
            life_std = 0.0 if torch.isnan(life_std_tensor) else life_std_tensor.item()
            
            # 活跃度健康分数：平衡存活比例和生命值分布
            # 高存活率且生命值分布均匀表示健康
            life_cv = life_std / (life_mean + 1e-6)  # 变异系数
            activity_health = alive_ratio * (1.0 - min(life_cv, 1.0))
            
            return max(0.0, min(1.0, activity_health))
            
        except Exception:
            return 0.5  # 默认中等健康水平
    
    def _evaluate_info_flow_health(self, layer: nn.Module) -> Optional[float]:
        """评估信息传递效率健康"""
        if not hasattr(layer, 'ema_importance'):
            return None
        
        try:
            importance = layer.ema_importance
            if importance.numel() == 0:
                return 0.0
            
            importance_mean = importance.mean().item()
            # 修复：防止重要性标准差为nan
            importance_std_tensor = importance.std()
            importance_std = 0.0 if torch.isnan(importance_std_tensor) else importance_std_tensor.item()
            
            # 信息流健康分数：重要性均值高且分布有差异性表示健康
            # 过于均匀的重要性分布可能表示信息传递效率低
            info_flow_health = importance_mean * (
                1.0 + min(importance_std / (importance_mean + 1e-6), 1.0)
            )
            
            return max(0.0, min(1.0, info_flow_health))
            
        except Exception:
            return 0.5
    
    def _evaluate_gradient_health(self, layer: nn.Module) -> Optional[float]:
        """评估梯度健康"""
        if not hasattr(layer, 'weight') or layer.weight.grad is None:
            return None
        
        try:
            grad_norm = torch.norm(layer.weight.grad).item()
            
            # 梯度健康分数：避免梯度消失和爆炸
            # 理想的梯度范数应该在 [1e-4, 1e2] 范围内
            if grad_norm < 1e-8:
                gradient_health = 0.0  # 梯度消失
            elif grad_norm > 1e3:
                gradient_health = 0.0  # 梯度爆炸
            else:
                # 使用对数尺度评估
                log_grad = math.log10(grad_norm + 1e-10)
                # 理想范围是 [-4, 2]，映射到 [0, 1]
                gradient_health = 1.0 - abs(log_grad + 1) / 3.0
                gradient_health = max(0.0, min(1.0, gradient_health))
            
            return gradient_health
            
        except Exception:
            return 0.5
    
    def _evaluate_stability_health(self, layer_idx: int, layer: nn.Module) -> Optional[float]:
        """评估训练稳定性健康"""
        if layer_idx not in self.layer_history:
            return 0.5  # 新层，默认中等健康
        
        try:
            history = self.layer_history[layer_idx]
            if len(history) < 3:
                return 0.5
            
            # 计算最近几次评估的方差，方差小表示稳定
            recent_scores = [h.get('overall_health', 0.5) for h in history[-5:]]
            stability_variance = np.var(recent_scores)
            
            # 稳定性健康分数：方差越小越健康
            stability_health = 1.0 - min(stability_variance * 10, 1.0)
            
            return max(0.0, min(1.0, stability_health))
            
        except Exception:
            return 0.5
    
    def _evaluate_generalization_health(self, 
                                       layer_idx: int,
                                       current_performance: Optional[Dict[str, float]]) -> Optional[float]:
        """评估泛化贡献健康"""
        if current_performance is None:
            return None
        
        try:
            # 更新性能历史
            self.performance_history.append(current_performance)
            if len(self.performance_history) > self.max_history_length:
                self.performance_history = self.performance_history[-self.max_history_length:]
            
            if len(self.performance_history) < 3:
                return 0.5
            
            # 计算训练和验证性能的趋势
            train_accs = [p.get('train_accuracy', 0.0) for p in self.performance_history[-10:]]
            val_accs = [p.get('val_accuracy', 0.0) for p in self.performance_history[-10:]]
            
            if len(train_accs) < 3 or len(val_accs) < 3:
                return 0.5
            
            # 计算泛化间隙的变化趋势
            gaps = [t - v for t, v in zip(train_accs, val_accs)]
            gap_trend = np.polyfit(range(len(gaps)), gaps, 1)[0]
            
            # 泛化健康分数：间隙增长趋势越小越健康
            generalization_health = 1.0 - min(abs(gap_trend) * 10, 1.0)
            
            return max(0.0, min(1.0, generalization_health))
            
        except Exception:
            return 0.5
    
    def _calculate_overall_health(self, metrics: Dict[str, float]) -> float:
        """计算综合健康分数"""
        total_weight = 0.0
        weighted_score = 0.0
        
        for metric_name, weight in self.weights.items():
            if metric_name in metrics:
                weighted_score += metrics[metric_name] * weight
                total_weight += weight
        
        if total_weight == 0:
            return 0.5  # 默认中等健康
        
        overall_health = weighted_score / total_weight
        return max(0.0, min(1.0, overall_health))
    
    def _update_layer_history(self, layer_idx: int, metrics: Dict[str, float]) -> None:
        """更新层级历史数据"""
        if layer_idx not in self.layer_history:
            self.layer_history[layer_idx] = []
        
        self.layer_history[layer_idx].append(metrics.copy())
        
        # 保持历史长度
        if len(self.layer_history[layer_idx]) > self.max_history_length:
            self.layer_history[layer_idx] = self.layer_history[layer_idx][-self.max_history_length:]
    
    def get_layer_health_trend(self, layer_idx: int, metric_name: str = 'overall_health') -> Optional[float]:
        """
        获取层级健康趋势
        
        参数:
            layer_idx: 层索引
            metric_name: 指标名称
        
        返回:
            趋势值（正值表示改善，负值表示恶化）
        """
        if layer_idx not in self.layer_history:
            return None
        
        history = self.layer_history[layer_idx]
        if len(history) < 3:
            return None
        
        try:
            values = [h.get(metric_name, 0.5) for h in history[-10:]]
            if len(values) < 3:
                return None
            
            # 使用线性拟合计算趋势
            trend = np.polyfit(range(len(values)), values, 1)[0]
            return trend
            
        except Exception:
            return None
    
    def reset_history(self) -> None:
        """重置历史数据"""
        self.layer_history.clear()
        self.performance_history.clear()
