"""
网络指标收集器(NetworkMetricsCollector)

收集全局网络指标，用于分支进化决策：
- 损失停滞检测
- 主干健康度评估
- 准确率统计
- 训练稳定性分析

作者：DengLinWarehouse
创建日期：2025-10-09
版本：3.0 - 基于生命神经网络技术文档3.0 §7.2.3-B
"""

import torch
from typing import Dict, List, Optional, Any
from collections import deque
import numpy as np


class NetworkMetricsCollector:
    """
    网络指标收集器
    
    功能：
    1. 损失停滞检测
    2. 准确率跟踪
    3. 主干健康度评估
    4. 训练稳定性分析
    
    使用方式：
        >>> collector = NetworkMetricsCollector(window_size=10)
        >>> # 训练循环中
        >>> for epoch in range(epochs):
        ...     for x, y in dataloader:
        ...         output = model(x)
        ...         loss = criterion(output, y)
        ...         acc = compute_accuracy(output, y)
        ...         
        ...         # 更新指标
        ...         collector.update(loss=loss.item(), accuracy=acc)
        ...         
        ...         loss.backward()
        ...         optimizer.step()
        ...     
        ...     # 获取网络指标
        ...     metrics = collector.get_network_metrics()
        ...     print(f"Loss stagnation: {metrics['loss_stagnation']}")
    
    参数：
        window_size (int): 滑动窗口大小
        stagnation_threshold (float): 停滞判定阈值
        stagnation_steps (int): 连续多少步无改善判定为停滞
    """
    
    def __init__(self,
                 window_size: int = 10,
                 stagnation_threshold: float = 1e-4,
                 stagnation_steps: int = 10):
        
        self.window_size = window_size
        self.stagnation_threshold = stagnation_threshold
        self.stagnation_steps = stagnation_steps
        
        # 损失历史
        self.loss_history: deque = deque(maxlen=window_size * 2)
        self.recent_losses: deque = deque(maxlen=stagnation_steps)
        
        # 准确率历史
        self.accuracy_history: deque = deque(maxlen=window_size * 2)
        
        # 统计信息
        self.total_updates = 0
        self.best_loss = float('inf')
        self.best_accuracy = 0.0
        self.steps_since_improvement = 0
        
        # 主干健康度历史（需要外部提供）
        self.mainnet_health_history: deque = deque(maxlen=window_size)
    
    def update(self, 
               loss: Optional[float] = None,
               accuracy: Optional[float] = None,
               mainnet_health: Optional[float] = None) -> None:
        """
        更新网络指标
        
        参数：
            loss (Optional[float]): 当前损失值
            accuracy (Optional[float]): 当前准确率
            mainnet_health (Optional[float]): 主干健康度
        """
        self.total_updates += 1
        
        # 更新损失
        if loss is not None:
            self.loss_history.append(loss)
            self.recent_losses.append(loss)
            
            # 更新最佳损失
            if loss < self.best_loss:
                self.best_loss = loss
                self.steps_since_improvement = 0
            else:
                self.steps_since_improvement += 1
        
        # 更新准确率
        if accuracy is not None:
            self.accuracy_history.append(accuracy)
            
            # 更新最佳准确率
            if accuracy > self.best_accuracy:
                self.best_accuracy = accuracy
        
        # 更新主干健康度
        if mainnet_health is not None:
            self.mainnet_health_history.append(mainnet_health)
    
    def get_network_metrics(self) -> Dict[str, Any]:
        """
        获取网络指标
        
        返回：
            Dict包含：
            - loss_stagnation (bool): 是否损失停滞
            - recent_losses (List[float]): 最近的损失值
            - loss_mean (float): 平均损失
            - loss_std (float): 损失标准差
            - accuracy_mean (float): 平均准确率
            - accuracy_trend (str): 准确率趋势 ('improving' | 'stable' | 'declining')
            - mainnet_health (float): 主干健康度
            - steps_since_improvement (int): 距上次改善的步数
        """
        # 损失停滞检测
        loss_stagnation = self._detect_loss_stagnation()
        
        # 损失统计
        loss_mean = np.mean(list(self.loss_history)) if len(self.loss_history) > 0 else 0.0
        loss_std = np.std(list(self.loss_history)) if len(self.loss_history) > 1 else 0.0
        
        # 准确率统计
        accuracy_mean = np.mean(list(self.accuracy_history)) if len(self.accuracy_history) > 0 else 0.0
        accuracy_trend = self._analyze_accuracy_trend()
        
        # 主干健康度
        mainnet_health = self._estimate_mainnet_health()
        
        return {
            'loss_stagnation': loss_stagnation,
            'recent_losses': list(self.recent_losses),
            'loss_mean': float(loss_mean),
            'loss_std': float(loss_std),
            'accuracy_mean': float(accuracy_mean),
            'accuracy_trend': accuracy_trend,
            'mainnet_health': mainnet_health,
            'steps_since_improvement': self.steps_since_improvement,
            'best_loss': self.best_loss,
            'best_accuracy': self.best_accuracy
        }
    
    def _detect_loss_stagnation(self) -> bool:
        """
        检测损失是否停滞
        
        判定标准：
        - 连续N步（stagnation_steps）损失变化 < threshold
        
        返回：
            bool: 是否停滞
        """
        if len(self.recent_losses) < self.stagnation_steps:
            return False
        
        losses = list(self.recent_losses)
        
        # 计算连续损失变化
        max_change = 0.0
        for i in range(1, len(losses)):
            change = abs(losses[i] - losses[i-1]) / (abs(losses[i-1]) + 1e-8)
            max_change = max(max_change, change)
        
        # 如果最大变化小于阈值，判定为停滞
        return max_change < self.stagnation_threshold
    
    def _analyze_accuracy_trend(self) -> str:
        """
        分析准确率趋势
        
        使用线性回归斜率判断：
        - 正斜率 > threshold: 'improving'
        - 负斜率 < -threshold: 'declining'
        - 其他: 'stable'
        
        返回：
            str: 趋势类型
        """
        if len(self.accuracy_history) < 3:
            return 'stable'
        
        accuracies = np.array(list(self.accuracy_history))
        x = np.arange(len(accuracies))
        
        # 简单线性拟合
        try:
            slope = np.polyfit(x, accuracies, 1)[0]
            
            if slope > 0.001:  # 显著改善
                return 'improving'
            elif slope < -0.001:  # 显著下降
                return 'declining'
            else:
                return 'stable'
        except:
            return 'stable'
    
    def _estimate_mainnet_health(self) -> float:
        """
        估计主干健康度
        
        综合指标：
        - 损失趋势（30%）
        - 准确率趋势（30%）
        - 梯度健康（20%，如果有）
        - 稳定性（20%）
        
        返回：
            float: 健康度 [0, 1]
        """
        health_components = []
        weights = []
        
        # 1. 损失趋势（损失下降为健康）
        if len(self.loss_history) >= 2:
            recent_loss = list(self.loss_history)[-self.window_size:]
            if len(recent_loss) >= 2:
                loss_trend = (recent_loss[0] - recent_loss[-1]) / (recent_loss[0] + 1e-8)
                loss_health = min(1.0, max(0.0, loss_trend))
                health_components.append(loss_health)
                weights.append(0.3)
        
        # 2. 准确率趋势（准确率上升为健康）
        if len(self.accuracy_history) >= 2:
            acc_trend = self._analyze_accuracy_trend()
            if acc_trend == 'improving':
                acc_health = 0.8
            elif acc_trend == 'stable':
                acc_health = 0.5
            else:  # declining
                acc_health = 0.2
            
            health_components.append(acc_health)
            weights.append(0.3)
        
        # 3. 外部提供的主干健康度
        if len(self.mainnet_health_history) > 0:
            external_health = np.mean(list(self.mainnet_health_history))
            health_components.append(external_health)
            weights.append(0.2)
        
        # 4. 训练稳定性（损失波动小为健康）
        if len(self.loss_history) > 1:
            loss_std = np.std(list(self.loss_history)[-self.window_size:])
            loss_mean = np.mean(list(self.loss_history)[-self.window_size:])
            cv = loss_std / (loss_mean + 1e-8)  # 变异系数
            stability_health = max(0.0, 1.0 - min(1.0, cv))
            health_components.append(stability_health)
            weights.append(0.2)
        
        # 加权平均
        if len(health_components) == 0:
            return 0.5  # 默认中等健康
        
        total_weight = sum(weights)
        if total_weight == 0:
            return 0.5
        
        normalized_weights = [w / total_weight for w in weights]
        health = sum(h * w for h, w in zip(health_components, normalized_weights))
        
        return float(health)
    
    def reset(self) -> None:
        """重置所有统计数据"""
        self.loss_history.clear()
        self.recent_losses.clear()
        self.accuracy_history.clear()
        self.mainnet_health_history.clear()
        
        self.total_updates = 0
        self.best_loss = float('inf')
        self.best_accuracy = 0.0
        self.steps_since_improvement = 0
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        获取统计信息摘要
        
        返回：
            Dict: 统计摘要
        """
        return {
            'total_updates': self.total_updates,
            'best_loss': self.best_loss,
            'best_accuracy': self.best_accuracy,
            'steps_since_improvement': self.steps_since_improvement,
            'loss_history_size': len(self.loss_history),
            'accuracy_history_size': len(self.accuracy_history)
        }


__all__ = ['NetworkMetricsCollector']

