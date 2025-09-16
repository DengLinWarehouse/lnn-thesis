# -*- coding: utf-8 -*-
"""
救援模式控制器

控制救援模式的激活和退出。

作者：DengLinWarehouse
版本：v1.0 - 救援模式控制模块
"""

from typing import Dict, List, Optional, Tuple, Any
import torch
import torch.nn as nn


class RescueModeController:
    """救援模式控制器"""
    
    def __init__(self, config: Optional[Dict] = None):
        """初始化救援模式控制器"""
        self.config = config or {}
        
        # 救援模式阈值配置
        self.rescue_mode_thresholds = {
            'accuracy_threshold': 0.3,      # 准确率低于30%触发救援模式
            'loss_threshold': 2.0,          # 损失高于2.0触发救援模式
            'gradient_norm_threshold': 0.01, # 梯度范数低于0.01触发救援模式
            'stagnation_epochs': 10         # 连续10个epoch无改善触发救援模式
        }
        
        # 更新配置
        self.rescue_mode_thresholds.update(self.config.get('rescue_thresholds', {}))
        
        # 状态跟踪
        self.rescue_mode_active = False
        self.network_state_history = []
        self.rescue_activation_count = 0
        self.rescue_triggers_history = []
    
    def should_activate_rescue_mode(self, health_scores: Dict[str, float],
                                  training_metrics: Dict[str, float]) -> bool:
        """
        判断是否应该激活救援模式
        
        参数:
            health_scores: 健康评估结果
            training_metrics: 训练指标
        
        返回:
            是否激活救援模式
        """
        # 检查各项救援触发条件
        triggers = []
        
        # 1. 准确率过低
        if training_metrics.get('accuracy', 1.0) < self.rescue_mode_thresholds['accuracy_threshold']:
            triggers.append('low_accuracy')
        
        # 2. 损失过高
        if training_metrics.get('loss', 0.0) > self.rescue_mode_thresholds['loss_threshold']:
            triggers.append('high_loss')
        
        # 3. 梯度消失
        if training_metrics.get('gradient_norm', 1.0) < self.rescue_mode_thresholds['gradient_norm_threshold']:
            triggers.append('gradient_vanishing')
        
        # 4. 综合健康度过低
        if health_scores.get('overall_health', 1.0) < 0.3:
            triggers.append('poor_overall_health')
        
        # 5. 训练停滞
        if self._check_training_stagnation():
            triggers.append('training_stagnation')
        
        # 满足任意两个条件即激活救援模式
        should_rescue = len(triggers) >= 2
        
        # 更新救援模式状态
        self._update_rescue_mode_state(should_rescue, triggers)
        
        return should_rescue
    
    def _check_training_stagnation(self) -> bool:
        """检查训练是否停滞"""
        if len(self.network_state_history) < self.rescue_mode_thresholds['stagnation_epochs']:
            return False
        
        recent_accuracies = [
            state.get('accuracy', 0) 
            for state in self.network_state_history[-self.rescue_mode_thresholds['stagnation_epochs']:]
        ]
        
        # 变化小于1%认为停滞
        accuracy_range = max(recent_accuracies) - min(recent_accuracies)
        return accuracy_range < 0.01
    
    def _update_rescue_mode_state(self, should_rescue: bool, triggers: List[str]):
        """更新救援模式状态"""
        if should_rescue and not self.rescue_mode_active:
            print(f"🚨 激活救援模式！触发条件: {', '.join(triggers)}")
            self.rescue_mode_active = True
            self.rescue_activation_count += 1
            self.rescue_triggers_history.append(triggers.copy())
        elif not should_rescue and self.rescue_mode_active:
            print(f"✅ 退出救援模式，网络健康度已恢复")
            self.rescue_mode_active = False
    
    def update_network_state(self, training_metrics: Dict[str, float]):
        """
        更新网络状态历史
        
        参数:
            training_metrics: 训练指标
        """
        self.network_state_history.append(training_metrics.copy())
        
        # 保持历史记录在合理范围内
        max_history_length = self.rescue_mode_thresholds['stagnation_epochs'] * 2
        if len(self.network_state_history) > max_history_length:
            self.network_state_history = self.network_state_history[-max_history_length:]
    
    def get_rescue_mode_status(self) -> Dict[str, Any]:
        """
        获取救援模式状态
        
        返回:
            救援模式状态字典
        """
        return {
            'is_active': self.rescue_mode_active,
            'activation_count': self.rescue_activation_count,
            'recent_triggers': self.rescue_triggers_history[-5:] if self.rescue_triggers_history else [],
            'state_history_length': len(self.network_state_history),
            'thresholds': self.rescue_mode_thresholds.copy()
        }
    
    def reset_rescue_mode(self):
        """重置救援模式状态"""
        self.rescue_mode_active = False
        self.network_state_history.clear()
        self.rescue_activation_count = 0
        self.rescue_triggers_history.clear()
        print("🔄 救援模式状态已重置")
    
    def adjust_rescue_thresholds(self, new_thresholds: Dict[str, float]):
        """
        调整救援模式阈值
        
        参数:
            new_thresholds: 新的阈值配置
        """
        old_thresholds = self.rescue_mode_thresholds.copy()
        self.rescue_mode_thresholds.update(new_thresholds)
        
        print(f"🔧 救援模式阈值已调整:")
        for key, value in new_thresholds.items():
            if key in old_thresholds:
                print(f"   {key}: {old_thresholds[key]} -> {value}")
            else:
                print(f"   {key}: {value} (新增)")
    
    def get_rescue_effectiveness(self) -> Dict[str, float]:
        """
        评估救援模式的有效性
        
        返回:
            救援模式有效性评估
        """
        if self.rescue_activation_count == 0:
            return {'effectiveness': 0.0, 'avg_duration': 0.0}
        
        # 简化的有效性评估
        # 实际应用中可以基于救援前后的性能改善来评估
        effectiveness = min(1.0, 1.0 / self.rescue_activation_count)  # 激活次数越少越好
        
        return {
            'effectiveness': effectiveness,
            'activation_frequency': self.rescue_activation_count / max(len(self.network_state_history), 1),
            'most_common_trigger': self._get_most_common_trigger()
        }
    
    def _get_most_common_trigger(self) -> str:
        """获取最常见的救援触发条件"""
        if not self.rescue_triggers_history:
            return "无"
        
        all_triggers = []
        for triggers in self.rescue_triggers_history:
            all_triggers.extend(triggers)
        
        if not all_triggers:
            return "无"
        
        # 统计最常见的触发条件
        trigger_counts = {}
        for trigger in all_triggers:
            trigger_counts[trigger] = trigger_counts.get(trigger, 0) + 1
        
        most_common = max(trigger_counts.items(), key=lambda x: x[1])
        return most_common[0]
