"""
渐进式深度调整策略

实现从保守到激进的渐进式深度调整机制。
根据训练状态动态调整策略参数，平衡稳定性和灵活性。

作者：DengLinWarehouse
"""

from typing import Dict, List, Optional, Any
import numpy as np
from enum import Enum


class AdjustmentPhase(Enum):
    """调整阶段枚举"""
    CONSERVATIVE = "conservative"  # 保守阶段
    BALANCED = "balanced"         # 平衡阶段  
    AGGRESSIVE = "aggressive"     # 激进阶段


class ProgressiveDepthAdjustment:
    """渐进式深度调整策略"""
    
    def __init__(self, 
                 network,
                 initial_phase: AdjustmentPhase = AdjustmentPhase.CONSERVATIVE,
                 enable_auto_progression: bool = True):
        """
        初始化渐进式深度调整策略
        
        参数:
            network: 神经网络
            initial_phase: 初始调整阶段
            enable_auto_progression: 是否启用自动阶段升级
        """
        self.network = network
        self.adjustment_phase = initial_phase
        self.enable_auto_progression = enable_auto_progression
        
        # 阶段转换条件配置
        self.phase_transition_criteria = {
            'conservative_to_balanced': {
                'min_training_steps': 1000,        # 最少训练步数
                'stability_threshold': 0.95,       # 训练稳定性阈值
                'performance_improvement': 0.02,   # 性能提升阈值
                'consistency_periods': 5           # 一致性周期数
            },
            'balanced_to_aggressive': {
                'min_training_steps': 2000,
                'stability_threshold': 0.90,
                'performance_improvement': 0.01,
                'consistency_periods': 3
            }
        }
        
        # 历史数据记录
        self.performance_history = []     # 性能历史
        self.stability_metrics = []       # 稳定性指标
        self.phase_change_history = []    # 阶段变化历史
        
        # 统计信息
        self.phase_start_step = 0          # 当前阶段开始步数
        self.total_adjustments = 0         # 总调整次数
        self.successful_adjustments = 0    # 成功调整次数
        
        print(f"🔧 渐进式深度调整策略初始化完成，当前阶段: {self.adjustment_phase.value}")
    
    def update_training_state(self, 
                             current_step: int,
                             current_performance: float,
                             training_stability: float,
                             additional_metrics: Optional[Dict[str, float]] = None) -> bool:
        """
        更新训练状态并检查是否需要阶段升级
        
        参数:
            current_step: 当前训练步数
            current_performance: 当前性能指标（如准确率）
            training_stability: 训练稳定性指标（0-1之间）
            additional_metrics: 额外的指标字典
        
        返回:
            是否发生了阶段转换
        """
        # 记录历史数据
        self.performance_history.append({
            'step': current_step,
            'performance': current_performance,
            'stability': training_stability,
            'metrics': additional_metrics or {}
        })
        
        self.stability_metrics.append(training_stability)
        
        # 保持历史长度
        if len(self.performance_history) > 100:
            self.performance_history = self.performance_history[-100:]
        if len(self.stability_metrics) > 100:
            self.stability_metrics = self.stability_metrics[-100:]
        
        # 检查是否需要阶段升级
        if self.enable_auto_progression:
            return self._check_phase_transition(current_step)
        
        return False
    
    def _check_phase_transition(self, current_step: int) -> bool:
        """检查是否满足阶段转换条件"""
        if self.adjustment_phase == AdjustmentPhase.CONSERVATIVE:
            return self._check_conservative_to_balanced(current_step)
        elif self.adjustment_phase == AdjustmentPhase.BALANCED:
            return self._check_balanced_to_aggressive(current_step)
        
        return False
    
    def _check_conservative_to_balanced(self, current_step: int) -> bool:
        """检查从保守阶段转向平衡阶段的条件"""
        criteria = self.phase_transition_criteria['conservative_to_balanced']
        
        # 检查最少训练步数
        if current_step - self.phase_start_step < criteria['min_training_steps']:
            return False
        
        # 检查训练稳定性
        if len(self.stability_metrics) < criteria['consistency_periods']:
            return False
        
        recent_stability = np.mean(self.stability_metrics[-criteria['consistency_periods']:])
        if recent_stability < criteria['stability_threshold']:
            return False
        
        # 检查性能提升
        if not self._check_performance_improvement(criteria['performance_improvement']):
            return False
        
        # 满足所有条件，执行阶段转换
        return self._execute_phase_transition(AdjustmentPhase.BALANCED, current_step)
    
    def _check_balanced_to_aggressive(self, current_step: int) -> bool:
        """检查从平衡阶段转向激进阶段的条件"""
        criteria = self.phase_transition_criteria['balanced_to_aggressive']
        
        # 检查最少训练步数
        if current_step - self.phase_start_step < criteria['min_training_steps']:
            return False
        
        # 检查训练稳定性
        if len(self.stability_metrics) < criteria['consistency_periods']:
            return False
        
        recent_stability = np.mean(self.stability_metrics[-criteria['consistency_periods']:])
        if recent_stability < criteria['stability_threshold']:
            return False
        
        # 检查性能提升
        if not self._check_performance_improvement(criteria['performance_improvement']):
            return False
        
        # 满足所有条件，执行阶段转换
        return self._execute_phase_transition(AdjustmentPhase.AGGRESSIVE, current_step)
    
    def _check_performance_improvement(self, threshold: float) -> bool:
        """检查性能是否有足够的提升"""
        if len(self.performance_history) < 10:
            return False
        
        # 计算最近10个数据点的性能趋势
        recent_performances = [h['performance'] for h in self.performance_history[-10:]]
        
        # 使用线性拟合计算趋势
        x = np.arange(len(recent_performances))
        try:
            slope, _ = np.polyfit(x, recent_performances, 1)
            return slope >= threshold
        except Exception:
            return False
    
    def _execute_phase_transition(self, new_phase: AdjustmentPhase, current_step: int) -> bool:
        """执行阶段转换"""
        old_phase = self.adjustment_phase
        self.adjustment_phase = new_phase
        self.phase_start_step = current_step
        
        # 记录阶段变化历史
        self.phase_change_history.append({
            'step': current_step,
            'from_phase': old_phase.value,
            'to_phase': new_phase.value,
            'performance': self.performance_history[-1]['performance'] if self.performance_history else 0.0
        })
        
        print(f"🔄 深度调整策略升级: {old_phase.value} -> {new_phase.value} (步数: {current_step})")
        return True
    
    def get_adjustment_parameters(self) -> Dict[str, Any]:
        """
        根据当前阶段返回调整参数
        
        返回:
            包含当前阶段所有调整参数的字典
        """
        if self.adjustment_phase == AdjustmentPhase.CONSERVATIVE:
            return {
                'max_layer_changes_per_epoch': 1,
                'layer_change_cooldown': 200,
                'min_network_depth': 3,
                'death_consecutive_periods': 8,
                'birth_overfit_signal': 5,
                'insertion_probability': 0.3,
                'death_threshold_multiplier': 1.5,  # 提高死亡阈值
                'life_decay_multiplier': 0.5,       # 降低生命衰减
                'safety_check_intensity': 'high'
            }
        elif self.adjustment_phase == AdjustmentPhase.BALANCED:
            return {
                'max_layer_changes_per_epoch': 2,
                'layer_change_cooldown': 100,
                'min_network_depth': 2,
                'death_consecutive_periods': 5,
                'birth_overfit_signal': 3,
                'insertion_probability': 0.5,
                'death_threshold_multiplier': 1.0,
                'life_decay_multiplier': 1.0,
                'safety_check_intensity': 'medium'
            }
        else:  # AGGRESSIVE
            return {
                'max_layer_changes_per_epoch': 3,
                'layer_change_cooldown': 50,
                'min_network_depth': 2,
                'death_consecutive_periods': 3,
                'birth_overfit_signal': 2,
                'insertion_probability': 0.7,
                'death_threshold_multiplier': 0.8,  # 降低死亡阈值
                'life_decay_multiplier': 1.5,       # 增加生命衰减
                'safety_check_intensity': 'low'
            }
    
    def force_phase_transition(self, target_phase: AdjustmentPhase, current_step: int) -> bool:
        """
        强制执行阶段转换（用于特殊情况）
        
        参数:
            target_phase: 目标阶段
            current_step: 当前步数
        
        返回:
            是否成功转换
        """
        if target_phase == self.adjustment_phase:
            return False
        
        return self._execute_phase_transition(target_phase, current_step)
    
    def rollback_phase(self, current_step: int) -> bool:
        """
        回滚到上一个阶段（用于出现问题时）
        
        参数:
            current_step: 当前步数
        
        返回:
            是否成功回滚
        """
        if self.adjustment_phase == AdjustmentPhase.CONSERVATIVE:
            return False  # 已经是最保守阶段
        elif self.adjustment_phase == AdjustmentPhase.BALANCED:
            return self._execute_phase_transition(AdjustmentPhase.CONSERVATIVE, current_step)
        else:  # AGGRESSIVE
            return self._execute_phase_transition(AdjustmentPhase.BALANCED, current_step)
    
    def record_adjustment_result(self, success: bool) -> None:
        """
        记录调整结果
        
        参数:
            success: 调整是否成功
        """
        self.total_adjustments += 1
        if success:
            self.successful_adjustments += 1
    
    def get_success_rate(self) -> float:
        """获取调整成功率"""
        if self.total_adjustments == 0:
            return 0.0
        return self.successful_adjustments / self.total_adjustments
    
    def get_phase_statistics(self) -> Dict[str, Any]:
        """获取阶段统计信息"""
        return {
            'current_phase': self.adjustment_phase.value,
            'phase_start_step': self.phase_start_step,
            'total_adjustments': self.total_adjustments,
            'successful_adjustments': self.successful_adjustments,
            'success_rate': self.get_success_rate(),
            'phase_change_history': self.phase_change_history.copy(),
            'recent_stability': np.mean(self.stability_metrics[-10:]) if self.stability_metrics else 0.0,
            'recent_performance': self.performance_history[-1]['performance'] if self.performance_history else 0.0
        }
    
    def get_performance_trend(self, window_size: int = 10) -> Optional[float]:
        """
        获取性能趋势
        
        参数:
            window_size: 计算趋势的窗口大小
        
        返回:
            性能趋势值（正值表示上升，负值表示下降）
        """
        if len(self.performance_history) < window_size:
            return None
        
        recent_performances = [h['performance'] for h in self.performance_history[-window_size:]]
        
        try:
            x = np.arange(len(recent_performances))
            slope, _ = np.polyfit(x, recent_performances, 1)
            return slope
        except Exception:
            return None
    
    def should_apply_emergency_brake(self) -> bool:
        """
        检查是否应该应用紧急制动（回滚到更保守的策略）
        
        返回:
            是否需要紧急制动
        """
        # 检查最近的稳定性
        if len(self.stability_metrics) >= 5:
            recent_stability = np.mean(self.stability_metrics[-5:])
            if recent_stability < 0.7:  # 稳定性严重下降
                return True
        
        # 检查成功率
        if self.total_adjustments >= 5 and self.get_success_rate() < 0.3:
            return True
        
        # 检查性能趋势
        trend = self.get_performance_trend(5)
        if trend is not None and trend < -0.05:  # 性能明显下降
            return True
        
        return False
    
    def reset_statistics(self) -> None:
        """重置统计信息"""
        self.performance_history.clear()
        self.stability_metrics.clear()
        self.phase_change_history.clear()
        self.total_adjustments = 0
        self.successful_adjustments = 0
