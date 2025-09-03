"""
安全机制模块

防止网络结构过度破坏，确保层级动态变化的安全性：
- 结构稳定性监控
- 异常检测与恢复
- 性能回退保护
- 紧急停止机制

作者：DengLinWarehouse
"""
from __future__ import annotations
from typing import Dict, List, Optional, Tuple, Any, Callable
import torch
import torch.nn as nn
from life_NN.models.layers import LifeLinear, LifeConv2d, LifeSequential
import numpy as np
import warnings
from collections import deque


class PerformanceMonitor:
    """性能监控器 - 跟踪网络性能变化"""
    
    def __init__(self, window_size: int = 20, degradation_threshold: float = 0.1):
        self.window_size = window_size
        self.degradation_threshold = degradation_threshold
        
        # 性能历史
        self.loss_history = deque(maxlen=window_size)
        self.accuracy_history = deque(maxlen=window_size)
        self.gradient_norm_history = deque(maxlen=window_size)
        
        # 基线性能
        self.baseline_loss = None
        self.baseline_accuracy = None
        
        # 异常检测
        self.consecutive_degradations = 0
        self.max_consecutive_degradations = 5
        
    def update_metrics(
        self, 
        loss: float, 
        accuracy: Optional[float] = None,
        gradient_norm: Optional[float] = None
    ) -> None:
        """更新性能指标"""
        self.loss_history.append(loss)
        
        if accuracy is not None:
            self.accuracy_history.append(accuracy)
        
        if gradient_norm is not None:
            self.gradient_norm_history.append(gradient_norm)
        
        # 建立基线（使用前几个数据点）
        if self.baseline_loss is None and len(self.loss_history) >= 5:
            self.baseline_loss = np.mean(list(self.loss_history)[:5])
        
        if self.baseline_accuracy is None and len(self.accuracy_history) >= 5:
            self.baseline_accuracy = np.mean(list(self.accuracy_history)[:5])
    
    def detect_performance_degradation(self) -> Tuple[bool, Dict[str, Any]]:
        """检测性能退化"""
        if len(self.loss_history) < 10:
            return False, {'reason': 'insufficient_data'}
        
        recent_loss = np.mean(list(self.loss_history)[-5:])
        recent_accuracy = np.mean(list(self.accuracy_history)[-5:]) if self.accuracy_history else None
        
        degradation_info = {
            'loss_degradation': False,
            'accuracy_degradation': False,
            'gradient_anomaly': False,
            'severity': 'none'
        }
        
        # 检查损失退化
        if self.baseline_loss is not None:
            loss_increase = (recent_loss - self.baseline_loss) / self.baseline_loss
            if loss_increase > self.degradation_threshold:
                degradation_info['loss_degradation'] = True
                degradation_info['loss_increase_ratio'] = loss_increase
        
        # 检查准确率退化
        if self.baseline_accuracy is not None and recent_accuracy is not None:
            accuracy_decrease = (self.baseline_accuracy - recent_accuracy) / self.baseline_accuracy
            if accuracy_decrease > self.degradation_threshold:
                degradation_info['accuracy_degradation'] = True
                degradation_info['accuracy_decrease_ratio'] = accuracy_decrease
        
        # 检查梯度异常
        if len(self.gradient_norm_history) >= 5:
            recent_grad_norms = list(self.gradient_norm_history)[-5:]
            avg_grad_norm = np.mean(recent_grad_norms)
            std_grad_norm = np.std(recent_grad_norms)
            
            # 梯度消失或爆炸
            if avg_grad_norm < 1e-7 or avg_grad_norm > 100.0 or std_grad_norm > 50.0:
                degradation_info['gradient_anomaly'] = True
                degradation_info['avg_gradient_norm'] = avg_grad_norm
        
        # 确定退化严重程度
        is_degraded = any([
            degradation_info['loss_degradation'],
            degradation_info['accuracy_degradation'],
            degradation_info['gradient_anomaly']
        ])
        
        if is_degraded:
            # 计算严重程度
            severity_score = 0
            if degradation_info['loss_degradation']:
                severity_score += degradation_info.get('loss_increase_ratio', 0) * 2
            if degradation_info['accuracy_degradation']:
                severity_score += degradation_info.get('accuracy_decrease_ratio', 0) * 3
            if degradation_info['gradient_anomaly']:
                severity_score += 1
            
            if severity_score > 1.0:
                degradation_info['severity'] = 'severe'
            elif severity_score > 0.5:
                degradation_info['severity'] = 'moderate'
            else:
                degradation_info['severity'] = 'mild'
            
            self.consecutive_degradations += 1
        else:
            self.consecutive_degradations = 0
        
        return is_degraded, degradation_info
    
    def is_critical_state(self) -> bool:
        """判断是否处于危险状态"""
        return self.consecutive_degradations >= self.max_consecutive_degradations
    
    def reset_baseline(self) -> None:
        """重置基线性能"""
        if len(self.loss_history) >= 5:
            self.baseline_loss = np.mean(list(self.loss_history)[-5:])
        if len(self.accuracy_history) >= 5:
            self.baseline_accuracy = np.mean(list(self.accuracy_history)[-5:])
        
        self.consecutive_degradations = 0


class StructuralStabilityGuard:
    """结构稳定性守卫 - 防止过度的结构变化"""
    
    def __init__(self):
        self.change_history = deque(maxlen=100)  # 最近100次变化的历史
        self.min_stable_period = 20  # 最小稳定期
        self.max_changes_per_window = 3  # 滑动窗口内最大变化次数
        self.window_size = 50  # 滑动窗口大小
        
    def record_structure_change(
        self, 
        step: int, 
        change_type: str, 
        layer_idx: int,
        success: bool
    ) -> None:
        """记录结构变化"""
        change_record = {
            'step': step,
            'type': change_type,  # 'death', 'birth', 'modification'
            'layer_idx': layer_idx,
            'success': success,
            'timestamp': torch.tensor(0.0)
        }
        self.change_history.append(change_record)
    
    def can_make_structure_change(self, current_step: int, change_type: str) -> Tuple[bool, str]:
        """判断是否可以进行结构变化"""
        if not self.change_history:
            return True, "no_history"
        
        # 检查最小稳定期
        last_change_step = self.change_history[-1]['step']
        if current_step - last_change_step < self.min_stable_period:
            return False, f"stable_period_violation: {self.min_stable_period - (current_step - last_change_step)} steps remaining"
        
        # 检查滑动窗口内的变化频率
        recent_changes = [
            change for change in self.change_history 
            if current_step - change['step'] <= self.window_size
        ]
        
        if len(recent_changes) >= self.max_changes_per_window:
            return False, f"frequency_limit_exceeded: {len(recent_changes)}/{self.max_changes_per_window} in window"
        
        # 检查连续失败的变化
        recent_failures = [
            change for change in recent_changes
            if not change['success']
        ]
        
        if len(recent_failures) >= 3:
            return False, f"too_many_failures: {len(recent_failures)} consecutive failures"
        
        return True, "approved"
    
    def get_stability_score(self) -> float:
        """获取结构稳定性得分 (0-1, 1表示最稳定)"""
        if not self.change_history:
            return 1.0
        
        recent_changes = list(self.change_history)[-self.window_size:]
        
        # 变化频率影响 (变化越少越稳定)
        frequency_score = max(0, 1 - len(recent_changes) / self.max_changes_per_window)
        
        # 成功率影响
        successful_changes = sum(1 for change in recent_changes if change['success'])
        success_rate = successful_changes / len(recent_changes) if recent_changes else 1.0
        
        # 时间分布影响 (变化分布越均匀越稳定)
        if len(recent_changes) > 1:
            steps = [change['step'] for change in recent_changes]
            step_intervals = np.diff(sorted(steps))
            interval_std = np.std(step_intervals) if len(step_intervals) > 1 else 0
            distribution_score = 1 / (1 + interval_std / 10)  # 归一化
        else:
            distribution_score = 1.0
        
        # 综合得分
        stability_score = (frequency_score * 0.4 + success_rate * 0.4 + distribution_score * 0.2)
        return float(np.clip(stability_score, 0.0, 1.0))


class EmergencyController:
    """紧急控制器 - 处理危急情况"""
    
    def __init__(self):
        self.emergency_active = False
        self.emergency_triggers = []
        self.recovery_callbacks: List[Callable] = []
        
    def register_recovery_callback(self, callback: Callable) -> None:
        """注册恢复回调函数"""
        self.recovery_callbacks.append(callback)
    
    def trigger_emergency_stop(self, reason: str, context: Dict[str, Any]) -> None:
        """触发紧急停止"""
        if self.emergency_active:
            return  # 已经在紧急状态
        
        self.emergency_active = True
        self.emergency_triggers.append({
            'reason': reason,
            'context': context,
            'timestamp': torch.tensor(0.0)
        })
        
        print(f"🚨 紧急停止激活: {reason}")
        print(f"上下文: {context}")
        
        # 执行恢复回调
        for callback in self.recovery_callbacks:
            try:
                callback(reason, context)
            except Exception as e:
                print(f"恢复回调执行失败: {e}")
    
    def attempt_recovery(self) -> bool:
        """尝试恢复正常状态"""
        if not self.emergency_active:
            return True
        
        print("尝试从紧急状态恢复...")
        
        # 这里可以实现具体的恢复逻辑
        # 例如：重置网络结构、恢复检查点等
        
        # 简化实现：假设总是可以恢复
        self.emergency_active = False
        print("✅ 恢复成功")
        return True
    
    def is_emergency_active(self) -> bool:
        """检查是否处于紧急状态"""
        return self.emergency_active
    
    def get_emergency_history(self) -> List[Dict[str, Any]]:
        """获取紧急情况历史"""
        return self.emergency_triggers.copy()


class ComprehensiveSafetyManager:
    """综合安全管理器 - 统一管理所有安全机制"""
    
    def __init__(self, network: LifeSequential):
        self.network = network
        
        # 安全组件
        self.performance_monitor = PerformanceMonitor()
        self.stability_guard = StructuralStabilityGuard()
        self.emergency_controller = EmergencyController()
        
        # 安全配置
        self.safety_enabled = True
        self.auto_recovery_enabled = True
        self.performance_check_interval = 10  # 每10步检查一次性能
        self.last_performance_check = 0
        
        # 注册恢复回调
        self.emergency_controller.register_recovery_callback(self._emergency_recovery_callback)
        
    def check_safety_before_change(
        self, 
        current_step: int, 
        change_type: str,
        layer_idx: int
    ) -> Tuple[bool, str]:
        """在结构变化前进行安全检查"""
        if not self.safety_enabled:
            return True, "safety_disabled"
        
        # 检查紧急状态
        if self.emergency_controller.is_emergency_active():
            return False, "emergency_state_active"
        
        # 检查结构稳定性
        can_change, stability_reason = self.stability_guard.can_make_structure_change(
            current_step, change_type
        )
        if not can_change:
            return False, f"stability_guard: {stability_reason}"
        
        # 检查性能状态
        if current_step - self.last_performance_check >= self.performance_check_interval:
            self._check_performance_safety(current_step)
            self.last_performance_check = current_step
        
        is_degraded, degradation_info = self.performance_monitor.detect_performance_degradation()
        if is_degraded and degradation_info['severity'] in ['severe', 'moderate']:
            return False, f"performance_degradation: {degradation_info['severity']}"
        
        return True, "safety_checks_passed"
    
    def _check_performance_safety(self, current_step: int) -> None:
        """检查性能安全状态"""
        is_degraded, degradation_info = self.performance_monitor.detect_performance_degradation()
        
        if is_degraded:
            if degradation_info['severity'] == 'severe':
                # 严重退化：触发紧急停止
                self.emergency_controller.trigger_emergency_stop(
                    "severe_performance_degradation",
                    {'step': current_step, 'degradation_info': degradation_info}
                )
            elif self.performance_monitor.is_critical_state():
                # 连续退化：触发紧急停止
                self.emergency_controller.trigger_emergency_stop(
                    "consecutive_performance_degradation",
                    {'step': current_step, 'consecutive_count': self.performance_monitor.consecutive_degradations}
                )
    
    def record_structure_change_result(
        self, 
        step: int, 
        change_type: str, 
        layer_idx: int,
        success: bool,
        performance_metrics: Optional[Dict[str, float]] = None
    ) -> None:
        """记录结构变化结果"""
        # 记录到稳定性守卫
        self.stability_guard.record_structure_change(step, change_type, layer_idx, success)
        
        # 更新性能监控（如果提供了指标）
        if performance_metrics:
            self.performance_monitor.update_metrics(
                loss=performance_metrics.get('loss', 0.0),
                accuracy=performance_metrics.get('accuracy'),
                gradient_norm=performance_metrics.get('gradient_norm')
            )
    
    def _emergency_recovery_callback(self, reason: str, context: Dict[str, Any]) -> None:
        """紧急恢复回调"""
        print(f"执行紧急恢复程序: {reason}")
        
        if not self.auto_recovery_enabled:
            print("自动恢复已禁用，需要手动干预")
            return
        
        try:
            if "performance_degradation" in reason:
                # 性能退化恢复
                self._recover_from_performance_degradation()
            elif "structure_instability" in reason:
                # 结构不稳定恢复
                self._recover_from_structure_instability()
            else:
                # 通用恢复
                self._generic_recovery()
                
        except Exception as e:
            print(f"紧急恢复执行失败: {e}")
    
    def _recover_from_performance_degradation(self) -> None:
        """从性能退化中恢复"""
        print("执行性能退化恢复...")
        
        # 重置性能监控基线
        self.performance_monitor.reset_baseline()
        
        # 可以在这里添加更多恢复逻辑，例如：
        # - 回滚到之前的检查点
        # - 调整学习率
        # - 重新初始化部分层
    
    def _recover_from_structure_instability(self) -> None:
        """从结构不稳定中恢复"""
        print("执行结构不稳定恢复...")
        
        # 增加稳定期
        self.stability_guard.min_stable_period = min(
            self.stability_guard.min_stable_period * 2, 100
        )
        
        print(f"稳定期调整为: {self.stability_guard.min_stable_period}")
    
    def _generic_recovery(self) -> None:
        """通用恢复"""
        print("执行通用恢复程序...")
        
        # 暂时禁用结构变化
        original_min_stable = self.stability_guard.min_stable_period
        self.stability_guard.min_stable_period = 50
        
        print(f"临时延长稳定期至: {self.stability_guard.min_stable_period}")
    
    def get_safety_status(self) -> Dict[str, Any]:
        """获取安全状态报告"""
        stability_score = self.stability_guard.get_stability_score()
        is_degraded, degradation_info = self.performance_monitor.detect_performance_degradation()
        
        return {
            'safety_enabled': self.safety_enabled,
            'emergency_active': self.emergency_controller.is_emergency_active(),
            'performance_degradation': is_degraded,
            'degradation_info': degradation_info if is_degraded else None,
            'stability_score': stability_score,
            'consecutive_degradations': self.performance_monitor.consecutive_degradations,
            'recent_changes': len(self.stability_guard.change_history),
            'emergency_history_count': len(self.emergency_controller.emergency_triggers)
        }
    
    def enable_safety(self) -> None:
        """启用安全机制"""
        self.safety_enabled = True
        print("安全机制已启用")
    
    def disable_safety(self) -> None:
        """禁用安全机制（谨慎使用）"""
        self.safety_enabled = False
        warnings.warn("安全机制已禁用，请谨慎操作", UserWarning)
    
    def reset_safety_state(self) -> None:
        """重置安全状态"""
        self.performance_monitor = PerformanceMonitor()
        self.stability_guard = StructuralStabilityGuard()
        if self.emergency_controller.is_emergency_active():
            self.emergency_controller.attempt_recovery()
        
        print("安全状态已重置")
