"""
统一早停管理器 - 解决PTB和Credit任务固定时间早停未实现的问题
参考文档：生命神经网络技术文档2.0.md 第3.1节 - 两阶段进化策略

功能：
1. 统一的早停机制，支持固定时间和性能早停
2. 多种早停策略的灵活配置
3. 详细的早停统计和分析
4. 与现有训练流程的无缝集成

作者：Aether Code
创建日期：2025年9月12日
"""

import time
import torch
import numpy as np
from typing import Dict, Any, Optional, Tuple, List
import logging
from collections import deque
from enum import Enum

class EarlyStopReason(Enum):
    """早停原因枚举"""
    FIXED_TIME = "fixed_time"           # 固定时间到达
    PATIENCE = "patience"               # 性能无改善
    TARGET_REACHED = "target_reached"   # 目标性能达到
    MANUAL = "manual"                   # 手动停止
    ERROR = "error"                     # 错误导致停止

class UnifiedEarlyStoppingManager:
    """
    统一早停管理器
    
    核心功能：
    - 支持多种早停策略的统一管理
    - 固定时间早停（解决PTB和Credit任务问题）
    - 性能早停（基于验证指标）
    - 目标达成早停（达到预设性能目标）
    - 详细的早停统计和分析
    
    输入参数：
    - config (dict): 早停配置字典
    - metric_mode (str): 指标模式，'max'或'min'，默认'max'
    - verbose (bool): 是否输出详细信息，默认True
    
    输出结果：
    - 早停决策（是否停止，停止原因）
    - 早停统计信息
    - 性能改善历史
    - 时间使用分析
    
    异常情况：
    - 配置错误时：使用默认配置并警告
    - 指标异常时：提供异常检测和处理
    - 时间计算错误时：提供容错机制
    """
    
    def __init__(self, 
                 config: Dict[str, Any],
                 metric_mode: str = 'max',
                 verbose: bool = True):
        
        self.config = self._validate_and_complete_config(config)
        self.metric_mode = metric_mode.lower()
        self.verbose = verbose
        
        # 验证指标模式
        if self.metric_mode not in ['max', 'min']:
            raise ValueError(f"metric_mode必须是'max'或'min'，得到: {self.metric_mode}")
        
        # 初始化状态
        self.start_time = time.time()
        self.best_metric = None
        self.best_epoch = 0
        self.patience_counter = 0
        self.stopped = False
        self.stop_reason = None
        
        # 历史记录
        self.metric_history = deque(maxlen=1000)
        self.improvement_history = []
        self.time_checkpoints = []
        
        # 统计信息
        self.total_checks = 0
        self.improvement_count = 0
        self.stagnation_periods = 0
        
        self.logger = logging.getLogger(__name__)
        
        if self.verbose:
            self._print_initialization_info()
    
    def _validate_and_complete_config(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """验证并完善配置"""
        default_config = {
            # 固定时间早停
            'fixed_time': {
                'enabled': False,
                'minutes': 120,
                'check_interval': 10  # 每多少个epoch检查一次
            },
            # 性能早停
            'patience': {
                'enabled': True,
                'epochs': 10,
                'min_delta': 0.001,  # 最小改善幅度
                'restore_best_weights': True
            },
            # 目标达成早停
            'target': {
                'enabled': False,
                'value': None,
                'tolerance': 0.001
            },
            # 高级配置
            'advanced': {
                'warmup_epochs': 5,      # 预热期，不进行早停检查
                'cooldown_epochs': 3,    # 冷却期，改善后等待期
                'stagnation_threshold': 20,  # 停滞阈值
                'improvement_threshold': 0.01,  # 显著改善阈值
                'enable_trend_analysis': True   # 启用趋势分析
            }
        }
        
        # 深度合并配置
        merged_config = self._deep_merge_dict(default_config, config)
        
        # 验证配置合理性
        self._validate_config_values(merged_config)
        
        return merged_config
    
    def _deep_merge_dict(self, default: Dict, user: Dict) -> Dict:
        """深度合并字典"""
        result = default.copy()
        
        for key, value in user.items():
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                result[key] = self._deep_merge_dict(result[key], value)
            else:
                result[key] = value
                
        return result
    
    def _validate_config_values(self, config: Dict[str, Any]) -> None:
        """验证配置值的合理性"""
        # 验证固定时间配置
        if config['fixed_time']['enabled']:
            if config['fixed_time']['minutes'] <= 0:
                raise ValueError("fixed_time.minutes必须大于0")
            if config['fixed_time']['check_interval'] <= 0:
                raise ValueError("fixed_time.check_interval必须大于0")
        
        # 验证性能早停配置
        if config['patience']['enabled']:
            if config['patience']['epochs'] <= 0:
                raise ValueError("patience.epochs必须大于0")
            if config['patience']['min_delta'] < 0:
                raise ValueError("patience.min_delta必须非负")
        
        # 验证目标配置
        if config['target']['enabled']:
            if config['target']['value'] is None:
                raise ValueError("启用target早停时必须设置target.value")
    
    def _print_initialization_info(self) -> None:
        """打印初始化信息"""
        print("\n" + "="*50)
        print("🛑 统一早停管理器初始化")
        print("="*50)
        
        if self.config['fixed_time']['enabled']:
            print(f"⏰ 固定时间早停: {self.config['fixed_time']['minutes']}分钟")
            
        if self.config['patience']['enabled']:
            print(f"⏳ 性能早停: {self.config['patience']['epochs']}个epoch耐心值")
            
        if self.config['target']['enabled']:
            print(f"🎯 目标早停: {self.config['target']['value']}")
            
        print(f"📊 指标模式: {self.metric_mode}")
        print(f"🔥 预热期: {self.config['advanced']['warmup_epochs']}个epoch")
        print("="*50 + "\n")
    
    def should_stop(self, 
                   current_metric: float,
                   current_epoch: int,
                   force_check: bool = False) -> Tuple[bool, str]:
        """
        判断是否应该停止训练
        
        参数：
        - current_metric: 当前指标值
        - current_epoch: 当前epoch
        - force_check: 是否强制检查，忽略检查间隔
        
        返回：
        - (should_stop, reason): 是否停止和停止原因
        """
        if self.stopped:
            return True, f"已停止: {self.stop_reason.value}"
        
        self.total_checks += 1
        
        # 记录指标历史
        self.metric_history.append({
            'epoch': current_epoch,
            'metric': current_metric,
            'timestamp': time.time()
        })
        
        # 预热期检查
        if current_epoch < self.config['advanced']['warmup_epochs']:
            return False, "预热期，不进行早停检查"
        
        # 检查各种早停条件
        stop_checks = [
            self._check_fixed_time_stop(current_epoch, force_check),
            self._check_patience_stop(current_metric, current_epoch),
            self._check_target_stop(current_metric),
        ]
        
        # 找到第一个触发的早停条件
        for should_stop, reason in stop_checks:
            if should_stop:
                self._handle_stop(reason, current_epoch, current_metric)
                return True, reason
        
        # 更新最佳指标
        self._update_best_metric(current_metric, current_epoch)
        
        return False, "继续训练"
    
    def _check_fixed_time_stop(self, current_epoch: int, force_check: bool) -> Tuple[bool, str]:
        """检查固定时间早停"""
        if not self.config['fixed_time']['enabled']:
            return False, ""
        
        # 检查间隔
        check_interval = self.config['fixed_time']['check_interval']
        if not force_check and current_epoch % check_interval != 0:
            return False, ""
        
        # 计算已用时间
        elapsed_minutes = (time.time() - self.start_time) / 60
        time_limit = self.config['fixed_time']['minutes']
        
        # 记录时间检查点
        self.time_checkpoints.append({
            'epoch': current_epoch,
            'elapsed_minutes': elapsed_minutes,
            'remaining_minutes': time_limit - elapsed_minutes
        })
        
        if elapsed_minutes >= time_limit:
            return True, f"达到固定训练时间限制: {time_limit}分钟 (实际: {elapsed_minutes:.1f}分钟)"
        
        # 提供时间提醒
        if elapsed_minutes > time_limit * 0.9:  # 90%时间已用
            remaining = time_limit - elapsed_minutes
            self.logger.warning(f"⚠️ 训练时间即将到达限制，剩余: {remaining:.1f}分钟")
        
        return False, ""
    
    def _check_patience_stop(self, current_metric: float, current_epoch: int) -> Tuple[bool, str]:
        """检查性能早停"""
        if not self.config['patience']['enabled']:
            return False, ""
        
        # 检查是否有改善
        has_improvement = self._has_significant_improvement(current_metric)
        
        if has_improvement:
            self.patience_counter = 0
            self.improvement_count += 1
            
            # 记录改善历史
            self.improvement_history.append({
                'epoch': current_epoch,
                'metric': current_metric,
                'improvement': current_metric - (self.best_metric or 0)
            })
            
            # 冷却期重置
            cooldown = self.config['advanced']['cooldown_epochs']
            if cooldown > 0:
                self.patience_counter = -cooldown  # 负值表示冷却期
                
        else:
            if self.patience_counter >= 0:  # 不在冷却期
                self.patience_counter += 1
            else:
                self.patience_counter += 1  # 冷却期计数
                if self.patience_counter >= 0:
                    self.patience_counter = 1  # 冷却期结束，开始计数
        
        # 检查是否超过耐心值
        patience_limit = self.config['patience']['epochs']
        if self.patience_counter >= patience_limit:
            return True, f"性能无改善超过{patience_limit}个epoch (当前: {self.patience_counter})"
        
        return False, ""
    
    def _check_target_stop(self, current_metric: float) -> Tuple[bool, str]:
        """检查目标达成早停"""
        if not self.config['target']['enabled']:
            return False, ""
        
        target_value = self.config['target']['value']
        tolerance = self.config['target']['tolerance']
        
        if self.metric_mode == 'max':
            target_reached = current_metric >= (target_value - tolerance)
        else:
            target_reached = current_metric <= (target_value + tolerance)
        
        if target_reached:
            return True, f"达到目标性能: {current_metric:.4f} (目标: {target_value:.4f})"
        
        return False, ""
    
    def _has_significant_improvement(self, current_metric: float) -> bool:
        """检查是否有显著改善"""
        if self.best_metric is None:
            return True
        
        min_delta = self.config['patience']['min_delta']
        
        if self.metric_mode == 'max':
            improvement = current_metric - self.best_metric
        else:
            improvement = self.best_metric - current_metric
        
        return improvement > min_delta
    
    def _update_best_metric(self, current_metric: float, current_epoch: int) -> None:
        """更新最佳指标"""
        if self.best_metric is None:
            self.best_metric = current_metric
            self.best_epoch = current_epoch
            return
        
        is_better = (
            (self.metric_mode == 'max' and current_metric > self.best_metric) or
            (self.metric_mode == 'min' and current_metric < self.best_metric)
        )
        
        if is_better:
            self.best_metric = current_metric
            self.best_epoch = current_epoch
    
    def _handle_stop(self, reason: str, epoch: int, metric: float) -> None:
        """处理停止事件"""
        self.stopped = True
        self.stop_reason = self._parse_stop_reason(reason)
        
        if self.verbose:
            print(f"\n🛑 训练早停触发")
            print(f"📍 停止epoch: {epoch}")
            print(f"📊 当前指标: {metric:.4f}")
            print(f"🏆 最佳指标: {self.best_metric:.4f} (epoch {self.best_epoch})")
            print(f"💡 停止原因: {reason}")
            print(f"⏱️ 总训练时间: {(time.time() - self.start_time) / 60:.1f}分钟\n")
    
    def _parse_stop_reason(self, reason: str) -> EarlyStopReason:
        """解析停止原因"""
        if "固定训练时间" in reason:
            return EarlyStopReason.FIXED_TIME
        elif "性能无改善" in reason:
            return EarlyStopReason.PATIENCE
        elif "达到目标性能" in reason:
            return EarlyStopReason.TARGET_REACHED
        else:
            return EarlyStopReason.MANUAL
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        获取早停统计信息
        
        返回：
        - 详细的统计信息字典
        """
        current_time = time.time()
        elapsed_time = current_time - self.start_time
        
        stats = {
            'basic_info': {
                'stopped': self.stopped,
                'stop_reason': self.stop_reason.value if self.stop_reason else None,
                'best_metric': self.best_metric,
                'best_epoch': self.best_epoch,
                'total_checks': self.total_checks,
                'elapsed_time_minutes': elapsed_time / 60
            },
            'patience_info': {
                'current_patience': self.patience_counter,
                'max_patience': self.config['patience']['epochs'],
                'improvement_count': self.improvement_count,
                'last_improvement_epoch': (
                    self.improvement_history[-1]['epoch'] 
                    if self.improvement_history else None
                )
            },
            'time_info': {
                'start_time': self.start_time,
                'elapsed_minutes': elapsed_time / 60,
                'time_limit_minutes': self.config['fixed_time']['minutes'],
                'time_usage_ratio': (
                    elapsed_time / 60 / self.config['fixed_time']['minutes']
                    if self.config['fixed_time']['enabled'] else None
                )
            },
            'performance_trend': self._analyze_performance_trend(),
            'config': self.config
        }
        
        return stats
    
    def _analyze_performance_trend(self) -> Dict[str, Any]:
        """分析性能趋势"""
        if len(self.metric_history) < 3:
            return {'status': '数据不足'}
        
        # 获取最近的指标
        recent_metrics = [item['metric'] for item in list(self.metric_history)[-10:]]
        
        # 计算趋势
        if len(recent_metrics) >= 3:
            x = np.arange(len(recent_metrics))
            trend_slope = np.polyfit(x, recent_metrics, 1)[0]
            
            if abs(trend_slope) < 0.001:
                trend_status = "稳定"
            elif trend_slope > 0:
                trend_status = "上升" if self.metric_mode == 'max' else "下降"
            else:
                trend_status = "下降" if self.metric_mode == 'max' else "上升"
        else:
            trend_slope = 0
            trend_status = "未知"
        
        # 计算变异系数
        recent_mean = np.mean(recent_metrics)
        recent_std = np.std(recent_metrics)
        cv = recent_std / (abs(recent_mean) + 1e-8)
        
        return {
            'trend_slope': trend_slope,
            'trend_status': trend_status,
            'recent_mean': recent_mean,
            'recent_std': recent_std,
            'coefficient_of_variation': cv,
            'stability': 'stable' if cv < 0.1 else 'unstable'
        }
    
    def reset(self) -> None:
        """重置早停管理器"""
        self.start_time = time.time()
        self.best_metric = None
        self.best_epoch = 0
        self.patience_counter = 0
        self.stopped = False
        self.stop_reason = None
        
        # 清空历史记录
        self.metric_history.clear()
        self.improvement_history.clear()
        self.time_checkpoints.clear()
        
        # 重置统计
        self.total_checks = 0
        self.improvement_count = 0
        self.stagnation_periods = 0
        
        if self.verbose:
            print("🔄 早停管理器已重置")
    
    def force_stop(self, reason: str = "手动停止") -> None:
        """强制停止训练"""
        self.stopped = True
        self.stop_reason = EarlyStopReason.MANUAL
        
        if self.verbose:
            print(f"🛑 强制停止训练: {reason}")
    
    def get_remaining_time(self) -> Optional[float]:
        """
        获取剩余训练时间（分钟）
        
        返回：
        - 剩余时间（分钟），如果未启用固定时间早停则返回None
        """
        if not self.config['fixed_time']['enabled']:
            return None
        
        elapsed_minutes = (time.time() - self.start_time) / 60
        time_limit = self.config['fixed_time']['minutes']
        
        return max(0, time_limit - elapsed_minutes)
    
    def export_history(self, filepath: str) -> None:
        """导出历史记录到文件"""
        import json
        
        export_data = {
            'statistics': self.get_statistics(),
            'metric_history': list(self.metric_history),
            'improvement_history': self.improvement_history,
            'time_checkpoints': self.time_checkpoints
        }
        
        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(export_data, f, indent=2, ensure_ascii=False, default=str)
            self.logger.info(f"早停历史已导出到: {filepath}")
        except Exception as e:
            self.logger.error(f"导出早停历史失败: {e}")


def create_early_stopping_manager(config: Dict[str, Any], 
                                 task_type: str = 'classification',
                                 verbose: bool = True) -> UnifiedEarlyStoppingManager:
    """
    便捷函数：创建早停管理器
    
    参数：
    - config: 完整配置字典
    - task_type: 任务类型，用于确定指标模式
    - verbose: 是否输出详细信息
    
    返回：
    - 配置好的UnifiedEarlyStoppingManager实例
    """
    # 提取早停配置
    fairness_config = config.get('fairness', {})
    
    # 根据任务类型确定指标模式
    if task_type == 'language_modeling':
        metric_mode = 'min'  # 困惑度越小越好
    else:
        metric_mode = 'max'  # 准确率越高越好
    
    # 创建早停管理器
    manager = UnifiedEarlyStoppingManager(
        config=fairness_config,
        metric_mode=metric_mode,
        verbose=verbose
    )
    
    return manager
