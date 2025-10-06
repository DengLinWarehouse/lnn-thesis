# -*- coding: utf-8 -*-
"""
增强深度协调器主类

统一协调多个深度调整组件。

作者：DengLinWarehouse
版本：v2.0 - 模块化重构版
"""

from typing import Dict, List, Optional, Any, Tuple
import torch
import torch.nn as nn
from life_NN.models.layers import LifeLinear, LifeConv2d, LifeSequential

from .performance_tracker import PerformanceTracker, MetricsAnalyzer
from .adjustment_executor import AdjustmentExecutor, LayerAdjustmentManager
from .adjustment_executor.improved_adjustment_executor import ImprovedAdjustmentExecutor
from .safety_monitor import SafetyMonitor, WarningManager


class EnhancedDepthCoordinator:
    """增强的深度调整协调器"""
    
    def __init__(self, 
                 network: LifeSequential,
                 task_info: Optional[Dict[str, Any]] = None,
                 initial_performance: Optional[Dict[str, float]] = None,
                 enable_auto_adaptation: bool = True,
                 use_improved_executor: bool = True):
        """
        初始化增强的深度调整协调器
        
        参数:
            network: 生命神经网络
            task_info: 任务信息字典
            initial_performance: 初始性能指标
            enable_auto_adaptation: 是否启用自动适应
            use_improved_executor: 是否使用改进的调整执行器
        """
        self.network = network
        self.enable_auto_adaptation = enable_auto_adaptation
        self.use_improved_executor = use_improved_executor
        self.task_info = task_info or {}
        
        # 初始化各个组件
        self.performance_tracker = PerformanceTracker()
        self.metrics_analyzer = MetricsAnalyzer()
        
        # 根据配置选择执行器
        if use_improved_executor:
            self.adjustment_executor = ImprovedAdjustmentExecutor(network)
            print("Using improved adjustment executor - solving layer-level insertion position finding problem")
        else:
            self.adjustment_executor = AdjustmentExecutor(network)
            print("Using standard adjustment executor")
        
        self.safety_monitor = SafetyMonitor()
        self.warning_manager = WarningManager()
        
        # 状态跟踪
        self.current_step = 0
        self.last_adjustment_step = -1
        self.adjustment_history = []
        self.complexity_indicators = None
        
        # 初始化基线性能
        if initial_performance:
            self.performance_tracker.baseline_performance = initial_performance.copy()
        
        print("Enhanced depth coordinator initialization completed")
    
    def step(self, 
             current_step: int,
             train_loss: float,
             val_loss: Optional[float] = None,
             metrics: Optional[Dict[str, float]] = None,
             optimizer: Optional[torch.optim.Optimizer] = None) -> Dict[str, Any]:
        """
        执行一步深度调整协调
        
        参数:
            current_step: 当前训练步数
            train_loss: 训练损失
            val_loss: 验证损失
            metrics: 其他指标字典
            optimizer: 优化器
        
        返回:
            协调结果字典
        """
        self.current_step = current_step
        result = {
            'step': current_step,
            'actions_taken': [],
            'network_changes': False,
            'validation_passed': True,
            'warnings': [],
            'layer_health_summary': {},
            'performance_analysis': {}
        }
        
        try:
            # 1. 更新性能跟踪
            current_performance = self._prepare_performance_metrics(
                train_loss, val_loss, metrics
            )
            
            # 2. 评估层健康状况
            layer_health_summary = self._evaluate_layers_health()
            result['layer_health_summary'] = layer_health_summary
            
            # 3. 更新性能跟踪
            performance_analysis = self.performance_tracker.update_performance_tracking(
                current_performance, layer_health_summary
            )
            result['performance_analysis'] = performance_analysis
            
            # 4. 检查是否需要调整
            if self.enable_auto_adaptation:
                adjustment_needed, reasons = self._check_adjustment_necessity(
                    performance_analysis, layer_health_summary
                )
                
                if adjustment_needed:
                    # 5. 执行调整
                    adjustment_result = self.adjustment_executor.execute_layer_adjustment(
                        reasons, layer_health_summary, optimizer
                    )
                    
                    result['actions_taken'].extend(adjustment_result['actions'])
                    result['network_changes'] = adjustment_result['network_changed']
                    result['warnings'].extend(adjustment_result['warnings'])
                    
                    # 更新调整步数
                    if adjustment_result['network_changed']:
                        self.last_adjustment_step = current_step
                    
                    # 6. 记录调整历史
                    self._record_adjustment_history(current_step, reasons, adjustment_result)
            
            # 7. 安全检查
            safety_check = self.safety_monitor.perform_safety_check(
                self.network, result, current_step, self.last_adjustment_step
            )
            
            if not safety_check['passed']:
                result['warnings'].extend(safety_check['warnings'])
                result['validation_passed'] = False
            
            result['safety_check'] = safety_check
        
        except Exception as e:
            result['warnings'].append(f"深度调整协调过程出错: {str(e)}")
            result['validation_passed'] = False
        
        return result
    
    def _prepare_performance_metrics(self, 
                                   train_loss: float,
                                   val_loss: Optional[float],
                                   metrics: Optional[Dict[str, float]]) -> Dict[str, float]:
        """准备性能指标"""
        performance = {
            'train_loss': train_loss,
            'loss': train_loss  # 兼容性
        }
        
        if val_loss is not None:
            performance['val_loss'] = val_loss
        
        if metrics:
            performance.update(metrics)
        
        return performance
    
    def _evaluate_layers_health(self) -> Dict[int, Dict[str, float]]:
        """评估所有层的健康状况"""
        layer_health = {}
        
        if hasattr(self.network, 'layers'):
            layers = self.network.layers
        else:
            layers = list(self.network.children())
        
        for i, layer in enumerate(layers):
            if isinstance(layer, (LifeLinear, LifeConv2d)):
                health_scores = self._calculate_layer_health(layer)
                layer_health[i] = health_scores
        
        return layer_health
    
    def _calculate_layer_health(self, layer: nn.Module) -> Dict[str, float]:
        """计算单层健康分数"""
        health_scores = {
            'overall_health': 0.5,
            'activity_health': 0.5,
            'gradient_health': 0.5,
            'stability_health': 0.5
        }
        
        try:
            if isinstance(layer, (LifeLinear, LifeConv2d)):
                # 检查生命值（更严格的评估）
                if hasattr(layer, 'life') and layer.life is not None:
                    avg_life = torch.mean(layer.life).item()
                    # 降低生命值评分标准，更容易触发死亡
                    health_scores['activity_health'] = min(1.0, avg_life / 1.5)
                
                # 检查存活率（更严格的评估）
                if hasattr(layer, 'alive_mask') and layer.alive_mask is not None:
                    survival_rate = torch.mean(layer.alive_mask.float()).item()
                    # 对存活率要求更高，低于80%存活率就认为不健康
                    if survival_rate < 0.8:
                        health_scores['stability_health'] = survival_rate * 0.5  # 更严厉的惩罚
                    else:
                        health_scores['stability_health'] = survival_rate * 0.8
                
                # 检查梯度（更敏感的梯度检测）
                if hasattr(layer, 'weight') and layer.weight.grad is not None:
                    grad_norm = torch.norm(layer.weight.grad).item()
                    # 降低梯度健康标准
                    health_scores['gradient_health'] = min(1.0, grad_norm / 0.5)
                
                # 计算综合健康度（加权平均，更重视存活率）
                weights = [0.3, 0.4, 0.3]  # activity, stability, gradient
                values = [health_scores['activity_health'], 
                         health_scores['stability_health'], 
                         health_scores['gradient_health']]
                health_scores['overall_health'] = sum(w * v for w, v in zip(weights, values))
        
        except Exception:
            # 如果计算失败，使用默认值
            pass
        
        return health_scores
    
    def _check_adjustment_necessity(self, 
                                  performance_analysis: Dict[str, Any],
                                  layer_health_summary: Dict[int, Dict[str, float]]) -> Tuple[bool, List[str]]:
        """检查是否需要调整"""
        reasons = []
        
        # 检查性能趋势
        trends = performance_analysis.get('trend_analysis', {})
        for metric, trend_info in trends.items():
            if isinstance(trend_info, dict) and trend_info.get('direction') == 'declining':
                reasons.append(f'performance_decline_{metric}')
        
        # 检查层健康状况
        unhealthy_layers = 0
        for layer_id, health in layer_health_summary.items():
            overall_health = health.get('overall_health', 1.0)
            activity_health = health.get('activity_health', 1.0)
            stability_health = health.get('stability_health', 1.0)
            
            # 更严格的健康检查条件（针对过度增长的网络）
            if (overall_health < 0.65 or 
                activity_health < 0.5 or 
                stability_health < 0.4):
                unhealthy_layers += 1
                reasons.append(f'layer_{layer_id}_critical_health')
        
        # 检查整体健康度
        if layer_health_summary:
            avg_health = sum(h.get('overall_health', 0.5) for h in layer_health_summary.values()) / len(layer_health_summary)
            if avg_health < 0.4:
                reasons.append('overall_health_low')
        
        # 检查停滞
        improvement_analysis = performance_analysis.get('improvement_analysis', {})
        if improvement_analysis.get('improvement', 0) < -0.1:  # 性能下降超过10%
            reasons.append('performance_stagnation')
        
        return len(reasons) > 0, reasons
    
    def _record_adjustment_history(self, 
                                 current_step: int,
                                 reasons: List[str],
                                 adjustment_result: Dict[str, Any]):
        """记录调整历史"""
        record = {
            'step': current_step,
            'reasons': reasons.copy(),
            'success': adjustment_result.get('network_changed', False),
            'actions': adjustment_result.get('actions', []).copy(),
            'warnings': adjustment_result.get('warnings', []).copy()
        }
        
        self.adjustment_history.append(record)
        
        # 保持历史记录在合理范围内
        if len(self.adjustment_history) > 100:
            self.adjustment_history = self.adjustment_history[-100:]
    
    def get_coordinator_status(self) -> Dict[str, Any]:
        """获取协调器状态"""
        if hasattr(self.network, 'layers'):
            network_depth = len(self.network.layers)
        else:
            network_depth = len(list(self.network.children()))
        
        status = {
            'current_step': self.current_step,
            'network_depth': network_depth,
            'last_adjustment_step': self.last_adjustment_step,
            'total_adjustments': len(self.adjustment_history),
            'successful_adjustments': len([h for h in self.adjustment_history if h.get('success', False)]),
            'enable_auto_adaptation': self.enable_auto_adaptation
        }
        
        # 添加性能摘要
        performance_summary = self.performance_tracker.get_performance_summary()
        status['performance_summary'] = performance_summary
        
        # 添加安全状态
        safety_status = self.safety_monitor.get_safety_status()
        status['safety_status'] = safety_status
        
        # 添加执行器统计信息（如果使用改进的执行器）
        if self.use_improved_executor and hasattr(self.adjustment_executor, 'get_execution_statistics'):
            executor_stats = self.adjustment_executor.get_execution_statistics()
            status['executor_statistics'] = executor_stats
        
        return status
    
    def get_network_summary(self) -> Dict[str, Any]:
        """获取网络摘要信息"""
        if hasattr(self.network, 'layers'):
            layers = self.network.layers
        else:
            layers = list(self.network.children())
        
        life_layers = [layer for layer in layers if isinstance(layer, (LifeLinear, LifeConv2d))]
        
        total_neurons = 0
        for layer in life_layers:
            if hasattr(layer, 'out_features'):
                total_neurons += layer.out_features
            elif hasattr(layer, 'out_channels'):
                total_neurons += layer.out_channels
        
        return {
            'depth': len(layers),
            'life_layers': len(life_layers),
            'total_neurons': total_neurons,
            'adjustment_count': len(self.adjustment_history)
        }
    
    def reset_coordinator(self) -> None:
        """重置协调器状态"""
        self.performance_tracker = PerformanceTracker()
        self.adjustment_executor = AdjustmentExecutor(self.network)
        
        self.adjustment_history.clear()
        self.current_step = 0
        self.last_adjustment_step = -1
        
        print("🔄 增强深度协调器已重置")
    
    def get_status_report(self) -> Dict[str, Any]:
        """
        获取状态报告（兼容传统协调器接口）
        
        返回:
            包含协调器状态信息的字典
        """
        # 获取基本状态
        status = self.get_coordinator_status()
        
        # 兼容性字段
        report = {
            'network_depth': status['network_depth'],
            'life_layers_count': self.get_network_summary()['life_layers'],
            'last_adjustment_step': status['last_adjustment_step'],
            'total_adjustments': status['total_adjustments'],
            'adjustment_phase': 'enhanced',  # 标识为增强模式
            'complexity_level': self.complexity_indicators.get('complexity_level') if self.complexity_indicators else 'unknown',
            'overall_complexity': self.complexity_indicators.get('overall_complexity') if self.complexity_indicators else 0.5
        }
        
        # 性能跟踪信息
        report['performance_tracker'] = {
            'structure_changes': status['successful_adjustments'],
            'successful_operations': status['successful_adjustments'],
            'failed_operations': status['total_adjustments'] - status['successful_adjustments']
        }
        
        # 安全模式信息
        report['safety_mode'] = 'enhanced'
        
        return report
    
    def print_warning_once(self, warning_msg: str, warning_key: str = None) -> None:
        """
        输出警告信息（带去重机制）
        
        参数:
            warning_msg: 警告消息
            warning_key: 警告键（用于去重，如果为None则使用warning_msg）
        """
        # 使用WarningManager的去重功能
        self.warning_manager.print_warning_once(warning_msg, warning_key)