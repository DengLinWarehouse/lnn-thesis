"""
增强的深度调整协调器

统一协调多个深度调整组件，提供完整的深度自适应调整功能。
集成健康评估、插入策略、渐进式调整和任务复杂度分析。

作者：DengLinWarehouse
"""

from typing import Dict, List, Optional, Any, Tuple
import torch
import torch.nn as nn

from life_NN.models.layers import LifeLinear, LifeConv2d, LifeSequential
from .enhanced_health_evaluator import EnhancedLayerHealthEvaluator
from .adaptive_insertion import AdaptiveLayerInsertion
from .progressive_adjustment import ProgressiveDepthAdjustment, AdjustmentPhase
from .task_complexity_analyzer import TaskComplexityAnalyzer

# 导入现有的层级管理组件
from ..layer_lifecycle.dependency_graph import LayerDependencyGraph
from ..layer_lifecycle.death_detector import LayerDeathDetector
from ..layer_lifecycle.birth_detector import LayerBirthDetector


class EnhancedDepthCoordinator:
    """增强的深度调整协调器"""
    
    def __init__(self, 
                 network: LifeSequential,
                 task_info: Optional[Dict[str, Any]] = None,
                 initial_performance: Optional[Dict[str, float]] = None,
                 enable_auto_adaptation: bool = True):
        """
        初始化增强的深度调整协调器
        
        参数:
            network: 生命神经网络
            task_info: 任务信息字典
            initial_performance: 初始性能指标
            enable_auto_adaptation: 是否启用自动适应
        """
        self.network = network
        self.enable_auto_adaptation = enable_auto_adaptation
        
        # 初始化各个组件
        self.health_evaluator = EnhancedLayerHealthEvaluator()
        self.insertion_manager = AdaptiveLayerInsertion()
        self.progressive_adjuster = ProgressiveDepthAdjustment(network)
        self.complexity_analyzer = TaskComplexityAnalyzer()
        
        # 现有组件复用
        self.dependency_graph = LayerDependencyGraph(network)
        self.death_detector = LayerDeathDetector()
        self.birth_detector = LayerBirthDetector()
        
        # 分析任务复杂度并配置初始策略
        if task_info is not None:
            self.complexity_indicators = self.complexity_analyzer.analyze_task_complexity(
                task_info, initial_performance
            )
            self._apply_complexity_based_configuration()
        else:
            self.complexity_indicators = None
        
        # 状态管理
        self.current_step = 0
        self.last_adjustment_step = -1
        self.adjustment_history = []
        self.performance_tracking = {}
        self._safety_mode = "balanced"  # 默认安全模式
        self._warning_cache = set()  # 警告去重缓存
        
        print(f"🚀 增强深度调整协调器初始化完成")
        if self.complexity_indicators:
            print(f"📊 任务复杂度: {self.complexity_indicators['overall_complexity']:.3f} "
                  f"({self.complexity_indicators['complexity_level']})")
    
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
            'adjustment_phase': self.progressive_adjuster.adjustment_phase.value
        }
        
        try:
            # 1. 更新性能跟踪
            current_performance = self._update_performance_tracking(
                train_loss, val_loss, metrics
            )
            
            # 2. 评估所有层的健康状况
            layer_health_summary = self._evaluate_all_layers_health(current_performance)
            result['layer_health_summary'] = layer_health_summary
            
            # 3. 更新渐进式调整策略
            phase_changed = self._update_progressive_strategy(current_performance)
            if phase_changed:
                result['actions_taken'].append(
                    f"策略升级至 {self.progressive_adjuster.adjustment_phase.value}"
                )
            
            # 4. 检查是否需要层级调整
            adjustment_needed, adjustment_reasons = self._check_adjustment_necessity(
                layer_health_summary
            )
            
            if adjustment_needed:
                # 5. 执行层级调整
                adjustment_result = self._execute_layer_adjustment(
                    adjustment_reasons, layer_health_summary, optimizer
                )
                
                result['actions_taken'].extend(adjustment_result['actions'])
                result['network_changes'] = adjustment_result['network_changed']
                result['warnings'].extend(adjustment_result['warnings'])
                
                # 6. 记录调整历史
                self._record_adjustment_history(
                    current_step, adjustment_reasons, adjustment_result
                )
            
            # 7. 安全检查
            safety_check = self._perform_safety_check(result)
            if not safety_check['passed']:
                result['warnings'].extend(safety_check['warnings'])
                result['validation_passed'] = False
        
        except Exception as e:
            result['warnings'].append(f"深度调整协调过程出错: {str(e)}")
            result['validation_passed'] = False
        
        return result
    
    def _apply_complexity_based_configuration(self) -> None:
        """应用基于复杂度的配置"""
        if self.complexity_indicators is None:
            return
        
        # 获取建议配置
        suggestions = self.complexity_analyzer.suggest_initial_architecture(
            self.complexity_indicators
        )
        
        # 应用层级动态配置
        if 'layer_dynamics_config' in suggestions:
            config = suggestions['layer_dynamics_config']
            
            # 配置渐进式调整器
            if config.get('safety_mode') == 'conservative':
                self.progressive_adjuster.force_phase_transition(
                    AdjustmentPhase.CONSERVATIVE, 0
                )
            elif config.get('safety_mode') == 'aggressive':
                # 允许更快进入激进阶段
                criteria = self.progressive_adjuster.phase_transition_criteria
                criteria['conservative_to_balanced']['min_training_steps'] = 500
                criteria['balanced_to_aggressive']['min_training_steps'] = 1000
        
        print(f"✅ 已应用复杂度分析结果配置网络参数")
    
    def _update_performance_tracking(self, 
                                   train_loss: float,
                                   val_loss: Optional[float],
                                   metrics: Optional[Dict[str, float]]) -> Dict[str, float]:
        """更新性能跟踪"""
        current_performance = {
            'train_loss': train_loss,
            'val_loss': val_loss or train_loss,
            'step': self.current_step
        }
        
        if metrics:
            current_performance.update(metrics)
        
        # 计算训练稳定性（基于损失变化）
        if hasattr(self, '_last_performance'):
            loss_change = abs(train_loss - self._last_performance['train_loss'])
            stability = max(0.0, 1.0 - loss_change * 10)  # 简化的稳定性计算
            current_performance['training_stability'] = stability
        else:
            current_performance['training_stability'] = 0.8  # 默认稳定性
        
        self._last_performance = current_performance
        return current_performance
    
    def _evaluate_all_layers_health(self, 
                                   current_performance: Dict[str, float]) -> Dict[int, Dict[str, float]]:
        """评估所有层的健康状况"""
        layer_health_summary = {}
        
        # 兼容不同网络类型的层获取
        if hasattr(self.network, 'layers'):
            layers = self.network.layers
        else:
            layers = list(self.network.children())
            
        for i, layer in enumerate(layers):
            if isinstance(layer, (LifeLinear, LifeConv2d)):
                # 使用增强的健康评估器
                health_metrics = self.health_evaluator.evaluate_layer_health(
                    i, layer, current_performance
                )
                layer_health_summary[i] = health_metrics
        
        return layer_health_summary
    
    def _update_progressive_strategy(self, current_performance: Dict[str, float]) -> bool:
        """更新渐进式调整策略"""
        # 提取关键性能指标
        performance_value = current_performance.get('val_accuracy', 
                                                   current_performance.get('accuracy', 0.5))
        stability_value = current_performance.get('training_stability', 0.8)
        
        # 更新渐进式调整器
        phase_changed = self.progressive_adjuster.update_training_state(
            self.current_step, performance_value, stability_value, current_performance
        )
        
        return phase_changed
    
    def _check_adjustment_necessity(self, 
                                  layer_health_summary: Dict[int, Dict[str, float]]) -> Tuple[bool, List[str]]:
        """检查是否需要层级调整"""
        adjustment_reasons = []
        
        # 获取当前调整参数
        adjustment_params = self.progressive_adjuster.get_adjustment_parameters()
        
        # 检查冷却期
        cooldown = adjustment_params.get('layer_change_cooldown', 100)
        if self.current_step - self.last_adjustment_step < cooldown:
            return False, []
        
        # 1. 检查层级死亡条件
        for layer_idx, health_metrics in layer_health_summary.items():
            overall_health = health_metrics.get('overall_health', 0.5)
            if overall_health < 0.2:  # 严重不健康
                adjustment_reasons.append(f'layer_{layer_idx}_critical_health')
            
            # 检查梯度健康
            gradient_health = health_metrics.get('gradient_health', 0.5)
            if gradient_health < 0.3:
                adjustment_reasons.append(f'layer_{layer_idx}_gradient_anomaly')
        
        # 2. 使用现有的birth_detector检查生长条件
        should_insert, birth_reasons = self.birth_detector.should_insert_layer(self.network)
        if should_insert:
            adjustment_reasons.extend(birth_reasons)
        
        # 3. 根据渐进式策略决定是否执行
        insertion_probability = adjustment_params.get('insertion_probability', 0.5)
        if adjustment_reasons and torch.rand(1).item() < insertion_probability:
            return True, adjustment_reasons
        
        return len(adjustment_reasons) > 0, adjustment_reasons
    
    def _execute_layer_adjustment(self, 
                                 reasons: List[str],
                                 layer_health_summary: Dict[int, Dict[str, float]],
                                 optimizer: Optional[torch.optim.Optimizer]) -> Dict[str, Any]:
        """执行层级调整"""
        result = {
            'actions': [],
            'network_changed': False,
            'warnings': []
        }
        
        try:
            # 分析调整原因，确定是插入还是删除
            death_reasons = [r for r in reasons if 'critical_health' in r]
            birth_reasons = [r for r in reasons if r not in death_reasons]
            
            # 优先处理层级插入（更安全）
            if birth_reasons:
                insertion_result = self._attempt_layer_insertion(
                    birth_reasons, layer_health_summary
                )
                result['actions'].extend(insertion_result['actions'])
                result['network_changed'] = insertion_result['success']
                result['warnings'].extend(insertion_result['warnings'])
            
            # 谨慎处理层级删除
            elif death_reasons:
                # 暂时不实现自动层级删除，过于危险
                result['warnings'].append("检测到层级健康问题，建议人工检查")
            
            # 记录调整结果
            success = result['network_changed']
            self.progressive_adjuster.record_adjustment_result(success)
            
            if success:
                self.last_adjustment_step = self.current_step
                # 更新依赖图
                self.dependency_graph = LayerDependencyGraph(self.network)
        
        except Exception as e:
            result['warnings'].append(f"层级调整执行失败: {str(e)}")
        
        return result
    
    def _attempt_layer_insertion(self, 
                                reasons: List[str],
                                layer_health_summary: Dict[int, Dict[str, float]]) -> Dict[str, Any]:
        """尝试层级插入"""
        result = {
            'actions': [],
            'success': False,
            'warnings': []
        }
        
        # 寻找合适的插入位置
        insertion_candidates = []
        
        # 兼容不同网络类型的层获取
        if hasattr(self.network, 'layers'):
            layers = self.network.layers
        else:
            layers = list(self.network.children())
            
        for i in range(len(layers) - 1):
            current_layer = layers[i]
            next_layer = layers[i + 1]
            
            # 跳过非生命层
            if not isinstance(current_layer, (LifeLinear, LifeConv2d)):
                continue
            if not isinstance(next_layer, (LifeLinear, LifeConv2d)):
                continue
            
            # 获取层级健康分数
            current_health = layer_health_summary.get(i, {})
            next_health = layer_health_summary.get(i + 1, {})
            
            # 寻找最佳插入策略
            strategy = self.insertion_manager.find_best_insertion_strategy(
                current_layer, next_layer, reasons, current_health
            )
            
            if strategy:
                insertion_candidates.append({
                    'position': i + 1,
                    'strategy': strategy,
                    'prev_layer': current_layer,
                    'next_layer': next_layer,
                    'health_score': current_health.get('overall_health', 0.5) + 
                                   next_health.get('overall_health', 0.5)
                })
        
        if not insertion_candidates:
            warning_msg = "未找到合适的层级插入位置"
            result['warnings'].append(warning_msg)
            # 使用去重机制，只在第一次时输出警告
            self.print_warning_once(warning_msg, "insertion_position_not_found")
            return result
        
        # 选择最佳插入候选
        best_candidate = max(insertion_candidates, key=lambda x: x['strategy']['score'])
        
        try:
            # 创建新层
            new_layer = best_candidate['strategy']['template']['create_layer'](
                best_candidate['prev_layer'],
                best_candidate['next_layer'],
                reasons
            )
            
            # 插入新层
            position = best_candidate['position']
            
            # 兼容不同网络类型的层插入
            if hasattr(self.network, 'layers'):
                self.network.layers.insert(position, new_layer)
            else:
                # 对于 nn.Sequential，需要重建网络
                if hasattr(self.network, '_modules'):
                    current_layers = list(self.network.children())
                    current_layers.insert(position, new_layer)
                    # 重建 Sequential
                    self.network = nn.Sequential(*current_layers)
                else:
                    print("⚠️ 无法插入层：不支持的网络类型")
                    result['success'] = False
                    return result
            
            result['success'] = True
            result['actions'].append(
                f"在位置{position}插入{best_candidate['strategy']['name']}层"
            )
            
            # 网络结构发生变化，清空警告缓存
            self.clear_warning_cache()
            print(f"✅ 成功插入新层: {best_candidate['strategy']['description']}")
            
        except Exception as e:
            result['warnings'].append(f"层级插入失败: {str(e)}")
        
        return result
    
    def _perform_safety_check(self, result: Dict[str, Any]) -> Dict[str, Any]:
        """执行安全检查"""
        safety_result = {
            'passed': True,
            'warnings': []
        }
        
        try:
            # 检查网络最小深度
            life_layer_count = sum(1 for layer in self.network.layers 
                                 if isinstance(layer, (LifeLinear, LifeConv2d)))
            min_depth = self.progressive_adjuster.get_adjustment_parameters().get('min_network_depth', 3)
            
            if life_layer_count < min_depth:
                safety_result['passed'] = False
                safety_result['warnings'].append(f"网络深度过小: {life_layer_count} < {min_depth}")
            
            # 检查是否需要紧急制动
            if self.progressive_adjuster.should_apply_emergency_brake():
                safety_result['warnings'].append("检测到训练不稳定，建议回滚到保守策略")
                # 执行紧急制动
                self.progressive_adjuster.rollback_phase(self.current_step)
            
        except Exception as e:
            safety_result['warnings'].append(f"安全检查失败: {str(e)}")
        
        return safety_result
    
    def _record_adjustment_history(self, 
                                  step: int,
                                  reasons: List[str],
                                  adjustment_result: Dict[str, Any]) -> None:
        """记录调整历史"""
        history_entry = {
            'step': step,
            'reasons': reasons.copy(),
            'actions': adjustment_result['actions'].copy(),
            'success': adjustment_result['network_changed'],
            'warnings': adjustment_result['warnings'].copy(),
            'network_depth': len(list(self.network.children()) if hasattr(self.network, '_modules') else self.network.layers),
            'adjustment_phase': self.progressive_adjuster.adjustment_phase.value
        }
        
        self.adjustment_history.append(history_entry)
        
        # 保持历史长度
        if len(self.adjustment_history) > 100:
            self.adjustment_history = self.adjustment_history[-100:]
    
    def get_coordinator_status(self) -> Dict[str, Any]:
        """获取协调器状态"""
        status = {
            'current_step': self.current_step,
            'adjustment_phase': self.progressive_adjuster.adjustment_phase.value,
            'network_depth': len(list(self.network.children()) if hasattr(self.network, '_modules') else self.network.layers),
            'last_adjustment_step': self.last_adjustment_step,
            'total_adjustments': len(self.adjustment_history),
            'success_rate': self.progressive_adjuster.get_success_rate(),
            'complexity_level': None
        }
        
        if self.complexity_indicators:
            status['complexity_level'] = self.complexity_indicators.get('complexity_level')
            status['overall_complexity'] = self.complexity_indicators.get('overall_complexity')
        
        # 添加统计信息
        status['insertion_statistics'] = self.insertion_manager.get_insertion_statistics()
        status['phase_statistics'] = self.progressive_adjuster.get_phase_statistics()
        
        return status
    
    def get_network_summary(self) -> Dict[str, Any]:
        """获取网络摘要信息"""
        life_layers = [layer for layer in self.network.layers 
                      if isinstance(layer, (LifeLinear, LifeConv2d))]
        
        total_neurons = sum(getattr(layer, 'out_features', 0) for layer in life_layers)
        
        return {
            'depth': len(self.network.layers),
            'life_layers': len(life_layers),
            'total_neurons': total_neurons,
            'adjustment_phase': self.progressive_adjuster.adjustment_phase.value
        }
    
    def reset_coordinator(self) -> None:
        """重置协调器状态"""
        self.health_evaluator.reset_history()
        self.insertion_manager.reset_statistics()
        self.progressive_adjuster.reset_statistics()
        self.complexity_analyzer.reset_history()
        
        self.adjustment_history.clear()
        self.current_step = 0
        self.last_adjustment_step = -1
        
        print("🔄 增强深度调整协调器已重置")
    
    def get_status_report(self) -> Dict[str, Any]:
        """
        获取状态报告（兼容传统协调器接口）
        
        返回:
            包含协调器状态信息的字典
        """
        from life_NN.models.layers import LifeLinear, LifeConv2d
        
        # 基本状态信息
        report = {
            'network_depth': len(list(self.network.children()) if hasattr(self.network, '_modules') else self.network.layers),
            'life_layers_count': sum(1 for layer in self.network.layers 
                                   if isinstance(layer, (LifeLinear, LifeConv2d))),
            'last_adjustment_step': self.last_adjustment_step,
            'total_adjustments': len(self.adjustment_history),
            'adjustment_phase': self.progressive_adjuster.adjustment_phase.value,
            'complexity_level': self.complexity_indicators.get('complexity_level') if self.complexity_indicators else 'unknown',
            'overall_complexity': self.complexity_indicators.get('overall_complexity') if self.complexity_indicators else 0.5
        }
        
        # 性能跟踪信息
        performance_tracker = {
            'structure_changes': len([h for h in self.adjustment_history if h.get('success', False)]),
            'successful_operations': len([h for h in self.adjustment_history if h.get('success', False)]),
            'failed_operations': len([h for h in self.adjustment_history if not h.get('success', False)])
        }
        report['performance_tracker'] = performance_tracker
        
        # 安全模式信息
        report['safety_mode'] = getattr(self, '_safety_mode', 'balanced')
        
        # 层级健康状态
        layer_status = {}
        for i, layer in enumerate(self.network.layers):
            if isinstance(layer, (LifeLinear, LifeConv2d)):
                # 获取层级健康评估
                try:
                    health_metrics = self.health_evaluator.evaluate_layer_health(i, layer)
                    layer_status[f'layer_{i}'] = {
                        'type': type(layer).__name__,
                        'overall_health': health_metrics.get('overall_health', 0.5),
                        'activity_health': health_metrics.get('activity_health', 0.5),
                        'info_flow_health': health_metrics.get('info_flow_health', 0.5),
                        'gradient_health': health_metrics.get('gradient_health', 0.5),
                        'stability_health': health_metrics.get('stability_health', 0.5),
                        'generalization_health': health_metrics.get('generalization_health', 0.5)
                    }
                except Exception:
                    # 如果评估失败，提供默认值
                    layer_status[f'layer_{i}'] = {
                        'type': type(layer).__name__,
                        'overall_health': 0.5,
                        'activity_health': 0.5,
                        'info_flow_health': 0.5,
                        'gradient_health': 0.5,
                        'stability_health': 0.5,
                        'generalization_health': 0.5
                    }
        
        report['layer_status'] = layer_status
        
        # 添加增强策略特有的信息
        report['enhanced_features'] = {
            'five_dimensional_evaluation': True,
            'task_complexity_analysis': self.complexity_indicators is not None,
            'progressive_adjustment': True,
            'adaptive_insertion': True,
            'insertion_statistics': self.insertion_manager.get_insertion_statistics() if hasattr(self.insertion_manager, 'get_insertion_statistics') else {},
            'phase_statistics': self.progressive_adjuster.get_phase_statistics() if hasattr(self.progressive_adjuster, 'get_phase_statistics') else {}
        }
        
        return report
    
    def print_warning_once(self, warning_msg: str, warning_key: str = None) -> None:
        """
        输出警告信息（带去重机制）
        
        参数:
            warning_msg: 警告消息
            warning_key: 警告键（用于去重，如果为None则使用warning_msg）
        """
        if warning_key is None:
            warning_key = warning_msg
            
        if warning_key not in self._warning_cache:
            print(f"⚠️ 层级动态变化警告: {warning_msg}")
            self._warning_cache.add(warning_key)
    
    def clear_warning_cache(self) -> None:
        """清空警告缓存（当网络结构发生变化时调用）"""
        self._warning_cache.clear()
        print("🔄 警告缓存已清空，重新监控层级状态")
