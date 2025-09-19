# -*- coding: utf-8 -*-
"""
生命神经网络进化协调功能组件
统一管理LNN技术的网络进化过程

功能特性：
1. 集成激进插入策略和任务自适应初始化
2. 动态调整进化策略（保守→平衡→激进）
3. 监控网络健康状态和进化效果
4. 提供完整的进化生命周期管理

注：本组件是生命神经网络技术的功能模块，不是独立技术

作者：DengLinWarehouse
版本：v1.0 - LNN进化协调功能
"""

from typing import Dict, List, Optional, Tuple, Any, Union
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import time
from collections import deque

from .aggressive_insertion_strategy import AggressiveInsertionStrategy
from .task_adaptive_initializer import TaskAdaptiveInitializer
from life_NN.models.layers.life_linear import LifeLinear
from life_NN.models.layers.life_conv import LifeConv2d


class EvolutionCoordinator:
    """进化协调器 - 统一管理网络进化过程"""
    
    def __init__(self, config: Optional[Dict] = None):
        """
        初始化进化协调器
        
        参数:
            config: 配置参数字典
        """
        self.config = config or {}
        
        # 初始化核心组件
        self.aggressive_strategy = AggressiveInsertionStrategy(config)
        self.adaptive_initializer = TaskAdaptiveInitializer()
        
        # 进化状态追踪
        self.evolution_history = deque(maxlen=100)  # 保留最近100次进化记录
        self.current_strategy = "conservative"  # 当前策略：conservative, balanced, aggressive
        self.strategy_switch_history = []
        
        # 性能监控
        self.performance_tracker = {
            'accuracy_history': deque(maxlen=50),
            'loss_history': deque(maxlen=50),
            'network_size_history': deque(maxlen=50),
            'evolution_events': []
        }
        
        # 策略切换阈值
        self.strategy_thresholds = {
            'conservative_to_balanced': {
                'min_stability': 0.95,
                'min_improvement': 0.02,
                'min_epochs': 10
            },
            'balanced_to_aggressive': {
                'min_stability': 0.90,
                'min_improvement': 0.01,
                'min_epochs': 15
            },
            'aggressive_to_balanced': {
                'max_instability': 0.15,
                'performance_decline': 0.05,
                'min_epochs': 5
            },
            'balanced_to_conservative': {
                'max_instability': 0.25,
                'performance_decline': 0.10,
                'min_epochs': 5
            }
        }
        
        print("🎯 进化协调器初始化完成")
    
    def initialize_adaptive_network(self,
                                  train_loader: DataLoader,
                                  task_type: str = "classification",
                                  force_poor_network: bool = False) -> Tuple[nn.Module, Dict[str, Any]]:
        """
        初始化自适应网络
        
        参数:
            train_loader: 训练数据加载器
            task_type: 任务类型
            force_poor_network: 是否强制创建"差网络"用于测试进化能力
        
        返回:
            (初始化的网络, 初始化配置)
        """
        print(f"🚀 开始初始化自适应网络 (任务类型: {task_type})")
        
        # 获取初始化配置
        init_config = self.adaptive_initializer.adaptive_network_initialization(
            train_loader, task_type
        )
        
        # 如果强制创建差网络，修改配置
        if force_poor_network:
            print("⚠️ 强制创建'差网络'用于测试进化能力")
            init_config = self._create_poor_network_config(init_config)
        
        # 创建网络
        network = self.adaptive_initializer.create_adaptive_network(init_config)
        
        # 设置初始进化策略
        self.current_strategy = init_config['evolution_config']['strategy_name']
        
        # 记录初始化信息
        self._record_initialization(network, init_config)
        
        print(f"✅ 自适应网络初始化完成")
        print(f"   网络类型: {init_config['architecture_config']['network_type']}")
        print(f"   初始深度: {init_config['architecture_config']['initial_depth']}")
        print(f"   初始策略: {self.current_strategy}")
        
        return network, init_config
    
    def _create_poor_network_config(self, original_config: Dict[str, Any]) -> Dict[str, Any]:
        """创建'差网络'配置用于测试进化能力"""
        poor_config = original_config.copy()
        
        # 故意设置较差的架构参数
        arch_config = poor_config['architecture_config']
        
        if arch_config['network_type'] == 'fully_connected':
            # 减少隐藏层宽度
            arch_config['hidden_dims'] = [max(16, dim // 4) for dim in arch_config['hidden_dims']]
            # 减少深度
            arch_config['initial_depth'] = max(2, arch_config['initial_depth'] - 2)
            arch_config['hidden_dims'] = arch_config['hidden_dims'][:arch_config['initial_depth']-1]
        
        elif arch_config['network_type'] == 'convolutional':
            # 减少卷积通道数
            arch_config['conv_channels'] = [max(8, ch // 4) for ch in arch_config['conv_channels']]
            # 减少全连接层宽度
            arch_config['fc_hidden_dim'] = max(32, arch_config['fc_hidden_dim'] // 4)
        
        # 设置更激进的生命参数（更容易死亡）
        evo_config = poor_config['evolution_config']
        evo_config['life_params']['life_init'] = 1.0  # 较低的初始生命值
        evo_config['life_params']['death_threshold'] = 0.2  # 较高的死亡阈值
        evo_config['life_params']['life_decay'] = 0.005  # 较快的生命衰减
        
        # 强制使用激进策略
        evo_config['strategy_name'] = 'aggressive'
        
        # 降低救援模式阈值，更容易触发
        rescue_config = poor_config['rescue_config']
        rescue_config['activation_threshold'] = 0.6
        rescue_config['accuracy_threshold'] = 0.2
        
        print("📉 已创建'差网络'配置:")
        print(f"   隐藏层维度缩减至原来的1/4")
        print(f"   生命参数设置为易死亡模式")
        print(f"   救援模式阈值降低")
        
        return poor_config
    
    def coordinate_evolution_step(self,
                                network: nn.Module,
                                training_metrics: Dict[str, float],
                                current_epoch: int,
                                optimizer: Optional[torch.optim.Optimizer] = None) -> Dict[str, Any]:
        """
        协调单步进化过程
        
        参数:
            network: 目标网络
            training_metrics: 训练指标
            current_epoch: 当前epoch
            optimizer: 优化器（可选）
        
        返回:
            进化结果字典
        """
        evolution_result = {
            'strategy_changed': False,
            'insertions_made': [],
            'network_modified': False,
            'rescue_mode_activated': False,
            'performance_summary': {}
        }
        
        # 1. 更新性能追踪
        self._update_performance_tracking(training_metrics)
        
        # 2. 评估网络健康状况
        health_scores = self.aggressive_strategy.evaluate_network_health(
            network, training_metrics
        )
        
        # 3. 检查是否需要切换策略
        strategy_changed, new_strategy = self._check_strategy_switch(
            health_scores, training_metrics, current_epoch
        )
        
        if strategy_changed:
            self.current_strategy = new_strategy
            evolution_result['strategy_changed'] = True
            evolution_result['new_strategy'] = new_strategy
            print(f"🔄 进化策略切换: {new_strategy}")
        
        # 4. 寻找插入机会
        insertion_opportunities = self.aggressive_strategy.find_insertion_opportunities(
            network, health_scores, training_metrics
        )
        
        # 5. 执行插入操作
        if insertion_opportunities:
            insertions_made = self._execute_insertions(
                network, insertion_opportunities, optimizer
            )
            
            evolution_result['insertions_made'] = insertions_made
            evolution_result['network_modified'] = len(insertions_made) > 0
            
            if insertions_made:
                print(f"🌱 执行了 {len(insertions_made)} 次层级插入")
        
        # 6. 检查救援模式状态
        evolution_result['rescue_mode_activated'] = self.aggressive_strategy.rescue_mode_active
        
        # 7. 更新进化历史
        self._update_evolution_history(evolution_result, health_scores, training_metrics)
        
        # 8. 生成性能摘要
        evolution_result['performance_summary'] = self._generate_performance_summary(
            health_scores, training_metrics
        )
        
        return evolution_result
    
    def _update_performance_tracking(self, training_metrics: Dict[str, float]):
        """更新性能追踪"""
        self.performance_tracker['accuracy_history'].append(
            training_metrics.get('accuracy', 0.0)
        )
        self.performance_tracker['loss_history'].append(
            training_metrics.get('loss', float('inf'))
        )
        
        # 更新网络状态到激进策略
        self.aggressive_strategy.update_network_state(training_metrics)
    
    def _check_strategy_switch(self,
                              health_scores: Dict[str, float],
                              training_metrics: Dict[str, float],
                              current_epoch: int) -> Tuple[bool, str]:
        """检查是否需要切换进化策略"""
        current_strategy = self.current_strategy
        
        # 计算训练稳定性
        stability = self._calculate_training_stability()
        
        # 计算性能改善
        improvement = self._calculate_performance_improvement()
        
        # 检查各种切换条件
        if current_strategy == "conservative":
            thresholds = self.strategy_thresholds['conservative_to_balanced']
            if (stability >= thresholds['min_stability'] and 
                improvement >= thresholds['min_improvement'] and
                current_epoch >= thresholds['min_epochs']):
                return True, "balanced"
        
        elif current_strategy == "balanced":
            # 检查是否应该切换到激进模式
            aggressive_thresholds = self.strategy_thresholds['balanced_to_aggressive']
            if (stability >= aggressive_thresholds['min_stability'] and 
                improvement >= aggressive_thresholds['min_improvement'] and
                current_epoch >= aggressive_thresholds['min_epochs']):
                return True, "aggressive"
            
            # 检查是否应该退回保守模式
            conservative_thresholds = self.strategy_thresholds['balanced_to_conservative']
            instability = 1.0 - stability
            performance_decline = -improvement if improvement < 0 else 0
            
            if (instability >= conservative_thresholds['max_instability'] or
                performance_decline >= conservative_thresholds['performance_decline']):
                return True, "conservative"
        
        elif current_strategy == "aggressive":
            # 检查是否应该退回平衡模式
            thresholds = self.strategy_thresholds['aggressive_to_balanced']
            instability = 1.0 - stability
            performance_decline = -improvement if improvement < 0 else 0
            
            if (instability >= thresholds['max_instability'] or
                performance_decline >= thresholds['performance_decline']):
                return True, "balanced"
        
        return False, current_strategy
    
    def _calculate_training_stability(self) -> float:
        """计算训练稳定性"""
        if len(self.performance_tracker['loss_history']) < 5:
            return 0.5  # 默认中等稳定性
        
        recent_losses = list(self.performance_tracker['loss_history'])[-10:]
        
        # 计算损失的变异系数
        mean_loss = sum(recent_losses) / len(recent_losses)
        if mean_loss == 0:
            return 1.0
        
        variance = sum((loss - mean_loss) ** 2 for loss in recent_losses) / len(recent_losses)
        cv = (variance ** 0.5) / mean_loss  # 变异系数
        
        # 变异系数越小，稳定性越高
        stability = max(0.0, 1.0 - cv)
        return min(1.0, stability)
    
    def _calculate_performance_improvement(self) -> float:
        """计算性能改善"""
        accuracy_history = list(self.performance_tracker['accuracy_history'])
        
        if len(accuracy_history) < 10:
            return 0.0
        
        # 比较最近5次和之前5次的平均准确率
        recent_avg = sum(accuracy_history[-5:]) / 5
        previous_avg = sum(accuracy_history[-10:-5]) / 5
        
        improvement = recent_avg - previous_avg
        return improvement
    
    def _execute_insertions(self,
                           network: nn.Module,
                           opportunities: List[Dict],
                           optimizer: Optional[torch.optim.Optimizer]) -> List[Dict]:
        """执行层级插入操作"""
        insertions_made = []
        
        for opportunity in opportunities:
            try:
                # 创建新层
                template = opportunity['template']
                new_layer = template['create_layer'](
                    opportunity['prev_layer'], 
                    opportunity['next_layer']
                )
                
                # 插入新层到网络中
                success = self._insert_layer_into_network(
                    network, opportunity['position'], new_layer
                )
                
                if success:
                    insertion_record = {
                        'position': opportunity['position'],
                        'strategy': opportunity['strategy'],
                        'score': opportunity['score'],
                        'layer_type': type(new_layer).__name__,
                        'rescue_mode': opportunity['rescue_mode'],
                        'timestamp': time.time()
                    }
                    
                    insertions_made.append(insertion_record)
                    
                    # 如果有优化器，需要更新优化器状态
                    if optimizer is not None:
                        self._update_optimizer_for_new_layer(optimizer, new_layer)
                
            except Exception as e:
                print(f"⚠️ 层级插入失败: {e}")
                continue
        
        return insertions_made
    
    def _insert_layer_into_network(self, network: nn.Module, position: int, new_layer: nn.Module) -> bool:
        """将新层插入到网络中"""
        try:
            # 这里需要根据具体的网络结构实现插入逻辑
            # 由于不同的网络结构差异很大，这里提供一个通用的框架
            
            if hasattr(network, 'layers') and isinstance(network.layers, nn.ModuleList):
                # 对于LifeSequential类型的网络
                network.layers.insert(position, new_layer)
                return True
            elif hasattr(network, 'features') and isinstance(network.features, nn.Sequential):
                # 对于具有features属性的网络
                features_list = list(network.features.children())
                features_list.insert(position, new_layer)
                network.features = nn.Sequential(*features_list)
                return True
            else:
                print(f"⚠️ 不支持的网络结构类型: {type(network)}")
                return False
                
        except Exception as e:
            print(f"⚠️ 插入层失败: {e}")
            return False
    
    def _update_optimizer_for_new_layer(self, optimizer: torch.optim.Optimizer, new_layer: nn.Module):
        """为新层更新优化器状态"""
        try:
            # 将新层的参数添加到优化器中
            new_params = list(new_layer.parameters())
            if new_params:
                # 为新参数创建参数组
                optimizer.add_param_group({'params': new_params})
                print(f"✅ 已将新层参数添加到优化器")
        except Exception as e:
            print(f"⚠️ 更新优化器失败: {e}")
    
    def _update_evolution_history(self,
                                 evolution_result: Dict[str, Any],
                                 health_scores: Dict[str, float],
                                 training_metrics: Dict[str, float]):
        """更新进化历史"""
        history_entry = {
            'timestamp': time.time(),
            'strategy': self.current_strategy,
            'health_scores': health_scores.copy(),
            'training_metrics': training_metrics.copy(),
            'evolution_result': evolution_result.copy()
        }
        
        self.evolution_history.append(history_entry)
    
    def _generate_performance_summary(self,
                                    health_scores: Dict[str, float],
                                    training_metrics: Dict[str, float]) -> Dict[str, Any]:
        """生成性能摘要"""
        summary = {
            'current_strategy': self.current_strategy,
            'overall_health': health_scores.get('overall_health', 0.0),
            'current_accuracy': training_metrics.get('accuracy', 0.0),
            'current_loss': training_metrics.get('loss', float('inf')),
            'rescue_mode_active': self.aggressive_strategy.rescue_mode_active,
            'training_stability': self._calculate_training_stability(),
            'performance_improvement': self._calculate_performance_improvement()
        }
        
        # 添加历史趋势
        if len(self.performance_tracker['accuracy_history']) >= 5:
            recent_accuracies = list(self.performance_tracker['accuracy_history'])[-5:]
            summary['accuracy_trend'] = 'improving' if recent_accuracies[-1] > recent_accuracies[0] else 'declining'
        else:
            summary['accuracy_trend'] = 'unknown'
        
        return summary
    
    def get_evolution_statistics(self) -> Dict[str, Any]:
        """获取进化统计信息"""
        stats = {
            'total_evolution_steps': len(self.evolution_history),
            'current_strategy': self.current_strategy,
            'strategy_switches': len(self.strategy_switch_history),
            'rescue_mode_activations': sum(1 for entry in self.evolution_history 
                                         if entry['evolution_result'].get('rescue_mode_activated', False)),
            'total_insertions': sum(len(entry['evolution_result'].get('insertions_made', [])) 
                                  for entry in self.evolution_history),
            'performance_tracker': {
                'accuracy_history_length': len(self.performance_tracker['accuracy_history']),
                'loss_history_length': len(self.performance_tracker['loss_history']),
                'current_accuracy': list(self.performance_tracker['accuracy_history'])[-1] 
                                  if self.performance_tracker['accuracy_history'] else 0.0,
                'current_loss': list(self.performance_tracker['loss_history'])[-1] 
                              if self.performance_tracker['loss_history'] else float('inf')
            }
        }
        
        # 添加策略使用统计
        strategy_usage = {'conservative': 0, 'balanced': 0, 'aggressive': 0}
        for entry in self.evolution_history:
            strategy = entry.get('strategy', 'unknown')
            if strategy in strategy_usage:
                strategy_usage[strategy] += 1
        
        stats['strategy_usage'] = strategy_usage
        
        return stats
    
    def _record_initialization(self, network: nn.Module, init_config: Dict[str, Any]):
        """记录初始化信息"""
        # 计算初始网络大小
        total_params = sum(p.numel() for p in network.parameters())
        
        init_record = {
            'timestamp': time.time(),
            'network_type': init_config['architecture_config']['network_type'],
            'initial_depth': init_config['architecture_config']['initial_depth'],
            'total_parameters': total_params,
            'complexity_level': init_config['complexity_analysis']['complexity_level'],
            'initial_strategy': init_config['evolution_config']['strategy_name']
        }
        
        self.performance_tracker['evolution_events'].append({
            'type': 'initialization',
            'data': init_record
        })
        
        print(f"📊 网络初始化记录:")
        print(f"   总参数量: {total_params:,}")
        print(f"   复杂度等级: {init_config['complexity_analysis']['complexity_level']}")
    
    def export_evolution_report(self) -> Dict[str, Any]:
        """导出完整的进化报告"""
        report = {
            'summary': self.get_evolution_statistics(),
            'evolution_history': list(self.evolution_history),
            'performance_tracking': {
                'accuracy_history': list(self.performance_tracker['accuracy_history']),
                'loss_history': list(self.performance_tracker['loss_history']),
                'network_size_history': list(self.performance_tracker['network_size_history'])
            },
            'strategy_configuration': {
                'current_strategy': self.current_strategy,
                'strategy_thresholds': self.strategy_thresholds,
                'aggressive_strategy_stats': self.aggressive_strategy.get_strategy_statistics()
            },
            'recommendations': self._generate_recommendations()
        }
        
        return report
    
    def _generate_recommendations(self) -> List[str]:
        """生成优化建议"""
        recommendations = []
        
        stats = self.get_evolution_statistics()
        
        # 基于统计信息生成建议
        if stats['rescue_mode_activations'] > stats['total_evolution_steps'] * 0.3:
            recommendations.append("救援模式激活频繁，建议检查初始网络设计或降低任务复杂度")
        
        if stats['total_insertions'] == 0:
            recommendations.append("未发生层级插入，建议降低插入阈值或检查插入条件")
        
        if stats['strategy_switches'] == 0 and len(self.evolution_history) > 20:
            recommendations.append("策略未发生切换，建议调整策略切换阈值")
        
        # 基于性能趋势生成建议
        if len(self.performance_tracker['accuracy_history']) >= 10:
            recent_trend = self._calculate_performance_improvement()
            if recent_trend < -0.05:
                recommendations.append("性能持续下降，建议激活救援模式或重新初始化网络")
            elif recent_trend > 0.1:
                recommendations.append("性能改善显著，可以尝试更激进的进化策略")
        
        if not recommendations:
            recommendations.append("网络进化状态良好，继续当前策略")
        
        return recommendations
