# -*- coding: utf-8 -*-
"""
深度优化策略 - CIFAR-100准确率提升专用

针对CIFAR-100任务准确率停滞在66%左右的问题，专门设计的深度优化策略。
解决网络深度调整不足、过度拓宽网络宽度的核心问题。

功能特点：
1. 强制深度优先策略 - 优先增加网络深度而非宽度
2. 动态阶段升级机制 - 自适应调整策略激进程度
3. 梯度流监控 - 确保深层网络梯度传播质量
4. 准确率驱动插层 - 基于准确率停滞自动触发深度增加

作者：Aether Code
创建日期：2025年9月30日
基于：生命神经网络技术文档3.0.md 第6章 层级动态调整技术
"""

from typing import Dict, List, Optional, Any, Tuple
import torch
import torch.nn as nn
import numpy as np
from enum import Enum
from dataclasses import dataclass

from life_NN.models.layers import LifeLinear, LifeConv2d, LifeSequential
from .progressive_adjustment import AdjustmentPhase, ProgressiveDepthAdjustment


@dataclass
class DepthOptimizationConfig:
    """深度优化配置类"""
    # 深度优先策略参数
    depth_priority_factor: float = 0.9          # 深度优先因子 优先深度的程度
    max_depth_target: int = 15                  # 最大深度目标 网络最大深度限制
    min_depth_target: int = 8                   # 最小深度目标 网络最小深度要求
    width_growth_threshold: float = 0.3         # 宽度增长阈值 深度不足时限制宽度增长
    
    # 准确率驱动参数
    accuracy_stagnation_threshold: float = 0.005 # 准确率停滞阈值 连续改善小于此值触发深度增加
    accuracy_monitor_window: int = 10           # 准确率监控窗口 监控最近N个epoch
    force_depth_threshold: float = 0.65         # 强制深度阈值 准确率低于此值强制增加深度
    
    # 梯度流监控参数
    gradient_flow_threshold: float = 0.01       # 梯度流阈值 梯度流低于此值增加残差连接
    gradient_monitor_layers: int = 5            # 梯度监控层数 监控最深N层的梯度
    
    # 层级插入策略参数
    preferred_insertion_positions: List[str] = None  # 首选插入位置 middle,deep,shallow
    residual_connection_probability: float = 0.8    # 残差连接概率 新插入层建立残差连接的概率
    
    def __post_init__(self):
        if self.preferred_insertion_positions is None:
            self.preferred_insertion_positions = ["deep", "middle"]


class DepthOptimizationStrategy:
    """深度优化策略核心类"""
    
    def __init__(self, 
                 network: LifeSequential,
                 config: DepthOptimizationConfig = None,
                 task_type: str = "cifar100"):
        """
        初始化深度优化策略
        
        参数:
            network: 生命神经网络
            config: 深度优化配置
            task_type: 任务类型，用于特定优化
        """
        self.network = network
        self.config = config or DepthOptimizationConfig()
        self.task_type = task_type
        
        # 渐进式调整策略增强版
        self.progressive_adjustment = ProgressiveDepthAdjustment(
            network=network,
            initial_phase=AdjustmentPhase.BALANCED,  # 直接从平衡阶段开始
            enable_auto_progression=True
        )
        
        # 重新配置更激进的阶段转换条件
        self._configure_aggressive_transitions()
        
        # 状态跟踪
        self.accuracy_history = []              # 准确率历史
        self.depth_change_history = []          # 深度变化历史
        self.gradient_flow_history = []         # 梯度流历史
        self.insertion_attempts = 0             # 插入尝试次数
        self.successful_insertions = 0          # 成功插入次数
        
        # 监控状态
        self.last_significant_accuracy_gain = 0  # 最后一次显著准确率提升的步数
        self.stagnation_counter = 0               # 停滞计数器
        
        print(f"🎯 深度优化策略初始化完成")
        print(f"   目标深度范围: {self.config.min_depth_target}-{self.config.max_depth_target}")
        print(f"   深度优先因子: {self.config.depth_priority_factor}")
        print(f"   当前网络深度: {len(network.layers)}")
    
    def _configure_aggressive_transitions(self):
        """配置更激进的阶段转换条件"""
        # 重新配置阶段转换条件，使其更容易升级
        self.progressive_adjustment.phase_transition_criteria = {
            'conservative_to_balanced': {
                'min_training_steps': 300,          # 大幅减少等待时间
                'stability_threshold': 0.85,        # 降低稳定性要求
                'performance_improvement': 0.005,   # 降低性能提升要求
                'consistency_periods': 2            # 减少一致性周期
            },
            'balanced_to_aggressive': {
                'min_training_steps': 600,          # 减少等待时间
                'stability_threshold': 0.80,        # 进一步降低稳定性要求
                'performance_improvement': 0.003,   # 进一步降低性能提升要求
                'consistency_periods': 2            # 减少一致性周期
            }
        }
        
        print("🔧 已配置激进的阶段转换条件")
    
    def step(self, 
             current_step: int,
             current_accuracy: float,
             train_loss: float,
             val_loss: Optional[float] = None,
             optimizer: Optional[torch.optim.Optimizer] = None) -> Dict[str, Any]:
        """
        执行一步深度优化策略
        
        参数:
            current_step: 当前训练步数
            current_accuracy: 当前准确率
            train_loss: 训练损失
            val_loss: 验证损失
            optimizer: 优化器（用于状态迁移）
        
        返回:
            优化结果字典
        """
        result = {
            'step': current_step,
            'current_depth': len(self.network.layers),
            'current_accuracy': current_accuracy,
            'actions_taken': [],
            'depth_changed': False,
            'strategy_phase': self.progressive_adjustment.adjustment_phase.value,
            'recommendations': []
        }
        
        try:
            # 1. 更新历史记录
            self._update_history(current_step, current_accuracy, train_loss)
            
            # 2. 更新渐进式策略状态
            stability = self._calculate_training_stability()
            phase_changed = self.progressive_adjustment.update_training_state(
                current_step, current_accuracy, stability
            )
            
            if phase_changed:
                result['actions_taken'].append(f"策略升级到: {self.progressive_adjustment.adjustment_phase.value}")
                print(f"🔄 深度优化策略升级: {self.progressive_adjustment.adjustment_phase.value}")
            
            # 3. 检查是否需要深度优化
            should_optimize, reasons = self._should_perform_depth_optimization(
                current_step, current_accuracy
            )
            
            if should_optimize:
                # 4. 执行深度优化
                optimization_result = self._execute_depth_optimization(
                    current_step, reasons, optimizer
                )
                
                result['actions_taken'].extend(optimization_result['actions'])
                result['depth_changed'] = optimization_result['depth_changed']
                
                if optimization_result['depth_changed']:
                    result['new_depth'] = len(self.network.layers)
                    self.depth_change_history.append({
                        'step': current_step,
                        'old_depth': result['current_depth'],
                        'new_depth': result['new_depth'],
                        'reasons': reasons
                    })
            
            # 5. 监控梯度流
            gradient_analysis = self._analyze_gradient_flow()
            if gradient_analysis['needs_attention']:
                result['recommendations'].extend(gradient_analysis['recommendations'])
            
            # 6. 生成策略建议
            strategy_advice = self._generate_strategy_advice(current_accuracy)
            result['recommendations'].extend(strategy_advice)
            
        except Exception as e:
            result['error'] = str(e)
            print(f"深度优化策略执行失败: {e}")
        
        return result
    
    def _update_history(self, current_step: int, accuracy: float, train_loss: float):
        """更新历史记录"""
        self.accuracy_history.append({
            'step': current_step,
            'accuracy': accuracy,
            'loss': train_loss
        })
        
        # 保持历史长度
        if len(self.accuracy_history) > 50:
            self.accuracy_history = self.accuracy_history[-50:]
    
    def _calculate_training_stability(self) -> float:
        """计算训练稳定性"""
        if len(self.accuracy_history) < 5:
            return 1.0  # 数据不足时假设稳定
        
        recent_accuracies = [h['accuracy'] for h in self.accuracy_history[-5:]]
        recent_losses = [h['loss'] for h in self.accuracy_history[-5:]]
        
        # 基于准确率和损失的方差计算稳定性
        acc_variance = np.var(recent_accuracies)
        loss_variance = np.var(recent_losses)
        
        # 稳定性分数 (0-1，1表示非常稳定)
        stability = 1.0 / (1.0 + acc_variance * 10 + loss_variance * 0.1)
        return min(stability, 1.0)
    
    def _should_perform_depth_optimization(self, 
                                         current_step: int, 
                                         current_accuracy: float) -> Tuple[bool, List[str]]:
        """判断是否需要进行深度优化"""
        reasons = []
        
        # 1. 检查准确率停滞
        if self._is_accuracy_stagnating():
            reasons.append("accuracy_stagnation")
        
        # 2. 检查准确率过低
        if current_accuracy < self.config.force_depth_threshold:
            reasons.append("accuracy_too_low")
        
        # 3. 检查网络深度不足
        current_depth = len(self.network.layers)
        if current_depth < self.config.min_depth_target:
            reasons.append("insufficient_depth")
        
        # 4. 检查是否满足策略条件
        phase_params = self.progressive_adjustment.get_adjustment_parameters()
        if (current_step % phase_params.get('layer_change_cooldown', 100)) == 0:
            reasons.append("periodic_check")
        
        # 5. 检查梯度流问题
        if self._has_gradient_flow_issues():
            reasons.append("gradient_flow_issues")
        
        should_optimize = len(reasons) > 0
        return should_optimize, reasons
    
    def _is_accuracy_stagnating(self) -> bool:
        """检查准确率是否停滞"""
        if len(self.accuracy_history) < self.config.accuracy_monitor_window:
            return False
        
        recent_accuracies = [h['accuracy'] for h in self.accuracy_history[-self.config.accuracy_monitor_window:]]
        
        # 计算最近窗口内的准确率改善
        max_improvement = max(recent_accuracies) - min(recent_accuracies)
        
        is_stagnating = max_improvement < self.config.accuracy_stagnation_threshold
        
        if is_stagnating:
            self.stagnation_counter += 1
            print(f"⚠️ 检测到准确率停滞: 最近{self.config.accuracy_monitor_window}次改善仅{max_improvement:.4f}")
        else:
            self.stagnation_counter = 0
        
        return is_stagnating
    
    def _has_gradient_flow_issues(self) -> bool:
        """检查是否存在梯度流问题"""
        try:
            # 检查网络最深几层的梯度
            deep_layers = self.network.layers[-self.config.gradient_monitor_layers:]
            
            for layer in deep_layers:
                if hasattr(layer, 'weight') and layer.weight.grad is not None:
                    grad_norm = layer.weight.grad.norm().item()
                    if grad_norm < self.config.gradient_flow_threshold:
                        return True
            
            return False
        except Exception as e:
            print(f"梯度流检查失败: {e}")
            return False
    
    def _execute_depth_optimization(self, 
                                  current_step: int, 
                                  reasons: List[str],
                                  optimizer: Optional[torch.optim.Optimizer]) -> Dict[str, Any]:
        """执行深度优化"""
        result = {
            'depth_changed': False,
            'actions': []
        }
        
        current_depth = len(self.network.layers)
        
        # 根据原因确定优化策略
        if "accuracy_too_low" in reasons or "accuracy_stagnation" in reasons:
            # 准确率问题 -> 强制增加深度
            insertion_result = self._force_depth_insertion()
            if insertion_result['success']:
                result['depth_changed'] = True
                result['actions'].append(f"强制深度插入: {insertion_result['position']}")
                print(f"🚀 强制深度插入成功 (准确率驱动): 深度 {current_depth} -> {len(self.network.layers)}")
        
        elif "insufficient_depth" in reasons:
            # 深度不足 -> 智能深度插入
            insertion_result = self._intelligent_depth_insertion()
            if insertion_result['success']:
                result['depth_changed'] = True
                result['actions'].append(f"智能深度插入: {insertion_result['position']}")
                print(f"📈 智能深度插入成功: 深度 {current_depth} -> {len(self.network.layers)}")
        
        elif "gradient_flow_issues" in reasons:
            # 梯度流问题 -> 插入残差层
            insertion_result = self._insert_residual_enhancement()
            if insertion_result['success']:
                result['depth_changed'] = True
                result['actions'].append(f"残差增强插入: {insertion_result['position']}")
                print(f"🔗 残差增强插入成功: 深度 {current_depth} -> {len(self.network.layers)}")
        
        # 更新统计
        self.insertion_attempts += 1
        if result['depth_changed']:
            self.successful_insertions += 1
        
        return result
    
    def _force_depth_insertion(self) -> Dict[str, Any]:
        """强制深度插入 - 针对准确率停滞问题"""
        try:
            # 选择最优插入位置 (深层优先)
            optimal_position = self._find_optimal_insertion_position("deep")
            
            # 创建新的生命线性层
            prev_layer = self.network.layers[optimal_position - 1]
            
            # 确定层的输出维度
            if hasattr(prev_layer, 'out_features'):
                prev_output_dim = prev_layer.out_features
            elif hasattr(prev_layer, 'out_channels'):
                prev_output_dim = prev_layer.out_channels
            else:
                return {'success': False, 'error': 'Cannot determine previous layer output dimension'}
            
            # 创建新层 (维度逐渐减少以提取更抽象特征)
            new_layer_dim = max(prev_output_dim // 2, 64)  # 至少保留64个神经元
            
            new_layer = LifeLinear(
                in_features=prev_output_dim,
                out_features=new_layer_dim,
                life_init=3.0,  # 给新层更高的初始生命值
                death_threshold=1.0,
                life_decay=5e-4
            )
            
            # 插入新层
            self.network.layers.insert(optimal_position, new_layer)
            self.network.layers.insert(optimal_position + 1, nn.ReLU(inplace=True))
            
            # 调整下一层的输入维度
            self._adjust_next_layer_input(optimal_position + 2, new_layer_dim)
            
            return {'success': True, 'position': optimal_position, 'new_dim': new_layer_dim}
            
        except Exception as e:
            return {'success': False, 'error': str(e)}
    
    def _intelligent_depth_insertion(self) -> Dict[str, Any]:
        """智能深度插入 - 基于网络分析"""
        try:
            # 分析网络结构，找到最佳插入点
            analysis = self._analyze_network_bottlenecks()
            optimal_position = analysis.get('best_insertion_position', len(self.network.layers) // 2)
            
            # 获取插入位置的上下文
            context = self._get_insertion_context(optimal_position)
            
            # 创建适合的新层
            new_layer = self._create_context_aware_layer(context)
            
            # 执行插入
            self.network.layers.insert(optimal_position, new_layer)
            if not isinstance(self.network.layers[optimal_position + 1], (nn.ReLU, nn.GELU, nn.LeakyReLU)):
                self.network.layers.insert(optimal_position + 1, nn.ReLU(inplace=True))
            
            # 调整连接
            self._adjust_next_layer_input(optimal_position + 2, new_layer.out_features)
            
            return {'success': True, 'position': optimal_position}
            
        except Exception as e:
            return {'success': False, 'error': str(e)}
    
    def _insert_residual_enhancement(self) -> Dict[str, Any]:
        """插入残差增强层 - 改善梯度流"""
        try:
            # 在深层区域插入残差连接
            deep_position = int(len(self.network.layers) * 0.7)  # 70%深度处
            
            # 创建具有残差连接的层
            prev_layer = self.network.layers[deep_position - 1]
            prev_output_dim = getattr(prev_layer, 'out_features', getattr(prev_layer, 'out_channels', 256))
            
            # 创建残差块
            residual_layer = LifeLinear(
                in_features=prev_output_dim,
                out_features=prev_output_dim,  # 保持维度不变以支持残差连接
                life_init=2.5,
                death_threshold=0.8,  # 较低的死亡阈值以保持活跃
                life_decay=3e-4
            )
            
            # 插入层和激活函数
            self.network.layers.insert(deep_position, residual_layer)
            self.network.layers.insert(deep_position + 1, nn.ReLU(inplace=True))
            
            return {'success': True, 'position': deep_position}
            
        except Exception as e:
            return {'success': False, 'error': str(e)}
    
    def _find_optimal_insertion_position(self, preference: str) -> int:
        """找到最优插入位置"""
        network_length = len(self.network.layers)
        
        if preference == "deep":
            # 深层插入 (70-90%位置)
            return int(network_length * np.random.uniform(0.7, 0.9))
        elif preference == "middle":
            # 中层插入 (40-60%位置)
            return int(network_length * np.random.uniform(0.4, 0.6))
        elif preference == "shallow":
            # 浅层插入 (10-30%位置)
            return int(network_length * np.random.uniform(0.1, 0.3))
        else:
            # 随机位置
            return int(network_length * np.random.uniform(0.3, 0.8))
    
    def _analyze_network_bottlenecks(self) -> Dict[str, Any]:
        """分析网络瓶颈"""
        analysis = {
            'bottleneck_positions': [],
            'best_insertion_position': len(self.network.layers) // 2,
            'dimension_changes': []
        }
        
        try:
            prev_dim = None
            for i, layer in enumerate(self.network.layers):
                if hasattr(layer, 'in_features') and hasattr(layer, 'out_features'):
                    current_dim = layer.out_features
                    
                    if prev_dim is not None:
                        compression_ratio = prev_dim / current_dim if current_dim > 0 else float('inf')
                        if compression_ratio > 2.0:  # 压缩比过大，可能是瓶颈
                            analysis['bottleneck_positions'].append(i)
                    
                    analysis['dimension_changes'].append({
                        'layer_idx': i,
                        'input_dim': layer.in_features,
                        'output_dim': layer.out_features
                    })
                    
                    prev_dim = current_dim
            
            # 如果发现瓶颈，在瓶颈前插入
            if analysis['bottleneck_positions']:
                analysis['best_insertion_position'] = max(0, analysis['bottleneck_positions'][0] - 1)
        
        except Exception as e:
            print(f"网络瓶颈分析失败: {e}")
        
        return analysis
    
    def _get_insertion_context(self, position: int) -> Dict[str, Any]:
        """获取插入位置的上下文信息"""
        context = {
            'position': position,
            'prev_layer': None,
            'next_layer': None,
            'prev_dim': None,
            'next_dim': None
        }
        
        try:
            if position > 0:
                context['prev_layer'] = self.network.layers[position - 1]
                context['prev_dim'] = getattr(context['prev_layer'], 'out_features', 
                                            getattr(context['prev_layer'], 'out_channels', None))
            
            if position < len(self.network.layers):
                context['next_layer'] = self.network.layers[position]
                context['next_dim'] = getattr(context['next_layer'], 'in_features',
                                            getattr(context['next_layer'], 'in_channels', None))
        
        except Exception as e:
            print(f"获取插入上下文失败: {e}")
        
        return context
    
    def _create_context_aware_layer(self, context: Dict[str, Any]) -> LifeLinear:
        """创建上下文感知的新层"""
        prev_dim = context.get('prev_dim', 256)
        next_dim = context.get('next_dim', 128)
        
        # 选择合适的中间维度
        if prev_dim and next_dim:
            # 几何平均作为中间维度
            intermediate_dim = int(np.sqrt(prev_dim * next_dim))
        else:
            intermediate_dim = prev_dim // 2 if prev_dim else 256
        
        # 确保维度合理
        intermediate_dim = max(intermediate_dim, 32)  # 最小32
        intermediate_dim = min(intermediate_dim, 1024)  # 最大1024
        
        return LifeLinear(
            in_features=prev_dim,
            out_features=intermediate_dim,
            life_init=2.8,
            death_threshold=1.2,
            life_decay=6e-4
        )
    
    def _adjust_next_layer_input(self, next_position: int, new_input_dim: int):
        """调整下一层的输入维度"""
        try:
            if next_position < len(self.network.layers):
                next_layer = self.network.layers[next_position]
                
                # 跳过激活函数层
                while (next_position < len(self.network.layers) and 
                       isinstance(next_layer, (nn.ReLU, nn.GELU, nn.LeakyReLU, nn.Dropout))):
                    next_position += 1
                    if next_position < len(self.network.layers):
                        next_layer = self.network.layers[next_position]
                    else:
                        return
                
                if isinstance(next_layer, LifeLinear):
                    # 创建新的层来替换
                    new_next_layer = LifeLinear(
                        in_features=new_input_dim,
                        out_features=next_layer.out_features,
                        life_init=next_layer.life_init_default if hasattr(next_layer, 'life_init_default') else 1.0,
                        death_threshold=next_layer.death_threshold,
                        life_decay=next_layer.life_decay
                    )
                    
                    # 复制权重（如果可能）
                    if new_input_dim <= next_layer.in_features:
                        with torch.no_grad():
                            new_next_layer.weight.data[:, :new_input_dim] = next_layer.weight.data[:, :new_input_dim]
                            if next_layer.bias is not None:
                                new_next_layer.bias.data.copy_(next_layer.bias.data)
                    
                    # 替换层
                    self.network.layers[next_position] = new_next_layer
        
        except Exception as e:
            print(f"调整下一层输入维度失败: {e}")
    
    def _analyze_gradient_flow(self) -> Dict[str, Any]:
        """分析梯度流状况"""
        analysis = {
            'needs_attention': False,
            'recommendations': [],
            'gradient_norms': []
        }
        
        try:
            for i, layer in enumerate(self.network.layers):
                if hasattr(layer, 'weight') and layer.weight.grad is not None:
                    grad_norm = layer.weight.grad.norm().item()
                    analysis['gradient_norms'].append({
                        'layer_idx': i,
                        'grad_norm': grad_norm
                    })
                    
                    if grad_norm < self.config.gradient_flow_threshold:
                        analysis['needs_attention'] = True
                        analysis['recommendations'].append(
                            f"Layer {i}: 梯度范数过小 ({grad_norm:.6f})，建议添加残差连接"
                        )
        
        except Exception as e:
            print(f"梯度流分析失败: {e}")
        
        return analysis
    
    def _generate_strategy_advice(self, current_accuracy: float) -> List[str]:
        """生成策略建议"""
        advice = []
        
        current_depth = len(self.network.layers)
        success_rate = self.successful_insertions / max(self.insertion_attempts, 1)
        
        # 基于当前状态给出建议
        if current_accuracy < 0.5:
            advice.append("准确率过低，建议启用激进式进化模式")
        elif current_accuracy < 0.65:
            advice.append("准确率偏低，建议增加网络深度")
        elif current_depth < self.config.min_depth_target:
            advice.append(f"网络深度不足 ({current_depth}/{self.config.min_depth_target})，建议增加层数")
        
        if success_rate < 0.5:
            advice.append("层插入成功率偏低，建议调整插入策略")
        
        if self.stagnation_counter > 5:
            advice.append("长期准确率停滞，建议激活强制深度增长模式")
        
        return advice
    
    def get_optimization_statistics(self) -> Dict[str, Any]:
        """获取优化统计信息"""
        return {
            'current_depth': len(self.network.layers),
            'target_depth_range': f"{self.config.min_depth_target}-{self.config.max_depth_target}",
            'insertion_attempts': self.insertion_attempts,
            'successful_insertions': self.successful_insertions,
            'success_rate': self.successful_insertions / max(self.insertion_attempts, 1),
            'stagnation_counter': self.stagnation_counter,
            'strategy_phase': self.progressive_adjustment.adjustment_phase.value,
            'recent_accuracy': self.accuracy_history[-1]['accuracy'] if self.accuracy_history else 0.0,
            'depth_changes': len(self.depth_change_history),
            'accuracy_trend': self._calculate_accuracy_trend()
        }
    
    def _calculate_accuracy_trend(self) -> float:
        """计算准确率趋势"""
        if len(self.accuracy_history) < 5:
            return 0.0
        
        recent_accuracies = [h['accuracy'] for h in self.accuracy_history[-10:]]
        x = np.arange(len(recent_accuracies))
        
        try:
            slope, _ = np.polyfit(x, recent_accuracies, 1)
            return slope
        except Exception:
            return 0.0


def create_cifar100_depth_optimizer(network: LifeSequential) -> DepthOptimizationStrategy:
    """
    创建专门针对CIFAR-100的深度优化策略
    
    参数:
        network: 生命神经网络
    
    返回:
        配置好的深度优化策略
    """
    config = DepthOptimizationConfig(
        depth_priority_factor=0.95,              # 强烈偏好深度
        max_depth_target=20,                     # CIFAR-100适合的最大深度
        min_depth_target=10,                     # CIFAR-100适合的最小深度
        width_growth_threshold=0.25,             # 限制宽度增长
        accuracy_stagnation_threshold=0.003,     # 敏感的停滞检测
        force_depth_threshold=0.67,              # 针对66%停滞问题
        preferred_insertion_positions=["deep", "middle"]  # 偏好深层插入
    )
    
    optimizer = DepthOptimizationStrategy(
        network=network,
        config=config,
        task_type="cifar100"
    )
    
    print("🎯 CIFAR-100深度优化策略创建完成")
    print("   专门针对66%准确率停滞问题进行优化")
    
    return optimizer
