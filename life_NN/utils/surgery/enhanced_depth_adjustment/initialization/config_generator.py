# -*- coding: utf-8 -*-
"""
配置生成器

生成网络架构、进化策略和救援模式的配置。

作者：DengLinWarehouse
版本：v1.0 - 配置生成模块
"""

from typing import Dict, List, Optional, Tuple, Any
import torch
import torch.nn as nn


class ConfigGenerator:
    """配置生成器"""
    
    def __init__(self):
        """初始化配置生成器"""
        pass
    
    def generate_adaptive_architecture(self,
                                     input_shape: Tuple[int, ...],
                                     num_classes: int,
                                     template: Dict,
                                     complexity_scores: Dict) -> Dict[str, Any]:
        """生成自适应架构配置"""
        initial_depth = template['initial_depth']
        width_multiplier = template['initial_width_multiplier']
        
        # 根据复杂度微调参数
        complexity_adjustment = complexity_scores['overall_complexity']
        adjusted_depth = max(2, int(initial_depth + complexity_adjustment * 2))
        adjusted_width_multiplier = width_multiplier * (1.0 + complexity_adjustment * 0.5)
        
        if len(input_shape) == 1:  # 全连接网络
            input_dim = input_shape[0]
            
            # 计算隐藏层宽度
            hidden_dims = []
            current_dim = input_dim
            
            for i in range(adjusted_depth - 1):  # 不包括输出层
                # 逐层递减，但保持合理的宽度
                if i == 0:  # 第一个隐藏层
                    hidden_dim = max(64, int(current_dim * adjusted_width_multiplier))
                else:
                    hidden_dim = max(32, int(hidden_dims[-1] * 0.7))
                
                hidden_dims.append(hidden_dim)
                current_dim = hidden_dim
            
            architecture_config = {
                'network_type': 'fully_connected',
                'input_dim': input_dim,
                'hidden_dims': hidden_dims,
                'output_dim': num_classes,
                'initial_depth': adjusted_depth,
                'width_multiplier': adjusted_width_multiplier
            }
            
        elif len(input_shape) == 3:  # 卷积网络 (C, H, W)
            in_channels = input_shape[0]
            
            # 计算卷积层配置
            conv_channels = []
            current_channels = in_channels
            
            # 卷积层数量（通常比总深度少，因为还有全连接层）
            num_conv_layers = max(2, adjusted_depth - 2)
            
            for i in range(num_conv_layers):
                if i == 0:
                    out_channels = max(32, int(64 * adjusted_width_multiplier))
                else:
                    out_channels = min(512, int(conv_channels[-1] * 1.5))
                
                conv_channels.append(out_channels)
                current_channels = out_channels
            
            # 估算全连接层输入维度（简化计算）
            # 假设经过池化后特征图大小约为原来的1/4
            estimated_spatial_size = (input_shape[1] // 4) * (input_shape[2] // 4)
            fc_input_dim = conv_channels[-1] * estimated_spatial_size
            
            # 全连接层配置
            fc_hidden_dim = max(128, int(fc_input_dim * 0.1 * adjusted_width_multiplier))
            
            architecture_config = {
                'network_type': 'convolutional',
                'input_shape': input_shape,
                'conv_channels': conv_channels,
                'fc_input_dim': fc_input_dim,
                'fc_hidden_dim': fc_hidden_dim,
                'output_dim': num_classes,
                'initial_depth': adjusted_depth,
                'width_multiplier': adjusted_width_multiplier
            }
            
        else:
            raise ValueError(f"不支持的输入形状: {input_shape}")
        
        return architecture_config
    
    def generate_evolution_config(self, template: Dict, complexity_scores: Dict) -> Dict[str, Any]:
        """生成进化策略配置"""
        base_life_params = template['life_params'].copy()
        base_insertion_params = template['insertion_params'].copy()
        
        # 根据复杂度微调参数
        complexity_factor = complexity_scores['overall_complexity']
        
        # 调整生命参数
        base_life_params['life_init'] *= (1.0 + complexity_factor * 0.3)
        base_life_params['death_threshold'] *= (1.0 - complexity_factor * 0.2)
        base_life_params['life_decay'] *= (1.0 - complexity_factor * 0.3)
        
        # 调整插入参数
        base_insertion_params['insertion_probability'] *= (1.0 + complexity_factor * 0.2)
        base_insertion_params['max_insertions_per_epoch'] = max(1, 
            int(base_insertion_params['max_insertions_per_epoch'] * (1.0 + complexity_factor * 0.5)))
        
        evolution_config = {
            'strategy_name': template['evolution_strategy'],
            'life_params': base_life_params,
            'insertion_params': base_insertion_params,
            'adaptive_thresholds': {
                'performance_improvement_threshold': 0.01 * (1.0 + complexity_factor),
                'stability_threshold': 0.90 + complexity_factor * 0.05,
                'stagnation_patience': max(5, int(10 * (1.0 + complexity_factor)))
            }
        }
        
        return evolution_config
    
    def generate_rescue_config(self, complexity_scores: Dict) -> Dict[str, Any]:
        """生成救援模式配置"""
        complexity_factor = complexity_scores['overall_complexity']
        
        # 复杂任务需要更敏感的救援触发
        rescue_config = {
            'activation_threshold': 0.4 - complexity_factor * 0.1,  # 复杂任务更容易触发救援
            'accuracy_threshold': 0.3 + complexity_factor * 0.1,   # 复杂任务允许更低的准确率
            'loss_threshold': 2.0 + complexity_factor * 1.0,       # 复杂任务允许更高的损失
            'gradient_norm_threshold': 0.01 * (1.0 - complexity_factor * 0.5),
            'stagnation_epochs': max(5, int(10 * (1.0 - complexity_factor * 0.3))),
            'rescue_insertion_probability': 0.9,
            'rescue_max_insertions': max(3, int(5 * (1.0 + complexity_factor)))
        }
        
        return rescue_config
    
    def generate_training_config(self, complexity_scores: Dict, task_type: str) -> Dict[str, Any]:
        """
        生成训练配置
        
        参数:
            complexity_scores: 复杂度分析结果
            task_type: 任务类型
            
        返回:
            训练配置字典
        """
        complexity_factor = complexity_scores['overall_complexity']
        
        # 基础学习率根据复杂度调整
        base_lr = 0.001
        if complexity_factor < 0.3:  # 简单任务
            learning_rate = base_lr * 1.5
            batch_size_multiplier = 1.0
            epochs_multiplier = 0.8
        elif complexity_factor < 0.7:  # 中等任务
            learning_rate = base_lr
            batch_size_multiplier = 1.0
            epochs_multiplier = 1.0
        else:  # 复杂任务
            learning_rate = base_lr * 0.7
            batch_size_multiplier = 0.8
            epochs_multiplier = 1.3
        
        training_config = {
            'learning_rate': learning_rate,
            'batch_size_multiplier': batch_size_multiplier,
            'epochs_multiplier': epochs_multiplier,
            'optimizer_type': 'adam',
            'scheduler_type': 'cosine' if complexity_factor > 0.5 else 'step',
            'weight_decay': 1e-4 * (1.0 + complexity_factor),
            'gradient_clip_norm': 1.0 if complexity_factor > 0.7 else None,
            'early_stopping_patience': max(10, int(15 * (1.0 + complexity_factor * 0.5)))
        }
        
        return training_config
    
    def generate_monitoring_config(self, complexity_scores: Dict) -> Dict[str, Any]:
        """
        生成监控配置
        
        参数:
            complexity_scores: 复杂度分析结果
            
        返回:
            监控配置字典
        """
        complexity_factor = complexity_scores['overall_complexity']
        
        monitoring_config = {
            'log_interval': max(10, int(50 * (1.0 - complexity_factor * 0.5))),
            'save_interval': max(100, int(500 * (1.0 - complexity_factor * 0.3))),
            'validation_interval': max(50, int(100 * (1.0 - complexity_factor * 0.2))),
            'metrics_to_track': [
                'loss', 'accuracy', 'learning_rate', 'gradient_norm',
                'alive_neurons_ratio', 'network_depth', 'surgery_operations'
            ],
            'visualization_enabled': True,
            'tensorboard_enabled': complexity_factor > 0.5,  # 复杂任务启用详细监控
            'model_checkpointing': {
                'save_best': True,
                'save_last': True,
                'monitor_metric': 'val_accuracy' if complexity_factor < 0.7 else 'val_loss'
            }
        }
        
        return monitoring_config
