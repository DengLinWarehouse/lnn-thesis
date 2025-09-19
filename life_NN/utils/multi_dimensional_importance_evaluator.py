"""
多维度重要性评估算法实现

基于生命神经网络技术文档3.0的设计，实现了多维度神经元重要性评估系统，包括：
1. 梯度重要性 (Gradient Importance)
2. Fisher信息重要性 (Fisher Information Importance) 
3. 激活值重要性 (Activation Importance)
4. 敏感性重要性 (Sensitivity Importance)
5. 综合重要性融合算法

作者: DengLinWarehouse
版本: 1.0
日期: 2024年
"""

from __future__ import annotations
from typing import Dict, List, Optional, Tuple, Union, Any
import math
import warnings
from dataclasses import dataclass
from enum import Enum

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class ImportanceType(Enum):
    """重要性评估类型枚举"""
    GRADIENT = "gradient"           # 梯度重要性
    FISHER = "fisher"              # Fisher信息重要性
    ACTIVATION = "activation"       # 激活值重要性
    SENSITIVITY = "sensitivity"     # 敏感性重要性
    COMBINED = "combined"          # 综合重要性


@dataclass
class ImportanceConfig:
    """重要性评估配置"""
    # 各维度权重配置
    gradient_weight: float = 0.3        # 梯度重要性权重
    fisher_weight: float = 0.25         # Fisher信息权重
    activation_weight: float = 0.2      # 激活值重要性权重
    sensitivity_weight: float = 0.25    # 敏感性重要性权重
    
    # EMA平滑参数
    gradient_ema_alpha: float = 0.9     # 梯度重要性EMA系数
    fisher_ema_alpha: float = 0.85      # Fisher信息EMA系数
    activation_ema_alpha: float = 0.95  # 激活值重要性EMA系数
    sensitivity_ema_alpha: float = 0.8  # 敏感性重要性EMA系数
    
    # 计算频率控制
    fisher_update_interval: int = 50    # Fisher信息更新间隔
    sensitivity_update_interval: int = 100  # 敏感性分析间隔
    
    # 自适应权重调整
    adaptive_weights: bool = True       # 是否启用自适应权重
    training_phase_threshold: int = 1000  # 训练阶段判断阈值
    
    # 数值稳定性参数
    min_importance_value: float = 1e-8  # 最小重要性值
    max_importance_value: float = 100.0 # 最大重要性值
    
    def validate(self) -> None:
        """验证配置参数"""
        # 验证权重和为1
        total_weight = (self.gradient_weight + self.fisher_weight + 
                       self.activation_weight + self.sensitivity_weight)
        if abs(total_weight - 1.0) > 1e-6:
            raise ValueError(f"重要性权重总和必须为1.0，当前为{total_weight}")
        
        # 验证EMA系数范围
        ema_configs = [
            self.gradient_ema_alpha, self.fisher_ema_alpha,
            self.activation_ema_alpha, self.sensitivity_ema_alpha
        ]
        for ema in ema_configs:
            if not 0.0 < ema < 1.0:
                raise ValueError(f"EMA系数必须在(0,1)范围内，当前为{ema}")


class MultiDimensionalImportanceEvaluator:
    """
    多维度重要性评估器
    
    核心创新：将传统的单一梯度重要性扩展为多维度综合评估，包括：
    1. 梯度重要性：基于梯度×激活值的传统方法
    2. Fisher信息重要性：基于Fisher信息矩阵对角元素
    3. 激活值重要性：基于激活值统计特性
    4. 敏感性重要性：基于参数扰动对输出的影响
    """
    
    def __init__(
        self, 
        layer: nn.Module,
        config: Optional[ImportanceConfig] = None,
        device: Optional[torch.device] = None
    ):
        """
        初始化多维度重要性评估器
        
        Args:
            layer: 需要评估重要性的神经网络层
            config: 重要性评估配置
            device: 计算设备
        """
        self.layer = layer
        self.config = config or ImportanceConfig()
        self.config.validate()
        self.device = device or next(layer.parameters()).device
        
        # 获取层的维度信息
        self.layer_type = self._identify_layer_type()
        self.num_neurons = self._get_num_neurons()
        
        # 初始化重要性存储
        self._init_importance_storage()
        
        # 初始化计算计数器
        self.step_count = 0
        self.fisher_last_update = 0
        self.sensitivity_last_update = 0
        
        # Fisher信息计算相关
        self.fisher_information_samples = []
        self.max_fisher_samples = 1000
        
        print(f"✅ 多维度重要性评估器初始化完成")
        print(f"   层类型: {self.layer_type}")
        print(f"   神经元数量: {self.num_neurons}")
        print(f"   评估维度: 梯度({self.config.gradient_weight:.2f}) + "
              f"Fisher({self.config.fisher_weight:.2f}) + "
              f"激活值({self.config.activation_weight:.2f}) + "
              f"敏感性({self.config.sensitivity_weight:.2f})")
    
    def _identify_layer_type(self) -> str:
        """识别层类型"""
        if isinstance(self.layer, (nn.Linear, nn.modules.linear.Linear)):
            return "linear"
        elif isinstance(self.layer, (nn.Conv2d, nn.modules.conv.Conv2d)):
            return "conv2d"
        elif hasattr(self.layer, 'weight') and len(self.layer.weight.shape) == 2:
            return "linear"
        elif hasattr(self.layer, 'weight') and len(self.layer.weight.shape) == 4:
            return "conv2d"
        else:
            return "unknown"
    
    def _get_num_neurons(self) -> int:
        """获取神经元数量"""
        if hasattr(self.layer, 'out_features'):
            return self.layer.out_features
        elif hasattr(self.layer, 'out_channels'):
            return self.layer.out_channels
        elif hasattr(self.layer, 'weight'):
            return self.layer.weight.shape[0]
        else:
            raise ValueError(f"无法确定层{self.layer}的神经元数量")
    
    def _init_importance_storage(self) -> None:
        """初始化重要性存储"""
        # 各维度重要性存储
        self.gradient_importance = torch.zeros(self.num_neurons, device=self.device)
        self.fisher_importance = torch.zeros(self.num_neurons, device=self.device)
        self.activation_importance = torch.zeros(self.num_neurons, device=self.device)
        self.sensitivity_importance = torch.zeros(self.num_neurons, device=self.device)
        
        # 综合重要性存储
        self.combined_importance = torch.zeros(self.num_neurons, device=self.device)
        
        # 激活值统计存储
        self.activation_mean = torch.zeros(self.num_neurons, device=self.device)
        self.activation_var = torch.ones(self.num_neurons, device=self.device)
        self.activation_count = 0
    
    def compute_gradient_importance(
        self, 
        activation: torch.Tensor, 
        gradient: torch.Tensor
    ) -> torch.Tensor:
        """
        计算梯度重要性
        
        基于传统的梯度×激活值方法，但加入了改进：
        1. 更稳健的数值处理
        2. 多种梯度统计量融合
        3. 自适应标准化
        
        Args:
            activation: 激活值张量
            gradient: 梯度张量
            
        Returns:
            梯度重要性分数
        """
        with torch.no_grad():
            # 确保输入张量在正确设备上
            activation = activation.to(self.device)
            gradient = gradient.to(self.device)
            
            # 处理张量维度，确保正确的神经元维度对齐
            if self.layer_type == "linear":
                # 线性层：[batch, neurons] -> [neurons]
                if activation.dim() > 2:
                    activation = activation.reshape(-1, activation.size(-1))
                    gradient = gradient.reshape(-1, gradient.size(-1))
                
                # 基础重要性：梯度绝对值 × 激活值绝对值
                basic_importance = (activation.abs() * gradient.abs()).mean(dim=0)
                
                # 增强重要性：添加梯度方差和激活值方差信息
                grad_variance = gradient.var(dim=0).clamp(min=1e-8)
                activation_variance = activation.var(dim=0).clamp(min=1e-8)
                
                # 综合重要性 = 基础重要性 × (1 + 梯度方差权重 + 激活方差权重)
                enhanced_importance = basic_importance * (
                    1.0 + 0.1 * torch.log(grad_variance + 1e-8) + 
                    0.1 * torch.log(activation_variance + 1e-8)
                )
                
            elif self.layer_type == "conv2d":
                # 卷积层：[batch, channels, H, W] -> [channels]
                # 在空间维度(H, W)和批次维度上求平均
                basic_importance = (activation.abs() * gradient.abs()).mean(dim=(0, 2, 3))
                
                # 对于卷积层，还考虑空间方差
                spatial_variance = activation.var(dim=(2, 3)).mean(dim=0).clamp(min=1e-8)
                enhanced_importance = basic_importance * (1.0 + 0.05 * torch.log(spatial_variance + 1e-8))
            
            else:
                # 通用处理
                enhanced_importance = (activation.abs() * gradient.abs()).mean()
                if enhanced_importance.dim() == 0:
                    enhanced_importance = enhanced_importance.expand(self.num_neurons)
            
            # 数值稳定性处理
            enhanced_importance = torch.clamp(
                enhanced_importance,
                min=self.config.min_importance_value,
                max=self.config.max_importance_value
            )
            
            return enhanced_importance
    
    def compute_fisher_importance(
        self, 
        gradients: List[torch.Tensor]
    ) -> torch.Tensor:
        """
        计算Fisher信息重要性
        
        基于Fisher信息矩阵对角元素，表示参数对损失函数的敏感性。
        Fisher信息 = E[∇log p(y|x,θ)²]，近似为梯度平方的期望。
        
        Args:
            gradients: 梯度样本列表
            
        Returns:
            Fisher重要性分数
        """
        if not gradients:
            return torch.zeros(self.num_neurons, device=self.device)
        
        with torch.no_grad():
            # 收集权重梯度（Fisher信息主要关注权重参数）
            weight_gradients = []
            
            for grad in gradients:
                if grad is not None and grad.numel() > 0:
                    weight_gradients.append(grad.to(self.device))
            
            if not weight_gradients:
                return torch.zeros(self.num_neurons, device=self.device)
            
            # 计算Fisher信息：梯度平方的期望
            fisher_info = torch.zeros(self.num_neurons, device=self.device)
            
            for grad in weight_gradients:
                if self.layer_type == "linear":
                    # 线性层权重: [out_features, in_features]
                    # Fisher信息 = 输入维度上的梯度平方和
                    if grad.dim() == 2 and grad.shape[0] == self.num_neurons:
                        grad_squared = (grad ** 2).sum(dim=1)
                        fisher_info += grad_squared
                
                elif self.layer_type == "conv2d":
                    # 卷积层权重: [out_channels, in_channels, H, W]  
                    # Fisher信息 = 除了输出通道外所有维度的梯度平方和
                    if grad.dim() == 4 and grad.shape[0] == self.num_neurons:
                        grad_squared = (grad ** 2).sum(dim=(1, 2, 3))
                        fisher_info += grad_squared
            
            # 标准化Fisher信息
            if len(weight_gradients) > 1:
                fisher_info = fisher_info / len(weight_gradients)
            
            # 应用对数标准化，减少极值影响
            fisher_info = torch.log(fisher_info + 1e-8)
            
            # 数值稳定性处理
            fisher_info = torch.clamp(
                fisher_info,
                min=self.config.min_importance_value,
                max=self.config.max_importance_value
            )
            
            return fisher_info
    
    def compute_activation_importance(
        self, 
        activation: torch.Tensor
    ) -> torch.Tensor:
        """
        计算激活值重要性
        
        基于激活值的统计特性评估神经元重要性：
        1. 激活强度（均值和方差）
        2. 激活稀疏性（非零比例）
        3. 激活稳定性（变异系数）
        
        Args:
            activation: 激活值张量
            
        Returns:
            激活值重要性分数
        """
        with torch.no_grad():
            activation = activation.to(self.device)
            
            if self.layer_type == "linear":
                # 线性层处理
                if activation.dim() > 2:
                    activation = activation.reshape(-1, activation.size(-1))
                
                # 1. 激活强度：绝对值均值
                intensity = activation.abs().mean(dim=0)
                
                # 2. 激活稀疏性：非零比例
                sparsity = (activation.abs() > 1e-6).float().mean(dim=0)
                
                # 3. 激活稳定性：变异系数的倒数
                mean_act = activation.mean(dim=0)
                std_act = activation.std(dim=0).clamp(min=1e-8)
                stability = 1.0 / (std_act / (mean_act.abs() + 1e-8) + 1e-8)
                
            elif self.layer_type == "conv2d":
                # 卷积层处理：在空间维度上聚合
                # 1. 激活强度
                intensity = activation.abs().mean(dim=(0, 2, 3))
                
                # 2. 激活稀疏性
                sparsity = (activation.abs() > 1e-6).float().mean(dim=(0, 2, 3))
                
                # 3. 激活稳定性
                mean_act = activation.mean(dim=(0, 2, 3))
                std_act = activation.std(dim=(0, 2, 3)).clamp(min=1e-8)
                stability = 1.0 / (std_act / (mean_act.abs() + 1e-8) + 1e-8)
            
            else:
                # 通用处理
                intensity = activation.abs().mean()
                sparsity = (activation.abs() > 1e-6).float().mean()
                stability = torch.ones_like(intensity)
                
                if intensity.dim() == 0:
                    intensity = intensity.expand(self.num_neurons)
                    sparsity = sparsity.expand(self.num_neurons)
                    stability = stability.expand(self.num_neurons)
            
            # 综合激活重要性 = 强度 × 稀疏性 × 稳定性
            # 使用几何平均来平衡各个因子
            activation_importance = (
                intensity.clamp(min=1e-8) * 
                sparsity.clamp(min=1e-8) * 
                stability.clamp(min=1e-8)
            ) ** (1/3)
            
            # 数值稳定性处理
            activation_importance = torch.clamp(
                activation_importance,
                min=self.config.min_importance_value,
                max=self.config.max_importance_value
            )
            
            return activation_importance
    
    def compute_sensitivity_importance(
        self, 
        input_tensor: torch.Tensor,
        target_tensor: Optional[torch.Tensor] = None,
        loss_fn: Optional[callable] = None
    ) -> torch.Tensor:
        """
        计算敏感性重要性
        
        通过参数扰动分析神经元对模型输出的影响。
        敏感性 = |f(θ + ε·e_i) - f(θ)| / ε，其中e_i是第i个神经元的单位向量。
        
        Args:
            input_tensor: 输入张量
            target_tensor: 目标张量（可选，用于损失计算）
            loss_fn: 损失函数（可选）
            
        Returns:
            敏感性重要性分数
        """
        if not self.layer.training:
            # 评估模式下跳过敏感性计算（计算开销较大）
            return self.sensitivity_importance.clone()
        
        # 检查是否在梯度计算过程中，如果是则返回缓存值
        if torch.is_grad_enabled() and input_tensor.requires_grad:
            return self.sensitivity_importance.clone()
        
        with torch.no_grad():
            sensitivity_scores = torch.zeros(self.num_neurons, device=self.device)
            
            # 保存原始权重
            if hasattr(self.layer, 'weight') and self.layer.weight is not None:
                original_weight = self.layer.weight.data.clone()
                
                # 扰动幅度（自适应设置）
                weight_std = original_weight.std().item()
                epsilon = max(1e-4, weight_std * 0.01)
                
                # 获取基线输出
                baseline_output = self.layer(input_tensor)
                if baseline_output is None:
                    return sensitivity_scores
                
                # 对每个神经元进行扰动测试（采样策略减少计算量）
                sample_indices = torch.randperm(self.num_neurons)[:min(20, self.num_neurons)]
                
                for i in sample_indices:
                    try:
                        # 创建扰动权重
                        perturbed_weight = original_weight.clone()
                        
                        if self.layer_type == "linear":
                            # 线性层：扰动第i行（第i个神经元的权重）
                            perturbed_weight[i] += epsilon
                        elif self.layer_type == "conv2d":
                            # 卷积层：扰动第i个输出通道的所有权重
                            perturbed_weight[i] += epsilon
                        
                        # 临时设置扰动权重
                        self.layer.weight.data = perturbed_weight
                        
                        # 计算扰动后的输出
                        perturbed_output = self.layer(input_tensor)
                        
                        # 计算敏感性（输出变化的L2范数）
                        if perturbed_output is not None:
                            sensitivity = torch.norm(
                                perturbed_output - baseline_output, 
                                p=2
                            ).item() / epsilon
                            sensitivity_scores[i] = sensitivity
                        
                    except Exception as e:
                        # 如果计算失败，设置为0
                        sensitivity_scores[i] = 0.0
                        warnings.warn(f"敏感性计算失败 (神经元 {i}): {e}")
                
                # 恢复原始权重
                self.layer.weight.data = original_weight
                
                # 对未采样的神经元进行插值估计
                if len(sample_indices) < self.num_neurons:
                    sampled_scores = sensitivity_scores[sample_indices]
                    if sampled_scores.numel() > 0:
                        mean_sensitivity = sampled_scores.mean()
                        for i in range(self.num_neurons):
                            if i not in sample_indices:
                                sensitivity_scores[i] = mean_sensitivity
            
            # 标准化敏感性分数
            if sensitivity_scores.max() > 0:
                sensitivity_scores = sensitivity_scores / sensitivity_scores.max()
            
            # 数值稳定性处理
            sensitivity_scores = torch.clamp(
                sensitivity_scores,
                min=self.config.min_importance_value,
                max=self.config.max_importance_value
            )
            
            return sensitivity_scores
    
    def update_importance(
        self,
        activation: torch.Tensor,
        gradient: torch.Tensor,
        input_tensor: Optional[torch.Tensor] = None,
        weight_gradients: Optional[List[torch.Tensor]] = None
    ) -> Dict[str, torch.Tensor]:
        """
        更新多维度重要性评估
        
        Args:
            activation: 激活值张量
            gradient: 梯度张量
            input_tensor: 输入张量（用于敏感性分析）
            weight_gradients: 权重梯度列表（用于Fisher信息）
            
        Returns:
            各维度重要性分数字典
        """
        self.step_count += 1
        importance_dict = {}
        
        # 1. 计算梯度重要性（每步更新）
        current_gradient_importance = self.compute_gradient_importance(activation, gradient)
        self.gradient_importance = (
            self.config.gradient_ema_alpha * self.gradient_importance +
            (1 - self.config.gradient_ema_alpha) * current_gradient_importance
        )
        importance_dict['gradient'] = self.gradient_importance.clone()
        
        # 2. 计算Fisher信息重要性（周期性更新）
        if (weight_gradients is not None and 
            self.step_count - self.fisher_last_update >= self.config.fisher_update_interval):
            
            current_fisher_importance = self.compute_fisher_importance(weight_gradients)
            self.fisher_importance = (
                self.config.fisher_ema_alpha * self.fisher_importance +
                (1 - self.config.fisher_ema_alpha) * current_fisher_importance
            )
            self.fisher_last_update = self.step_count
        importance_dict['fisher'] = self.fisher_importance.clone()
        
        # 3. 计算激活值重要性（每步更新）
        current_activation_importance = self.compute_activation_importance(activation)
        self.activation_importance = (
            self.config.activation_ema_alpha * self.activation_importance +
            (1 - self.config.activation_ema_alpha) * current_activation_importance
        )
        importance_dict['activation'] = self.activation_importance.clone()
        
        # 4. 计算敏感性重要性（周期性更新）
        if (input_tensor is not None and 
            self.step_count - self.sensitivity_last_update >= self.config.sensitivity_update_interval):
            
            current_sensitivity_importance = self.compute_sensitivity_importance(input_tensor)
            self.sensitivity_importance = (
                self.config.sensitivity_ema_alpha * self.sensitivity_importance +
                (1 - self.config.sensitivity_ema_alpha) * current_sensitivity_importance
            )
            self.sensitivity_last_update = self.step_count
        importance_dict['sensitivity'] = self.sensitivity_importance.clone()
        
        # 5. 计算综合重要性
        combined_importance = self.compute_combined_importance()
        importance_dict['combined'] = combined_importance
        
        return importance_dict
    
    def compute_combined_importance(self) -> torch.Tensor:
        """
        计算综合重要性分数
        
        使用自适应权重融合多个维度的重要性评估。
        
        Returns:
            综合重要性分数
        """
        # 获取当前权重配置
        weights = self._get_adaptive_weights()
        
        # 标准化各维度重要性到[0,1]区间
        norm_gradient = self._normalize_importance(self.gradient_importance)
        norm_fisher = self._normalize_importance(self.fisher_importance)
        norm_activation = self._normalize_importance(self.activation_importance)
        norm_sensitivity = self._normalize_importance(self.sensitivity_importance)
        
        # 加权融合
        combined = (
            weights['gradient'] * norm_gradient +
            weights['fisher'] * norm_fisher +
            weights['activation'] * norm_activation +
            weights['sensitivity'] * norm_sensitivity
        )
        
        # 应用非线性变换增强区分度
        combined = torch.tanh(combined * 2.0)  # 使用tanh提升中等重要性神经元的区分度
        
        # 更新内部存储
        self.combined_importance = combined
        
        return combined
    
    def _get_adaptive_weights(self) -> Dict[str, float]:
        """获取自适应权重"""
        if not self.config.adaptive_weights:
            return {
                'gradient': self.config.gradient_weight,
                'fisher': self.config.fisher_weight,
                'activation': self.config.activation_weight,
                'sensitivity': self.config.sensitivity_weight
            }
        
        # 根据训练阶段调整权重
        if self.step_count < self.config.training_phase_threshold:
            # 早期训练：更依赖梯度和激活值信息
            return {
                'gradient': 0.4,
                'fisher': 0.15,
                'activation': 0.3,
                'sensitivity': 0.15
            }
        else:
            # 后期训练：更依赖Fisher信息和敏感性分析
            return {
                'gradient': 0.25,
                'fisher': 0.35,
                'activation': 0.15,
                'sensitivity': 0.25
            }
    
    def _normalize_importance(self, importance: torch.Tensor) -> torch.Tensor:
        """标准化重要性分数到[0,1]区间"""
        if importance.numel() == 0:
            return importance
        
        min_val = importance.min()
        max_val = importance.max()
        
        if max_val - min_val < 1e-8:
            return torch.ones_like(importance) * 0.5
        
        normalized = (importance - min_val) / (max_val - min_val)
        return normalized
    
    def get_importance_ranking(
        self, 
        importance_type: ImportanceType = ImportanceType.COMBINED
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        获取重要性排序
        
        Args:
            importance_type: 重要性类型
            
        Returns:
            (重要性分数, 排序索引)
        """
        if importance_type == ImportanceType.GRADIENT:
            importance = self.gradient_importance
        elif importance_type == ImportanceType.FISHER:
            importance = self.fisher_importance
        elif importance_type == ImportanceType.ACTIVATION:
            importance = self.activation_importance
        elif importance_type == ImportanceType.SENSITIVITY:
            importance = self.sensitivity_importance
        else:  # COMBINED
            importance = self.combined_importance
        
        # 排序（降序）
        sorted_importance, sorted_indices = torch.sort(importance, descending=True)
        
        return sorted_importance, sorted_indices
    
    def get_statistics(self) -> Dict[str, Any]:
        """获取重要性评估统计信息"""
        stats = {
            'step_count': self.step_count,
            'layer_type': self.layer_type,
            'num_neurons': self.num_neurons,
            'importance_stats': {}
        }
        
        # 各维度重要性统计
        for name, importance in [
            ('gradient', self.gradient_importance),
            ('fisher', self.fisher_importance),
            ('activation', self.activation_importance),
            ('sensitivity', self.sensitivity_importance),
            ('combined', self.combined_importance)
        ]:
            if importance.numel() > 0:
                stats['importance_stats'][name] = {
                    'mean': importance.mean().item(),
                    'std': importance.std().item(),
                    'min': importance.min().item(),
                    'max': importance.max().item(),
                    'zero_ratio': (importance < 1e-6).float().mean().item()
                }
        
        return stats
    
    def save_state(self) -> Dict[str, Any]:
        """保存评估器状态"""
        return {
            'gradient_importance': self.gradient_importance.cpu(),
            'fisher_importance': self.fisher_importance.cpu(),
            'activation_importance': self.activation_importance.cpu(),
            'sensitivity_importance': self.sensitivity_importance.cpu(),
            'combined_importance': self.combined_importance.cpu(),
            'step_count': self.step_count,
            'fisher_last_update': self.fisher_last_update,
            'sensitivity_last_update': self.sensitivity_last_update,
            'config': self.config
        }
    
    def load_state(self, state: Dict[str, Any]) -> None:
        """加载评估器状态"""
        self.gradient_importance = state['gradient_importance'].to(self.device)
        self.fisher_importance = state['fisher_importance'].to(self.device)
        self.activation_importance = state['activation_importance'].to(self.device)
        self.sensitivity_importance = state['sensitivity_importance'].to(self.device)
        self.combined_importance = state['combined_importance'].to(self.device)
        self.step_count = state['step_count']
        self.fisher_last_update = state['fisher_last_update']
        self.sensitivity_last_update = state['sensitivity_last_update']
        if 'config' in state:
            self.config = state['config']


def create_multi_dimensional_evaluator(
    layer: nn.Module,
    gradient_weight: float = 0.3,
    fisher_weight: float = 0.25,
    activation_weight: float = 0.2,
    sensitivity_weight: float = 0.25,
    adaptive_weights: bool = True,
    device: Optional[torch.device] = None
) -> MultiDimensionalImportanceEvaluator:
    """
    便捷函数：创建多维度重要性评估器
    
    Args:
        layer: 神经网络层
        gradient_weight: 梯度重要性权重
        fisher_weight: Fisher信息权重
        activation_weight: 激活值重要性权重
        sensitivity_weight: 敏感性重要性权重
        adaptive_weights: 是否启用自适应权重
        device: 计算设备
        
    Returns:
        配置好的多维度重要性评估器
    """
    config = ImportanceConfig(
        gradient_weight=gradient_weight,
        fisher_weight=fisher_weight,
        activation_weight=activation_weight,
        sensitivity_weight=sensitivity_weight,
        adaptive_weights=adaptive_weights
    )
    
    return MultiDimensionalImportanceEvaluator(
        layer=layer,
        config=config,
        device=device
    )


# 示例使用代码
if __name__ == "__main__":
    # 创建测试层
    test_layer = nn.Linear(512, 256)
    
    # 创建多维度重要性评估器
    evaluator = create_multi_dimensional_evaluator(
        layer=test_layer,
        adaptive_weights=True
    )
    
    # 模拟训练数据
    batch_size = 32
    input_data = torch.randn(batch_size, 512)
    activation = test_layer(input_data)
    gradient = torch.randn_like(activation)
    
    # 更新重要性评估
    importance_dict = evaluator.update_importance(
        activation=activation,
        gradient=gradient,
        input_tensor=input_data
    )
    
    # 获取综合重要性排序
    importance_scores, ranking = evaluator.get_importance_ranking()
    
    print("🎯 多维度重要性评估完成！")
    print(f"   综合重要性分数范围: [{importance_scores.min():.6f}, {importance_scores.max():.6f}]")
    print(f"   前5重要神经元索引: {ranking[:5].tolist()}")
    print(f"   后5重要神经元索引: {ranking[-5:].tolist()}")
    
    # 打印统计信息
    stats = evaluator.get_statistics()
    print("\n📊 重要性统计信息:")
    for dimension, stat in stats['importance_stats'].items():
        print(f"   {dimension}: 均值={stat['mean']:.6f}, 标准差={stat['std']:.6f}")
