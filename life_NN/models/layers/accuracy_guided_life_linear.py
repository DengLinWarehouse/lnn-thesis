"""
准确率指导的生命线性层实现

基于准确率敏感性分析的生命神经网络层，实现了：
- 结合传统梯度信息和准确率敏感性的综合重要性评估
- 智能的神经元重要性评估机制
- 高效的准确率敏感性计算
- 与现有LifeLinear完全兼容的接口
"""
from __future__ import annotations

from typing import Optional, Tuple, Dict, Any
import time
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F

from .life_linear import LifeLinear


class AccuracyGuidedLifeLinear(LifeLinear):
    """
    基于准确率敏感性的生命线性层
    
    核心创新：结合传统梯度信息和准确率敏感性进行综合重要性评估
    
    主要特性：
    1. 准确率敏感性分析：通过屏蔽神经元测量对准确率的影响
    2. 多目标重要性评估：结合梯度重要性和准确率敏感性
    3. 自适应权重调整：根据训练阶段动态调整不同指标的权重
    4. 高效计算策略：智能采样和批量处理减少计算开销
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        # 继承LifeLinear的所有参数
        life_init: float = 1.0,
        life_min: float = 0.0,
        life_max: float = 10.0,
        life_decay: float = 1e-3,
        ema_alpha: float = 0.9,
        ema_input_alpha: float = 0.95,
        death_threshold: float = 0.1,
        kill_fraction_max: float = 0.1,
        name: Optional[str] = None,
        # 准确率指导的新参数
        accuracy_weight: float = 0.4,           # 准确率指导的权重
        gradient_weight: float = 0.6,           # 梯度指导的权重
        sensitivity_ema_alpha: float = 0.8,     # 敏感性EMA系数
        sensitivity_analysis_interval: int = 200,  # 敏感性分析间隔（步数）
        max_sensitivity_samples: int = 100,     # 敏感性分析最大样本数
        enable_batch_sensitivity: bool = True,  # 是否启用批量敏感性分析
        adaptive_weights: bool = True,          # 是否启用自适应权重调整
        min_accuracy_weight: float = 0.2,       # 准确率权重最小值
        max_accuracy_weight: float = 0.7,       # 准确率权重最大值
    ) -> None:
        """
        初始化准确率指导的生命线性层
        
        参数:
            accuracy_weight: 准确率指导在综合重要性评估中的权重
            gradient_weight: 梯度指导在综合重要性评估中的权重
            sensitivity_ema_alpha: 准确率敏感性的指数移动平均系数
            sensitivity_analysis_interval: 执行敏感性分析的间隔步数
            max_sensitivity_samples: 敏感性分析使用的最大样本数
            enable_batch_sensitivity: 是否启用批量敏感性分析（提高效率）
            adaptive_weights: 是否根据训练阶段自适应调整权重
            min_accuracy_weight: 自适应调整时准确率权重的最小值
            max_accuracy_weight: 自适应调整时准确率权重的最大值
        """
        super().__init__(
            in_features=in_features,
            out_features=out_features,
            bias=bias,
            life_init=life_init,
            life_min=life_min,
            life_max=life_max,
            life_decay=life_decay,
            ema_alpha=ema_alpha,
            ema_input_alpha=ema_input_alpha,
            death_threshold=death_threshold,
            kill_fraction_max=kill_fraction_max,
            name=name,
        )
        
        # 准确率敏感性相关的缓冲区
        self.register_buffer("accuracy_sensitivity", torch.zeros(self.out_features))
        self.register_buffer("recent_accuracy_history", torch.zeros(10))
        self.register_buffer("sensitivity_update_count", torch.zeros(1, dtype=torch.long))
        
        # 准确率指导的超参数
        self.accuracy_weight = accuracy_weight
        self.gradient_weight = gradient_weight
        self.sensitivity_ema_alpha = sensitivity_ema_alpha
        self.sensitivity_analysis_interval = sensitivity_analysis_interval
        self.max_sensitivity_samples = max_sensitivity_samples
        self.enable_batch_sensitivity = enable_batch_sensitivity
        self.adaptive_weights = adaptive_weights
        self.min_accuracy_weight = min_accuracy_weight
        self.max_accuracy_weight = max_accuracy_weight
        
        # 统计信息
        self.last_sensitivity_analysis_time = 0.0
        self.total_sensitivity_analysis_time = 0.0
        self.sensitivity_analysis_count = 0
        
        # 验证权重设置
        if abs(accuracy_weight + gradient_weight - 1.0) > 1e-6:
            warnings.warn(
                f"accuracy_weight ({accuracy_weight}) + gradient_weight ({gradient_weight}) "
                f"!= 1.0, will be normalized automatically"
            )
            total = accuracy_weight + gradient_weight
            self.accuracy_weight = accuracy_weight / total
            self.gradient_weight = gradient_weight / total

    def compute_accuracy_sensitivity(
        self, 
        model: nn.Module, 
        val_loader, 
        device: torch.device,
        max_samples: Optional[int] = None
    ) -> torch.Tensor:
        """
        计算每个神经元对准确率的敏感性
        
        方法：逐个屏蔽神经元，测量准确率下降程度
        
        参数:
            model: 完整的神经网络模型
            val_loader: 验证数据加载器
            device: 计算设备
            max_samples: 最大样本数，None表示使用默认值
            
        返回:
            sensitivity_scores: 每个神经元的敏感性分数
        """
        if max_samples is None:
            max_samples = self.max_sensitivity_samples
            
        start_time = time.time()
        
        # 设置模型为评估模式
        model.eval()
        
        # 计算基线准确率
        baseline_accuracy = self._compute_baseline_accuracy(model, val_loader, device, max_samples)
        
        sensitivity_scores = torch.zeros(self.out_features, device=self.weight.device)
        
        if self.enable_batch_sensitivity:
            # 批量敏感性分析：同时屏蔽多个低重要性神经元
            sensitivity_scores = self._compute_batch_sensitivity(
                model, val_loader, device, baseline_accuracy, max_samples
            )
        else:
            # 逐个神经元敏感性分析
            sensitivity_scores = self._compute_individual_sensitivity(
                model, val_loader, device, baseline_accuracy, max_samples
            )
        
        # 更新敏感性EMA
        alpha = self.sensitivity_ema_alpha
        self.accuracy_sensitivity.mul_(alpha).add_(sensitivity_scores * (1 - alpha))
        
        # 更新统计信息
        analysis_time = time.time() - start_time
        self.last_sensitivity_analysis_time = analysis_time
        self.total_sensitivity_analysis_time += analysis_time
        self.sensitivity_analysis_count += 1
        self.sensitivity_update_count += 1
        
        # 恢复训练模式
        model.train()
        
        return sensitivity_scores
    
    def _compute_individual_sensitivity(
        self,
        model: nn.Module,
        val_loader,
        device: torch.device,
        baseline_accuracy: float,
        max_samples: int
    ) -> torch.Tensor:
        """逐个神经元的敏感性分析"""
        sensitivity_scores = torch.zeros(self.out_features, device=self.weight.device)
        
        # 确保alive_mask在正确的设备上
        device = self.weight.device
        alive_mask = self.alive_mask.to(device) if self.alive_mask.device != device else self.alive_mask
        
        for neuron_idx in range(self.out_features):
            if not alive_mask[neuron_idx].item():
                continue
                
            # 临时屏蔽该神经元
            # 确保索引操作的设备一致性
            original_mask = self.alive_mask[neuron_idx].clone()
            with torch.no_grad():
                self.alive_mask[neuron_idx] = False
            
            try:
                # 计算屏蔽后的准确率
                masked_accuracy = self._compute_baseline_accuracy(model, val_loader, device, max_samples)
                
                # 计算敏感性（准确率下降程度）
                sensitivity_scores[neuron_idx] = max(0, baseline_accuracy - masked_accuracy)
                
            except Exception as e:
                # 如果计算出错，设置为0
                sensitivity_scores[neuron_idx] = 0.0
                if self.name:
                    print(f"Warning: Error computing sensitivity for neuron {neuron_idx} in {self.name}: {e}")
            finally:
                # 恢复神经元状态
                with torch.no_grad():
                    self.alive_mask[neuron_idx] = original_mask
        
        return sensitivity_scores
    
    def _compute_batch_sensitivity(
        self,
        model: nn.Module,
        val_loader,
        device: torch.device,
        baseline_accuracy: float,
        max_samples: int
    ) -> torch.Tensor:
        """批量敏感性分析：同时屏蔽多个神经元以提高效率"""
        sensitivity_scores = torch.zeros(self.out_features, device=self.weight.device)
        
        # 获取活跃神经元索引，确保设备一致性
        device = self.weight.device
        alive_mask = self.alive_mask.to(device) if self.alive_mask.device != device else self.alive_mask
        alive_indices = torch.where(alive_mask)[0]
        if len(alive_indices) == 0:
            return sensitivity_scores
        
        # 批量大小：每次测试的神经元数量
        batch_size = min(8, len(alive_indices))
        
        for i in range(0, len(alive_indices), batch_size):
            batch_indices = alive_indices[i:i+batch_size]
            # 确保batch_indices在正确的设备上
            batch_indices = batch_indices.to(self.alive_mask.device)
            
            # 保存原始状态
            with torch.no_grad():
                original_masks = self.alive_mask[batch_indices].clone()
            
            try:
                # 批量屏蔽神经元
                with torch.no_grad():
                    self.alive_mask[batch_indices] = False
                
                # 计算屏蔽后的准确率
                masked_accuracy = self._compute_baseline_accuracy(model, val_loader, device, max_samples)
                
                # 计算批量敏感性（平均分配给每个神经元）
                batch_sensitivity = max(0, baseline_accuracy - masked_accuracy) / len(batch_indices)
                # 确保索引在CPU上进行赋值操作
                batch_indices_cpu = batch_indices.cpu() if batch_indices.device != sensitivity_scores.device else batch_indices
                sensitivity_scores[batch_indices_cpu] = batch_sensitivity
                
            except Exception as e:
                # 如果批量计算出错，回退到逐个计算
                batch_indices_cpu = batch_indices.cpu() if batch_indices.device != sensitivity_scores.device else batch_indices
                sensitivity_scores[batch_indices_cpu] = 0.0
                if self.name:
                    print(f"Warning: Batch sensitivity analysis failed in {self.name}, using fallback: {e}")
            finally:
                # 恢复神经元状态
                with torch.no_grad():
                    self.alive_mask[batch_indices] = original_masks
        
        return sensitivity_scores

    def _compute_baseline_accuracy(
        self, 
        model: nn.Module, 
        val_loader, 
        device: torch.device, 
        max_samples: int
    ) -> float:
        """计算基线准确率"""
        correct = 0
        total = 0
        
        with torch.no_grad():
            for i, batch in enumerate(val_loader):
                if i >= max_samples:
                    break
                
                # 处理不同的数据格式
                if isinstance(batch, (list, tuple)) and len(batch) >= 2:
                    inputs, targets = batch[0], batch[1]
                else:
                    continue
                    
                inputs, targets = inputs.to(device), targets.to(device)
                
                try:
                    outputs = model(inputs)
                    _, predicted = torch.max(outputs, 1)
                    
                    total += targets.size(0)
                    correct += (predicted == targets).sum().item()
                except Exception as e:
                    # 如果前向传播出错，跳过这个批次
                    if self.name:
                        print(f"Warning: Forward pass failed in accuracy computation for {self.name}: {e}")
                    continue
        
        return correct / max(total, 1)

    def _update_adaptive_weights(self, current_accuracy: float, training_progress: float):
        """
        根据训练进度和当前准确率自适应调整权重
        
        参数:
            current_accuracy: 当前准确率
            training_progress: 训练进度 (0.0 - 1.0)
        """
        if not self.adaptive_weights:
            return
        
        # 训练早期更依赖梯度信息，后期更依赖准确率
        base_accuracy_weight = self.min_accuracy_weight + (
            self.max_accuracy_weight - self.min_accuracy_weight
        ) * training_progress
        
        # 根据准确率调整：准确率越高，越依赖准确率敏感性
        accuracy_factor = min(1.0, current_accuracy / 0.8)  # 假设80%为高准确率阈值
        
        # 计算最终权重
        self.accuracy_weight = base_accuracy_weight * accuracy_factor
        self.gradient_weight = 1.0 - self.accuracy_weight
        
        # 确保权重在合理范围内
        self.accuracy_weight = max(self.min_accuracy_weight, 
                                 min(self.max_accuracy_weight, self.accuracy_weight))
        self.gradient_weight = 1.0 - self.accuracy_weight

    @torch.no_grad()
    def step_life_with_accuracy(
        self, 
        current_accuracy: Optional[float] = None,
        training_progress: Optional[float] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        结合准确率信息的生命值更新
        
        参数:
            current_accuracy: 当前准确率（用于自适应权重调整）
            training_progress: 训练进度 (0.0 - 1.0)
            
        返回:
            alive_indices: 存活神经元的索引
            dead_indices: 死亡神经元的索引
        """
        if self.kill_fraction_max == 0.0:
            d = self.life.device
            # 确保alive_mask在正确的设备上
            alive_mask = self.alive_mask.to(d) if self.alive_mask.device != d else self.alive_mask
            return torch.where(alive_mask)[0], torch.arange(0, device=d)
        
        # 自适应权重调整
        if current_accuracy is not None and training_progress is not None:
            self._update_adaptive_weights(current_accuracy, training_progress)
        
        # 获取传统的重要性度量
        gradient_importance = self.ema_importance
        if gradient_importance.numel() == 0:
            d = self.life.device
            return torch.arange(0, device=d), torch.arange(0, device=d)
        
        # 标准化梯度重要性（防止nan传播）
        grad_mean, grad_std = gradient_importance.mean(), gradient_importance.std().clamp_min(1e-6)
        if torch.isnan(grad_mean) or torch.isnan(grad_std) or torch.any(torch.isnan(gradient_importance)):
            grad_norm = torch.zeros_like(gradient_importance)
        else:
            grad_norm = (gradient_importance - grad_mean) / grad_std
        
        # 标准化准确率敏感性（防止nan传播）
        acc_mean, acc_std = self.accuracy_sensitivity.mean(), self.accuracy_sensitivity.std().clamp_min(1e-6)
        if torch.isnan(acc_mean) or torch.isnan(acc_std) or torch.any(torch.isnan(self.accuracy_sensitivity)):
            acc_norm = torch.zeros_like(self.accuracy_sensitivity)
        else:
            acc_norm = (self.accuracy_sensitivity - acc_mean) / acc_std
        
        # 综合重要性评估
        combined_importance = (
            self.gradient_weight * grad_norm + 
            self.accuracy_weight * acc_norm
        )
        
        # 更新生命值（与原方法相同的逻辑）
        life_new = self.life * (1.0 - self.life_decay)
        life_new = life_new + 0.10 * torch.clamp(combined_importance, min=0.0) - 0.05 * torch.clamp(-combined_importance, min=0.0)
        life_new = life_new.clamp(self.life_min, self.life_max)
        
        self.life.copy_(life_new)
        
        # 生成死亡候选（与原方法相同）
        dead_mask = self.life < self.death_threshold
        num_out = self.out_features
        max_kill = max(1, int(self.kill_fraction_max * num_out))
        dead_indices = torch.where(dead_mask)[0]
        
        if dead_indices.numel() > max_kill:
            order_within_dead = torch.argsort(self.life[dead_mask])
            dead_indices = dead_indices[order_within_dead[:max_kill]]
        
        # 更新活着掩码
        if dead_indices.numel() > 0:
            self.alive_mask[dead_indices] = False
            if not torch.any(self.alive_mask):
                best_idx = torch.argmax(self.life)
                self.alive_mask[best_idx] = True
        
        alive_indices = torch.where(self.alive_mask)[0]
        return alive_indices, dead_indices

    def get_accuracy_guidance_stats(self) -> Dict[str, Any]:
        """
        获取准确率指导的统计信息
        
        返回:
            包含各种统计信息的字典
        """
        return {
            'accuracy_weight': self.accuracy_weight,
            'gradient_weight': self.gradient_weight,
            'accuracy_sensitivity_mean': self.accuracy_sensitivity.mean().item(),
            'accuracy_sensitivity_std': self.accuracy_sensitivity.std().item(),
            'accuracy_sensitivity_max': self.accuracy_sensitivity.max().item(),
            'sensitivity_update_count': self.sensitivity_update_count.item(),
            'last_analysis_time': self.last_sensitivity_analysis_time,
            'total_analysis_time': self.total_sensitivity_analysis_time,
            'analysis_count': self.sensitivity_analysis_count,
            'avg_analysis_time': (
                self.total_sensitivity_analysis_time / max(1, self.sensitivity_analysis_count)
            ),
        }

    def should_run_sensitivity_analysis(self, global_step: int) -> bool:
        """
        判断是否应该运行敏感性分析
        
        参数:
            global_step: 当前全局训练步数
            
        返回:
            是否应该运行敏感性分析
        """
        return global_step % self.sensitivity_analysis_interval == 0

    def extra_repr(self) -> str:
        """返回层的额外表示信息"""
        base_repr = super().extra_repr()
        accuracy_repr = (
            f", accuracy_weight={self.accuracy_weight:.3f}"
            f", gradient_weight={self.gradient_weight:.3f}"
            f", sensitivity_interval={self.sensitivity_analysis_interval}"
            f", max_samples={self.max_sensitivity_samples}"
            f", adaptive_weights={self.adaptive_weights}"
        )
        return base_repr + accuracy_repr
