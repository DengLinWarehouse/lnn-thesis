# -*- coding: utf-8 -*-
"""
AdaptiveEvolutionScheduler - 三阶段自适应进化调度器
==================================================

实现论文任务计划书中描述的三阶段进化策略：

阶段1 - 探索期 (Exploration Phase):
    - 高剪枝率和生长率
    - 快速探索网络结构空间
    - epoch < exploration_epochs

阶段2 - 收敛期 (Convergence Phase):
    - 余弦退火降低剪枝/生长率
    - 逐步稳定网络结构
    - exploration_epochs <= epoch < convergence_epochs

阶段3 - 精调期 (Fine-tuning Phase):
    - 熵门控剪枝
    - 仅在不确定性高时进行剪枝
    - epoch >= convergence_epochs

创建日期: 2025-12-25
"""

import math
import torch
import torch.nn as nn
from torch.optim import Optimizer
from typing import Dict, Optional, Tuple, Any
from dataclasses import dataclass


@dataclass
class EvolutionRates:
    """进化率数据类"""
    filter_prune_ratio: float = 0.1
    connection_prune_ratio: float = 0.1
    filter_grow_ratio: float = 0.05
    connection_grow_ratio: float = 0.05
    enable_evolution: bool = True
    phase: str = 'exploration'


class AdaptiveEvolutionScheduler:
    """
    三阶段自适应进化调度器
    
    根据训练进度动态调整剪枝和生长率，实现网络结构的自适应优化。
    
    Args:
        total_epochs: 总训练轮数
        exploration_ratio: 探索期占比 (default: 0.3)
        convergence_ratio: 收敛期占比 (default: 0.5)
        
        # 探索期参数
        exploration_prune_ratio: 探索期剪枝率
        exploration_grow_ratio: 探索期生长率
        
        # 收敛期参数 (余弦退火)
        min_prune_ratio: 最小剪枝率
        min_grow_ratio: 最小生长率
        
        # 精调期参数
        entropy_threshold: 熵门控阈值
        finetune_prune_ratio: 精调期基础剪枝率
        
        # 进化频率
        evolution_frequency: 每隔多少epoch进行一次进化
        warmup_epochs: 预热轮数（不进行进化）
    """
    
    def __init__(
        self,
        total_epochs: int,
        exploration_ratio: float = 0.3,
        convergence_ratio: float = 0.5,
        # 探索期
        exploration_prune_ratio: float = 0.15,
        exploration_grow_ratio: float = 0.08,
        # 收敛期
        min_prune_ratio: float = 0.02,
        min_grow_ratio: float = 0.01,
        # 精调期
        entropy_threshold: float = 0.5,
        finetune_prune_ratio: float = 0.01,
        # 进化控制
        evolution_frequency: int = 1,
        warmup_epochs: int = 5,
        # 连接级/Filter级分离控制
        separate_filter_connection: bool = True,
        filter_prune_multiplier: float = 0.5,  # Filter剪枝率 = 连接剪枝率 * multiplier
    ):
        self.total_epochs = total_epochs
        self.exploration_ratio = exploration_ratio
        self.convergence_ratio = convergence_ratio
        
        # 阶段边界
        self.exploration_epochs = int(total_epochs * exploration_ratio)
        self.convergence_epochs = int(total_epochs * (exploration_ratio + convergence_ratio))
        
        # 探索期参数
        self.exploration_prune_ratio = exploration_prune_ratio
        self.exploration_grow_ratio = exploration_grow_ratio
        
        # 收敛期参数
        self.min_prune_ratio = min_prune_ratio
        self.min_grow_ratio = min_grow_ratio
        
        # 精调期参数
        self.entropy_threshold = entropy_threshold
        self.finetune_prune_ratio = finetune_prune_ratio
        
        # 进化控制
        self.evolution_frequency = evolution_frequency
        self.warmup_epochs = warmup_epochs
        
        # 分离控制
        self.separate_filter_connection = separate_filter_connection
        self.filter_prune_multiplier = filter_prune_multiplier
        
        # 状态
        self.current_epoch = 0
        self._last_entropy = 0.5
        self._evolution_history = []
    
    def get_phase(self, epoch: int = None) -> str:
        """获取当前阶段"""
        if epoch is None:
            epoch = self.current_epoch
        
        if epoch < self.warmup_epochs:
            return 'warmup'
        elif epoch < self.exploration_epochs:
            return 'exploration'
        elif epoch < self.convergence_epochs:
            return 'convergence'
        else:
            return 'finetuning'
    
    def get_rates(self, epoch: int = None, entropy: float = None) -> EvolutionRates:
        """
        获取当前epoch的进化率
        
        Args:
            epoch: 当前epoch（默认使用内部计数器）
            entropy: 当前模型输出熵（用于精调期门控）
        
        Returns:
            EvolutionRates: 包含各项进化率的数据类
        """
        if epoch is None:
            epoch = self.current_epoch
        
        phase = self.get_phase(epoch)
        
        # 预热期：不进化
        if phase == 'warmup':
            return EvolutionRates(
                filter_prune_ratio=0.0,
                connection_prune_ratio=0.0,
                filter_grow_ratio=0.0,
                connection_grow_ratio=0.0,
                enable_evolution=False,
                phase='warmup'
            )
        
        # 检查进化频率
        if epoch % self.evolution_frequency != 0:
            return EvolutionRates(
                filter_prune_ratio=0.0,
                connection_prune_ratio=0.0,
                filter_grow_ratio=0.0,
                connection_grow_ratio=0.0,
                enable_evolution=False,
                phase=phase
            )
        
        # 探索期：高剪枝率和生长率
        if phase == 'exploration':
            conn_prune = self.exploration_prune_ratio
            conn_grow = self.exploration_grow_ratio
            
            if self.separate_filter_connection:
                filter_prune = conn_prune * self.filter_prune_multiplier
                filter_grow = conn_grow * self.filter_prune_multiplier
            else:
                filter_prune = conn_prune
                filter_grow = conn_grow
            
            return EvolutionRates(
                filter_prune_ratio=filter_prune,
                connection_prune_ratio=conn_prune,
                filter_grow_ratio=filter_grow,
                connection_grow_ratio=conn_grow,
                enable_evolution=True,
                phase='exploration'
            )
        
        # 收敛期：余弦退火
        if phase == 'convergence':
            # 计算收敛期进度
            progress = (epoch - self.exploration_epochs) / \
                       (self.convergence_epochs - self.exploration_epochs)
            
            # 余弦退火
            cosine_factor = 0.5 * (1 + math.cos(math.pi * progress))
            
            # 插值计算
            conn_prune = self.min_prune_ratio + \
                        (self.exploration_prune_ratio - self.min_prune_ratio) * cosine_factor
            conn_grow = self.min_grow_ratio + \
                       (self.exploration_grow_ratio - self.min_grow_ratio) * cosine_factor
            
            if self.separate_filter_connection:
                filter_prune = conn_prune * self.filter_prune_multiplier
                filter_grow = conn_grow * self.filter_prune_multiplier
            else:
                filter_prune = conn_prune
                filter_grow = conn_grow
            
            return EvolutionRates(
                filter_prune_ratio=filter_prune,
                connection_prune_ratio=conn_prune,
                filter_grow_ratio=filter_grow,
                connection_grow_ratio=conn_grow,
                enable_evolution=True,
                phase='convergence'
            )
        
        # 精调期：熵门控
        if phase == 'finetuning':
            if entropy is None:
                entropy = self._last_entropy
            else:
                self._last_entropy = entropy
            
            # 熵门控：只有当熵高于阈值时才进行剪枝
            if entropy > self.entropy_threshold:
                gate_factor = (entropy - self.entropy_threshold) / (1.0 - self.entropy_threshold)
                gate_factor = min(1.0, max(0.0, gate_factor))
                
                conn_prune = self.finetune_prune_ratio * gate_factor
                conn_grow = self.min_grow_ratio * 0.5 * gate_factor  # 精调期生长很少
                
                if self.separate_filter_connection:
                    filter_prune = conn_prune * self.filter_prune_multiplier
                    filter_grow = conn_grow * self.filter_prune_multiplier
                else:
                    filter_prune = conn_prune
                    filter_grow = conn_grow
                
                return EvolutionRates(
                    filter_prune_ratio=filter_prune,
                    connection_prune_ratio=conn_prune,
                    filter_grow_ratio=filter_grow,
                    connection_grow_ratio=conn_grow,
                    enable_evolution=True,
                    phase='finetuning'
                )
            else:
                return EvolutionRates(
                    filter_prune_ratio=0.0,
                    connection_prune_ratio=0.0,
                    filter_grow_ratio=0.0,
                    connection_grow_ratio=0.0,
                    enable_evolution=False,
                    phase='finetuning'
                )
        
        # 默认不进化
        return EvolutionRates(enable_evolution=False, phase='unknown')
    
    def step(self, entropy: float = None) -> EvolutionRates:
        """
        推进到下一个epoch并返回当前进化率
        
        Args:
            entropy: 当前模型输出熵
        
        Returns:
            当前epoch的进化率
        """
        rates = self.get_rates(self.current_epoch, entropy)
        
        # 记录历史
        self._evolution_history.append({
            'epoch': self.current_epoch,
            'rates': rates,
            'entropy': entropy,
        })
        
        self.current_epoch += 1
        return rates
    
    def compute_entropy(self, model: nn.Module, dataloader, device: str = 'cuda',
                        max_batches: int = 10) -> float:
        """
        计算模型输出的平均熵
        
        Args:
            model: 模型
            dataloader: 数据加载器
            device: 设备
            max_batches: 最大批次数
        
        Returns:
            平均熵值
        """
        model.eval()
        total_entropy = 0.0
        count = 0
        
        with torch.no_grad():
            for i, (images, _) in enumerate(dataloader):
                if i >= max_batches:
                    break
                
                images = images.to(device)
                outputs = model(images)
                probs = torch.softmax(outputs, dim=1)
                
                # 计算熵: -sum(p * log(p))
                entropy = -torch.sum(probs * torch.log(probs + 1e-10), dim=1)
                total_entropy += entropy.mean().item()
                count += 1
        
        model.train()
        
        if count == 0:
            return 0.5
        
        # 归一化到 [0, 1]
        max_entropy = math.log(model.num_classes) if hasattr(model, 'num_classes') else math.log(2)
        avg_entropy = total_entropy / count / max_entropy
        
        return min(1.0, max(0.0, avg_entropy))
    
    def get_schedule_info(self) -> Dict:
        """获取调度器信息"""
        return {
            'total_epochs': self.total_epochs,
            'current_epoch': self.current_epoch,
            'current_phase': self.get_phase(),
            'warmup_epochs': self.warmup_epochs,
            'exploration_epochs': self.exploration_epochs,
            'convergence_epochs': self.convergence_epochs,
            'exploration_prune_ratio': self.exploration_prune_ratio,
            'exploration_grow_ratio': self.exploration_grow_ratio,
            'min_prune_ratio': self.min_prune_ratio,
            'min_grow_ratio': self.min_grow_ratio,
            'entropy_threshold': self.entropy_threshold,
            'evolution_frequency': self.evolution_frequency,
        }
    
    def get_history(self) -> list:
        """获取进化历史"""
        return self._evolution_history.copy()
    
    def reset(self):
        """重置调度器状态"""
        self.current_epoch = 0
        self._last_entropy = 0.5
        self._evolution_history = []
    
    def state_dict(self) -> Dict:
        """保存状态"""
        return {
            'current_epoch': self.current_epoch,
            'last_entropy': self._last_entropy,
            'evolution_history': self._evolution_history,
        }
    
    def load_state_dict(self, state: Dict):
        """加载状态"""
        self.current_epoch = state.get('current_epoch', 0)
        self._last_entropy = state.get('last_entropy', 0.5)
        self._evolution_history = state.get('evolution_history', [])


class EvolutionManager:
    """
    进化管理器 - 统一管理模型进化
    
    封装了调度器和模型进化的完整流程。
    """
    
    def __init__(
        self,
        model: nn.Module,
        optimizer: Optimizer,
        scheduler: AdaptiveEvolutionScheduler,
        model_type: str = 'unified'  # 'life', 'sparse', 'unified'
    ):
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.model_type = model_type
        
        # 进化统计
        self._total_evolved = 0
        self._evolution_stats = []
    
    def should_evolve(self, epoch: int = None) -> bool:
        """判断是否应该进化"""
        rates = self.scheduler.get_rates(epoch)
        return rates.enable_evolution
    
    def evolve(self, entropy: float = None) -> Dict:
        """
        执行一次进化
        
        Args:
            entropy: 模型输出熵（用于精调期）
        
        Returns:
            进化统计信息
        """
        rates = self.scheduler.step(entropy)
        
        if not rates.enable_evolution:
            return {
                'evolved': False,
                'phase': rates.phase,
                'epoch': self.scheduler.current_epoch - 1,
            }
        
        # 根据模型类型执行进化
        if self.model_type == 'life':
            stats = self.model.evolve(
                self.optimizer,
                prune_ratio=rates.filter_prune_ratio,
                grow_ratio=rates.filter_grow_ratio
            )
        elif self.model_type == 'sparse':
            stats = self.model.evolve(
                self.optimizer,
                prune_ratio=rates.connection_prune_ratio,
                grow_ratio=rates.connection_grow_ratio
            )
        elif self.model_type == 'unified':
            stats = self.model.evolve(
                self.optimizer,
                filter_prune_ratio=rates.filter_prune_ratio,
                connection_prune_ratio=rates.connection_prune_ratio,
                filter_grow_ratio=rates.filter_grow_ratio,
                connection_grow_ratio=rates.connection_grow_ratio,
                enable_passive_death=True
            )
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
        
        stats['evolved'] = True
        stats['phase'] = rates.phase
        stats['epoch'] = self.scheduler.current_epoch - 1
        stats['rates'] = {
            'filter_prune': rates.filter_prune_ratio,
            'connection_prune': rates.connection_prune_ratio,
            'filter_grow': rates.filter_grow_ratio,
            'connection_grow': rates.connection_grow_ratio,
        }
        
        self._evolution_stats.append(stats)
        self._total_evolved += 1
        
        # 清理显存，防止内存泄漏
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        return stats
    
    def get_stats(self) -> Dict:
        """获取统计信息"""
        return {
            'total_evolved': self._total_evolved,
            'model_sparsity': self.model.get_sparsity_stats() if hasattr(self.model, 'get_sparsity_stats') else {},
            'scheduler_info': self.scheduler.get_schedule_info(),
        }
    
    def get_evolution_history(self) -> list:
        """获取进化历史"""
        return self._evolution_stats.copy()

