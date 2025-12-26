"""
高级连接生长策略
================

实现多种连接生长候选选择策略，替代简单的随机选择。

支持的策略：
1. Random - 随机选择（基线）
2. GradientProjection - 梯度投影法
3. ActivationCorrelation - 激活相关性引导
4. Hybrid - 混合策略

创建日期: 2025-12-20
版本: v1.0
"""

import torch
import torch.nn as nn
from typing import Optional, Tuple, Callable, Dict, List
from abc import ABC, abstractmethod
import random


class GrowthStrategy(ABC):
    """连接生长策略基类"""
    
    @abstractmethod
    def select_candidates(
        self, 
        layer: nn.Module, 
        num_grow: int,
        **kwargs
    ) -> torch.Tensor:
        """
        选择生长候选连接
        
        Args:
            layer: 稀疏层 (SparseLifeLinear 或 SparseLifeConv2d)
            num_grow: 需要生长的连接数
            **kwargs: 额外参数（如激活值、梯度等）
        
        Returns:
            候选连接索引 [2, num_grow] 或 [4, num_grow] (卷积)
        """
        pass
    
    @property
    @abstractmethod
    def name(self) -> str:
        """策略名称"""
        pass


class RandomGrowthStrategy(GrowthStrategy):
    """
    随机生长策略（基线）
    
    在当前不存在的连接位置中随机选择。
    
    优点：简单、快速、无偏
    缺点：效率低，可能选择无用连接
    """
    
    @property
    def name(self) -> str:
        return "Random"
    
    def select_candidates(
        self, 
        layer: nn.Module, 
        num_grow: int,
        **kwargs
    ) -> torch.Tensor:
        """随机选择候选连接"""
        from src.core.sparse_life_linear import SparseLifeLinear
        from src.core.sparse_life_conv import SparseLifeConv2d
        
        device = layer.weight_values.device if hasattr(layer, 'weight_values') else \
                 layer.connection_weights.device
        
        if isinstance(layer, SparseLifeLinear):
            return self._select_linear(layer, num_grow, device)
        elif isinstance(layer, SparseLifeConv2d):
            return self._select_conv2d(layer, num_grow, device)
        else:
            raise TypeError(f"Unsupported layer type: {type(layer)}")
    
    def _select_linear(self, layer, num_grow: int, device) -> torch.Tensor:
        """线性层随机选择"""
        # 构建现有连接集合
        existing = set(zip(
            layer.edge_indices[0].tolist(),
            layer.edge_indices[1].tolist()
        ))
        
        # 生成所有可能位置
        all_possible = [
            (i, j)
            for i in range(layer.out_features)
            for j in range(layer.in_features)
            if (i, j) not in existing
        ]
        
        if not all_possible:
            return torch.empty((2, 0), dtype=torch.long, device=device)
        
        # 随机选择
        selected = random.sample(all_possible, min(num_grow, len(all_possible)))
        return torch.tensor(selected, dtype=torch.long, device=device).T
    
    def _select_conv2d(self, layer, num_grow: int, device) -> torch.Tensor:
        """卷积层随机选择"""
        existing = set(zip(
            layer.connection_indices[0].tolist(),
            layer.connection_indices[1].tolist(),
            layer.connection_indices[2].tolist(),
            layer.connection_indices[3].tolist()
        ))
        
        kh, kw = layer.kernel_size
        all_possible = [
            (oc, ic, h, w)
            for oc in range(layer.out_channels)
            for ic in range(layer.in_channels)
            for h in range(kh)
            for w in range(kw)
            if (oc, ic, h, w) not in existing
        ]
        
        if not all_possible:
            return torch.empty((4, 0), dtype=torch.long, device=device)
        
        selected = random.sample(all_possible, min(num_grow, len(all_possible)))
        return torch.tensor(selected, dtype=torch.long, device=device).T


class GradientProjectionStrategy(GrowthStrategy):
    """
    梯度投影生长策略
    
    理论基础：
    对于不存在的连接 (i,j)，其"潜在梯度"可以通过相邻连接的梯度信息估计。
    
    估计方法：
    1. 对于输出神经元 i：获取其所有现有连接的平均梯度幅值
    2. 对于输入神经元 j：获取其所有现有连接的平均梯度幅值
    3. 潜在重要性 = α * grad_out[i] + (1-α) * grad_in[j]
    
    选择潜在重要性最高的位置生长。
    
    参考文献：
    - RigL (Evci et al., 2020) 使用类似思想进行稀疏连接调整
    """
    
    def __init__(self, alpha: float = 0.5):
        """
        Args:
            alpha: 输出梯度与输入梯度的权重平衡系数 (0-1)
        """
        self.alpha = alpha
        self._cached_grad_out = None
        self._cached_grad_in = None
    
    @property
    def name(self) -> str:
        return f"GradientProjection(α={self.alpha})"
    
    def cache_gradients(self, layer: nn.Module):
        """
        缓存层的梯度信息（需要在 backward 后调用）
        
        Args:
            layer: 稀疏层
        """
        from src.core.sparse_life_linear import SparseLifeLinear
        from src.core.sparse_life_conv import SparseLifeConv2d
        
        if isinstance(layer, SparseLifeLinear):
            if layer.weight_values.grad is None:
                return
            
            grad = layer.weight_values.grad.abs()
            indices = layer.edge_indices
            
            # 计算每个输出神经元的平均梯度
            grad_out = torch.zeros(layer.out_features, device=grad.device)
            count_out = torch.zeros(layer.out_features, device=grad.device)
            grad_out.scatter_add_(0, indices[0], grad)
            count_out.scatter_add_(0, indices[0], torch.ones_like(grad))
            self._cached_grad_out = grad_out / (count_out + 1e-8)
            
            # 计算每个输入神经元的平均梯度
            grad_in = torch.zeros(layer.in_features, device=grad.device)
            count_in = torch.zeros(layer.in_features, device=grad.device)
            grad_in.scatter_add_(0, indices[1], grad)
            count_in.scatter_add_(0, indices[1], torch.ones_like(grad))
            self._cached_grad_in = grad_in / (count_in + 1e-8)
            
        elif isinstance(layer, SparseLifeConv2d):
            if layer.connection_weights.grad is None:
                return
            
            grad = layer.connection_weights.grad.abs()
            indices = layer.connection_indices
            
            # 输出通道梯度
            grad_out = torch.zeros(layer.out_channels, device=grad.device)
            count_out = torch.zeros(layer.out_channels, device=grad.device)
            grad_out.scatter_add_(0, indices[0], grad)
            count_out.scatter_add_(0, indices[0], torch.ones_like(grad))
            self._cached_grad_out = grad_out / (count_out + 1e-8)
            
            # 输入通道梯度
            grad_in = torch.zeros(layer.in_channels, device=grad.device)
            count_in = torch.zeros(layer.in_channels, device=grad.device)
            grad_in.scatter_add_(0, indices[1], grad)
            count_in.scatter_add_(0, indices[1], torch.ones_like(grad))
            self._cached_grad_in = grad_in / (count_in + 1e-8)
    
    def select_candidates(
        self, 
        layer: nn.Module, 
        num_grow: int,
        **kwargs
    ) -> torch.Tensor:
        """基于梯度投影选择候选"""
        from src.core.sparse_life_linear import SparseLifeLinear
        from src.core.sparse_life_conv import SparseLifeConv2d
        
        # 如果没有缓存的梯度信息，退化为随机选择
        if self._cached_grad_out is None or self._cached_grad_in is None:
            print("[GradientProjection] No cached gradients, falling back to random")
            return RandomGrowthStrategy().select_candidates(layer, num_grow)
        
        device = self._cached_grad_out.device
        
        if isinstance(layer, SparseLifeLinear):
            return self._select_linear_gradient(layer, num_grow, device)
        elif isinstance(layer, SparseLifeConv2d):
            return self._select_conv2d_gradient(layer, num_grow, device)
        else:
            return RandomGrowthStrategy().select_candidates(layer, num_grow)
    
    def _select_linear_gradient(self, layer, num_grow: int, device) -> torch.Tensor:
        """线性层梯度投影选择"""
        existing = set(zip(
            layer.edge_indices[0].tolist(),
            layer.edge_indices[1].tolist()
        ))
        
        # 计算所有可能位置的潜在重要性
        candidates = []
        for i in range(layer.out_features):
            for j in range(layer.in_features):
                if (i, j) not in existing:
                    importance = (
                        self.alpha * self._cached_grad_out[i] + 
                        (1 - self.alpha) * self._cached_grad_in[j]
                    )
                    candidates.append((i, j, importance.item()))
        
        if not candidates:
            return torch.empty((2, 0), dtype=torch.long, device=device)
        
        # 按重要性排序，选择 Top-K
        candidates.sort(key=lambda x: x[2], reverse=True)
        selected = [(c[0], c[1]) for c in candidates[:num_grow]]
        
        return torch.tensor(selected, dtype=torch.long, device=device).T
    
    def _select_conv2d_gradient(self, layer, num_grow: int, device) -> torch.Tensor:
        """卷积层梯度投影选择"""
        existing = set(zip(
            layer.connection_indices[0].tolist(),
            layer.connection_indices[1].tolist(),
            layer.connection_indices[2].tolist(),
            layer.connection_indices[3].tolist()
        ))
        
        kh, kw = layer.kernel_size
        candidates = []
        
        for oc in range(layer.out_channels):
            for ic in range(layer.in_channels):
                importance = (
                    self.alpha * self._cached_grad_out[oc] + 
                    (1 - self.alpha) * self._cached_grad_in[ic]
                )
                # 对于卷积核内的每个位置
                for h in range(kh):
                    for w in range(kw):
                        if (oc, ic, h, w) not in existing:
                            # 中心位置可能更重要
                            center_bonus = 1.0 if (h == kh // 2 and w == kw // 2) else 0.5
                            candidates.append((oc, ic, h, w, importance.item() * center_bonus))
        
        if not candidates:
            return torch.empty((4, 0), dtype=torch.long, device=device)
        
        candidates.sort(key=lambda x: x[4], reverse=True)
        selected = [(c[0], c[1], c[2], c[3]) for c in candidates[:num_grow]]
        
        return torch.tensor(selected, dtype=torch.long, device=device).T


class ActivationCorrelationStrategy(GrowthStrategy):
    """
    激活相关性引导生长策略
    
    理论基础：
    如果输入神经元 j 的激活与输出神经元 i 的激活高度相关，
    则 (i,j) 连接可能是重要的。
    
    计算方法：
    1. 收集一批样本的激活值
    2. 计算输入-输出激活的相关性矩阵
    3. 在高相关位置添加连接
    
    注意：需要在推理模式下收集激活值。
    """
    
    def __init__(self, min_samples: int = 32):
        """
        Args:
            min_samples: 计算相关性所需的最小样本数
        """
        self.min_samples = min_samples
        self._input_activations: List[torch.Tensor] = []
        self._output_activations: List[torch.Tensor] = []
        self._correlation_matrix: Optional[torch.Tensor] = None
    
    @property
    def name(self) -> str:
        return f"ActivationCorrelation(samples≥{self.min_samples})"
    
    def register_hook(self, layer: nn.Module):
        """
        注册前向钩子以收集激活值
        
        Returns:
            (input_hook_handle, output_hook_handle)
        """
        def input_hook(module, input, output):
            if len(self._input_activations) < self.min_samples * 2:
                # 保存输入（展平）
                inp = input[0].detach()
                if inp.dim() > 2:
                    inp = inp.flatten(2).mean(dim=2)  # 卷积：取空间平均
                self._input_activations.append(inp.cpu())
        
        def output_hook(module, input, output):
            if len(self._output_activations) < self.min_samples * 2:
                out = output.detach()
                if out.dim() > 2:
                    out = out.flatten(2).mean(dim=2)
                self._output_activations.append(out.cpu())
        
        h1 = layer.register_forward_hook(
            lambda m, i, o: input_hook(m, i, o)
        )
        h2 = layer.register_forward_hook(output_hook)
        
        return h1, h2
    
    def compute_correlation(self):
        """计算相关性矩阵"""
        if len(self._input_activations) < self.min_samples:
            print(f"[ActivationCorrelation] Not enough samples: "
                  f"{len(self._input_activations)} < {self.min_samples}")
            return
        
        # 拼接激活值
        input_acts = torch.cat(self._input_activations, dim=0)  # [N, in_features]
        output_acts = torch.cat(self._output_activations, dim=0)  # [N, out_features]
        
        # 标准化
        input_norm = (input_acts - input_acts.mean(0)) / (input_acts.std(0) + 1e-8)
        output_norm = (output_acts - output_acts.mean(0)) / (output_acts.std(0) + 1e-8)
        
        # 计算相关性矩阵 [out_features, in_features]
        self._correlation_matrix = torch.mm(output_norm.T, input_norm) / input_acts.size(0)
        
        print(f"[ActivationCorrelation] Computed correlation matrix: "
              f"{self._correlation_matrix.shape}")
    
    def reset(self):
        """重置缓存的激活值"""
        self._input_activations = []
        self._output_activations = []
        self._correlation_matrix = None
    
    def select_candidates(
        self, 
        layer: nn.Module, 
        num_grow: int,
        **kwargs
    ) -> torch.Tensor:
        """基于激活相关性选择候选"""
        from src.core.sparse_life_linear import SparseLifeLinear
        
        if self._correlation_matrix is None:
            self.compute_correlation()
        
        if self._correlation_matrix is None:
            print("[ActivationCorrelation] No correlation matrix, falling back to random")
            return RandomGrowthStrategy().select_candidates(layer, num_grow)
        
        if isinstance(layer, SparseLifeLinear):
            return self._select_linear_correlation(layer, num_grow)
        else:
            # 卷积层需要特殊处理
            return RandomGrowthStrategy().select_candidates(layer, num_grow)
    
    def _select_linear_correlation(self, layer, num_grow: int) -> torch.Tensor:
        """线性层相关性选择"""
        device = layer.weight_values.device
        corr = self._correlation_matrix.abs().to(device)
        
        # 将现有连接的相关性设为 -inf
        existing_mask = torch.zeros_like(corr, dtype=torch.bool)
        existing_mask[layer.edge_indices[0], layer.edge_indices[1]] = True
        corr[existing_mask] = float('-inf')
        
        # 选择相关性最高的位置
        flat_corr = corr.flatten()
        num_grow = min(num_grow, (flat_corr != float('-inf')).sum().item())
        
        if num_grow == 0:
            return torch.empty((2, 0), dtype=torch.long, device=device)
        
        top_indices = torch.topk(flat_corr, num_grow).indices
        rows = top_indices // layer.in_features
        cols = top_indices % layer.in_features
        
        return torch.stack([rows, cols])


class HybridGrowthStrategy(GrowthStrategy):
    """
    混合生长策略
    
    结合多种策略的优势：
    - 50% 梯度投影
    - 30% 激活相关性
    - 20% 随机（保持探索性）
    
    比例可配置。
    """
    
    def __init__(
        self, 
        gradient_ratio: float = 0.5,
        correlation_ratio: float = 0.3,
        random_ratio: float = 0.2,
        gradient_alpha: float = 0.5
    ):
        """
        Args:
            gradient_ratio: 梯度投影策略的比例
            correlation_ratio: 激活相关性策略的比例
            random_ratio: 随机策略的比例
            gradient_alpha: 梯度投影策略的 alpha 参数
        """
        assert abs(gradient_ratio + correlation_ratio + random_ratio - 1.0) < 1e-6, \
            "Ratios must sum to 1.0"
        
        self.gradient_ratio = gradient_ratio
        self.correlation_ratio = correlation_ratio
        self.random_ratio = random_ratio
        
        self.gradient_strategy = GradientProjectionStrategy(alpha=gradient_alpha)
        self.correlation_strategy = ActivationCorrelationStrategy()
        self.random_strategy = RandomGrowthStrategy()
    
    @property
    def name(self) -> str:
        return f"Hybrid(grad={self.gradient_ratio:.0%},corr={self.correlation_ratio:.0%},rand={self.random_ratio:.0%})"
    
    def cache_gradients(self, layer: nn.Module):
        """缓存梯度（代理到梯度策略）"""
        self.gradient_strategy.cache_gradients(layer)
    
    def register_correlation_hook(self, layer: nn.Module):
        """注册相关性收集钩子"""
        return self.correlation_strategy.register_hook(layer)
    
    def compute_correlation(self):
        """计算相关性矩阵"""
        self.correlation_strategy.compute_correlation()
    
    def select_candidates(
        self, 
        layer: nn.Module, 
        num_grow: int,
        **kwargs
    ) -> torch.Tensor:
        """混合选择候选"""
        device = layer.weight_values.device if hasattr(layer, 'weight_values') else \
                 layer.connection_weights.device
        
        # 计算各策略的生长数量
        n_gradient = int(num_grow * self.gradient_ratio)
        n_correlation = int(num_grow * self.correlation_ratio)
        n_random = num_grow - n_gradient - n_correlation  # 确保总数正确
        
        candidates_list = []
        
        # 1. 梯度投影选择
        if n_gradient > 0:
            grad_candidates = self.gradient_strategy.select_candidates(layer, n_gradient)
            if grad_candidates.numel() > 0:
                candidates_list.append(grad_candidates)
        
        # 2. 相关性选择
        if n_correlation > 0:
            corr_candidates = self.correlation_strategy.select_candidates(layer, n_correlation)
            if corr_candidates.numel() > 0:
                candidates_list.append(corr_candidates)
        
        # 3. 随机选择
        if n_random > 0:
            rand_candidates = self.random_strategy.select_candidates(layer, n_random)
            if rand_candidates.numel() > 0:
                candidates_list.append(rand_candidates)
        
        if not candidates_list:
            return torch.empty((2, 0), dtype=torch.long, device=device)
        
        # 合并并去重
        all_candidates = torch.cat(candidates_list, dim=1)
        unique_candidates = torch.unique(all_candidates, dim=1)
        
        return unique_candidates


# ============================================================
# 策略工厂
# ============================================================

def get_growth_strategy(name: str, **kwargs) -> GrowthStrategy:
    """
    获取生长策略实例
    
    Args:
        name: 策略名称 ('random', 'gradient', 'correlation', 'hybrid')
        **kwargs: 策略参数
    
    Returns:
        策略实例
    """
    strategies = {
        'random': RandomGrowthStrategy,
        'gradient': GradientProjectionStrategy,
        'correlation': ActivationCorrelationStrategy,
        'hybrid': HybridGrowthStrategy,
    }
    
    if name.lower() not in strategies:
        raise ValueError(f"Unknown strategy: {name}. Available: {list(strategies.keys())}")
    
    return strategies[name.lower()](**kwargs)

