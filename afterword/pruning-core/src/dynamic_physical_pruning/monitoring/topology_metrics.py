"""
拓扑度量计算器 (Topology Metrics Calculator)

实现 Fisher 信息熵、层级熵、拓扑健康分数（THS）等度量。

迁移来源：DynamicPhysicalSparsity/src/monitoring/topology_metrics.py
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional, Union

import numpy as np
import torch

from ..core.dpp_unit_conv import DPPUnitConv2d
from ..core.dpp_unit_linear import DPPUnitLinear


DPPUnitLayer = Union[DPPUnitLinear, DPPUnitConv2d]


class TopologyMetricsCalculator:
    """
    拓扑度量计算器

    核心功能：
    1. Fisher 信息熵（神经元级）
    2. 层级 Fisher 熵
    3. 拓扑健康分数（THS：可选，依赖 GradientFlowMonitor 的最小梯度流）
    4. 多时间尺度 Fisher 聚合（可选）
    """

    def __init__(
        self,
        unit_layers: List[DPPUnitLayer],
        enable_multiscale: bool = False,
        beta_short: float = 0.9,
        beta_long: float = 0.999,
    ):
        self.unit_layers = unit_layers
        self.enable_multiscale = enable_multiscale
        self.beta_short = beta_short
        self.beta_long = beta_long

        if enable_multiscale:
            self.fisher_short: Dict[int, torch.Tensor] = {}
            self.fisher_long: Dict[int, torch.Tensor] = {}
            self.fisher_m2: Dict[int, torch.Tensor] = {}
            self._init_multiscale_storage()

    def _layer_size(self, layer: DPPUnitLayer) -> int:
        if isinstance(layer, DPPUnitLinear):
            return int(layer.out_features)
        return int(layer.out_channels)

    def _init_multiscale_storage(self):
        for layer in self.unit_layers:
            layer_id = id(layer)
            size = self._layer_size(layer)
            device = layer.weight.device
            self.fisher_short[layer_id] = torch.zeros(size, device=device)
            self.fisher_long[layer_id] = torch.zeros(size, device=device)
            self.fisher_m2[layer_id] = torch.zeros(size, device=device)

    @torch.no_grad()
    def compute_fisher_entropy(self) -> float:
        all_scores = []
        for layer in self.unit_layers:
            if hasattr(layer, "evaluator"):
                scores = layer.evaluator.get_score()
                all_scores.append(scores)

        if not all_scores:
            return 0.0

        flat = torch.cat(all_scores)
        if flat.sum() < 1e-10:
            return 0.0

        p = flat / (flat.sum() + 1e-10)
        p_safe = torch.clamp(p, min=1e-10)
        entropy = -(p * torch.log(p_safe)).sum()
        return float(entropy.item())

    @torch.no_grad()
    def compute_layer_entropy(self) -> float:
        layer_sums = []
        for layer in self.unit_layers:
            if hasattr(layer, "evaluator"):
                scores = layer.evaluator.get_score()
                layer_sums.append(float(scores.sum().item()))

        if not layer_sums:
            return 0.0

        total = sum(layer_sums) + 1e-10
        probs = np.array(layer_sums, dtype=np.float64) / total
        probs = np.clip(probs, 1e-10, 1.0)
        return float(-np.sum(probs * np.log(probs)))

    @torch.no_grad()
    def compute_layer_importance_distribution(self) -> Dict[str, float]:
        dist: Dict[str, float] = {}
        total = 0.0
        for i, layer in enumerate(self.unit_layers):
            if hasattr(layer, "evaluator"):
                s = float(layer.evaluator.get_score().sum().item())
                dist[f"layer_{i}"] = s
                total += s

        if total > 0:
            for k in list(dist.keys()):
                dist[k] = dist[k] / total
        return dist

    @torch.no_grad()
    def update_multiscale_fisher(self):
        if not self.enable_multiscale:
            return

        for layer in self.unit_layers:
            layer_id = id(layer)
            if not hasattr(layer, "evaluator"):
                continue

            current = layer.evaluator.get_score()
            size = current.size(0)

            need_reinit = (
                layer_id not in self.fisher_short
                or self.fisher_short[layer_id].size(0) != size
            )
            if need_reinit:
                self.fisher_short[layer_id] = current.clone()
                self.fisher_long[layer_id] = current.clone()
                self.fisher_m2[layer_id] = torch.zeros_like(current)
                continue

            self.fisher_short[layer_id] = (
                self.beta_short * self.fisher_short[layer_id]
                + (1.0 - self.beta_short) * current
            )
            self.fisher_long[layer_id] = (
                self.beta_long * self.fisher_long[layer_id]
                + (1.0 - self.beta_long) * current
            )

            delta = current - self.fisher_long[layer_id]
            self.fisher_m2[layer_id] += delta**2

    @torch.no_grad()
    def compute_fisher_variance(self, layer_id: int) -> torch.Tensor:
        if not self.enable_multiscale or layer_id not in self.fisher_m2:
            return torch.zeros(1)
        variance = self.fisher_m2[layer_id] / (torch.abs(self.fisher_long[layer_id]) + 1e-8)
        return torch.sqrt(torch.clamp(variance, min=0.0))

    @torch.no_grad()
    def compute_pruning_priority(self, layer_id: int, use_variance: bool = True) -> torch.Tensor:
        if not self.enable_multiscale or layer_id not in self.fisher_long:
            return torch.ones(1)

        f_mean = self.fisher_long[layer_id]
        if use_variance and layer_id in self.fisher_m2:
            f_std = self.compute_fisher_variance(layer_id)
            return f_mean / (f_std + 1e-6)
        return f_mean

    @torch.no_grad()
    def compute_ths(
        self,
        fisher_entropy: Optional[float] = None,
        min_gradient_flow: Optional[float] = None,
        alpha: float = 0.5,
    ) -> float:
        """
        THS（Topology Health Score）示意实现：

        - fisher_entropy 越高：结构“分布更均衡”
        - min_gradient_flow 越高：最弱梯度链路也健康

        Returns:
            0~1 的健康度分数（越高越好）
        """
        if fisher_entropy is None:
            fisher_entropy = self.compute_fisher_entropy()

        # Fisher entropy 归一化到 0~1（上界取 log(N)）
        n = 0
        for layer in self.unit_layers:
            n += self._layer_size(layer)
        max_entropy = float(np.log(max(n, 2)))
        e_norm = float(np.clip(fisher_entropy / (max_entropy + 1e-10), 0.0, 1.0))

        if min_gradient_flow is None:
            # 缺失梯度流时，退化为只看熵
            return e_norm

        # min_gradient_flow 使用对数压缩映射到 0~1
        g_norm = float(np.clip(np.log10(min_gradient_flow + 1e-12) + 12.0, 0.0, 12.0) / 12.0)

        return float(alpha * e_norm + (1.0 - alpha) * g_norm)

    def get_summary(self) -> Dict[str, object]:
        return {
            "fisher_entropy": self.compute_fisher_entropy(),
            "layer_entropy": self.compute_layer_entropy(),
            "layer_importance_distribution": self.compute_layer_importance_distribution(),
        }

