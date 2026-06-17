"""
有丝分裂追踪器 (Mitosis Tracker)

追踪神经元分裂对，计算分化健康指数（DHI）。

迁移来源：DynamicPhysicalSparsity/src/monitoring/mitosis_tracker.py

说明：
- 这是一个“研究型监控模块”，默认不强制接入训练流程。
- 需要模型在执行 mitosis 生长时调用 `register_pair(...)` 才能追踪。
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core.dpp_unit_conv import DPPUnitConv2d
from ..core.dpp_unit_linear import DPPUnitLinear


class MitosisTracker:
    """
    有丝分裂追踪器

    DHI = α(1 - |CosSim|) + β(1 - CKA) + γ·GradDiv
    """

    def __init__(
        self,
        dhi_threshold_fail: float = 0.4,
        dhi_threshold_success: float = 0.7,
        track_duration: int = 200,
        alpha: float = 0.2,
        beta: float = 0.5,
        gamma: float = 0.3,
    ):
        self.dhi_threshold_fail = dhi_threshold_fail
        self.dhi_threshold_success = dhi_threshold_success
        self.track_duration = track_duration
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma

        # {(layer_idx, parent_idx, child_idx): birth_step}
        self.pairs: Dict[Tuple[int, int, int], int] = {}
        self.dhi_history: Dict[Tuple[int, int, int], List[float]] = defaultdict(list)
        self.pair_status: Dict[Tuple[int, int, int], str] = {}

        self.low_dhi_neurons: set[Tuple[int, int]] = set()
        self.current_step = 0

        self.activation_cache: Dict[int, torch.Tensor] = {}
        self.hooks: List[torch.utils.hooks.RemovableHandle] = []
        self.enable_activation_cache = False

    def register_hooks(self, model: nn.Module):
        """注册 Forward Hooks 捕获激活值（用于 CKA）。"""
        self.remove_hooks()
        self.activation_cache.clear()

        def get_activation_hook(module_id: int):
            def hook(_m, _inp, out):
                if self.enable_activation_cache:
                    self.activation_cache[module_id] = out.detach()
            return hook

        for module in model.modules():
            if isinstance(module, (DPPUnitLinear, DPPUnitConv2d)):
                handle = module.register_forward_hook(get_activation_hook(id(module)))
                self.hooks.append(handle)

        print(f"[MitosisTracker] Registered {len(self.hooks)} activation hooks")

    def remove_hooks(self):
        for h in self.hooks:
            h.remove()
        self.hooks.clear()
        self.activation_cache.clear()

    def enable_caching(self):
        self.enable_activation_cache = True

    def disable_caching(self):
        self.enable_activation_cache = False
        self.activation_cache.clear()

    def step(self, n: int = 1):
        self.current_step += int(n)

    def register_pair(
        self,
        layer_idx: int,
        parent_idx: int,
        child_idx: int,
        step: Optional[int] = None,
    ):
        if step is None:
            step = self.current_step

        pair_id = (layer_idx, parent_idx, child_idx)
        self.pairs[pair_id] = step
        self.pair_status[pair_id] = "tracking"
        print(
            f"[MitosisTracker] Registered pair: Layer {layer_idx}, "
            f"Parent {parent_idx}, Child {child_idx} at step {step}"
        )

    @torch.no_grad()
    def compute_cosine_similarity(self, layer: nn.Module, idx1: int, idx2: int) -> float:
        if isinstance(layer, DPPUnitLinear):
            w1 = layer.weight[idx1]
            w2 = layer.weight[idx2]
        elif isinstance(layer, DPPUnitConv2d):
            w1 = layer.weight[idx1]
            w2 = layer.weight[idx2]
        else:
            return 0.0

        w1_flat = w1.flatten()
        w2_flat = w2.flatten()
        cos_sim = F.cosine_similarity(w1_flat.unsqueeze(0), w2_flat.unsqueeze(0), dim=1)
        return float(cos_sim.item())

    @torch.no_grad()
    def compute_cka(self, activation1: torch.Tensor, activation2: torch.Tensor) -> float:
        if activation1.dim() > 1:
            activation1 = activation1.flatten(1).mean(1)
        if activation2.dim() > 1:
            activation2 = activation2.flatten(1).mean(1)

        a1 = activation1 - activation1.mean()
        a2 = activation2 - activation2.mean()

        numerator = (a1 * a2).sum() ** 2
        denominator = (a1**2).sum() * (a2**2).sum()
        if denominator < 1e-10:
            return 1.0

        cka = (numerator / denominator).item()
        return float(np.clip(cka, 0.0, 1.0))

    @torch.no_grad()
    def compute_gradient_divergence(self, layer: nn.Module, idx1: int, idx2: int) -> float:
        if not hasattr(layer, "weight") or layer.weight.grad is None:
            return 0.0

        if isinstance(layer, (DPPUnitLinear, DPPUnitConv2d)):
            g1 = layer.weight.grad[idx1]
            g2 = layer.weight.grad[idx2]
        else:
            return 0.0

        g1_flat = g1.flatten()
        g2_flat = g2.flatten()
        cos_sim = F.cosine_similarity(g1_flat.unsqueeze(0), g2_flat.unsqueeze(0), dim=1)
        return float(1.0 - cos_sim.item())

    @torch.no_grad()
    def compute_dhi(
        self,
        layer: nn.Module,
        idx1: int,
        idx2: int,
        activation1: Optional[torch.Tensor] = None,
        activation2: Optional[torch.Tensor] = None,
    ) -> float:
        cos_sim = self.compute_cosine_similarity(layer, idx1, idx2)
        cos_term = 1.0 - abs(cos_sim)

        cka_term = 0.0
        if activation1 is not None and activation2 is not None:
            cka = self.compute_cka(activation1, activation2)
            cka_term = 1.0 - cka

        grad_div = self.compute_gradient_divergence(layer, idx1, idx2)

        dhi = self.alpha * cos_term + self.beta * cka_term + self.gamma * grad_div
        return float(np.clip(dhi, 0.0, 2.0))

    @torch.no_grad()
    def update_pair_metrics(
        self,
        layer_idx: int,
        layer: nn.Module,
        parent_idx: int,
        child_idx: int,
        module_id_for_activation: Optional[int] = None,
    ) -> float:
        pair_id = (layer_idx, parent_idx, child_idx)
        if pair_id not in self.pairs:
            return 0.0

        birth = self.pairs[pair_id]
        age = self.current_step - birth
        if age > self.track_duration:
            if self.pair_status.get(pair_id) == "tracking":
                self.pair_status[pair_id] = "success"
            return self.dhi_history[pair_id][-1] if self.dhi_history[pair_id] else 0.0

        act = None
        if module_id_for_activation is not None and module_id_for_activation in self.activation_cache:
            act = self.activation_cache[module_id_for_activation]

        # 简化：如果有激活缓存，只取同一模块的整体激活，无法精确到 neuron/filter；
        # 因此默认只用 cos + grad_div（CKA 作为可选项，留给后续增强）。
        dhi = self.compute_dhi(layer, parent_idx, child_idx, None, None)
        self.dhi_history[pair_id].append(dhi)

        if dhi < self.dhi_threshold_fail:
            self.pair_status[pair_id] = "failed"
            self.low_dhi_neurons.add((layer_idx, child_idx))
        elif dhi > self.dhi_threshold_success:
            self.pair_status[pair_id] = "success"

        return dhi

    def get_summary(self) -> Dict[str, object]:
        status_counts = defaultdict(int)
        for st in self.pair_status.values():
            status_counts[st] += 1

        return {
            "pairs_total": len(self.pairs),
            "status_counts": dict(status_counts),
            "low_dhi_neurons": len(self.low_dhi_neurons),
            "current_step": self.current_step,
        }

