"""
梯度流监控器 (Gradient Flow Monitor)

监控各层梯度流强度，检测梯度消失/爆炸。

迁移来源：DynamicPhysicalSparsity/src/monitoring/gradient_flow.py
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn


class GradientFlowMonitor:
    """
    梯度流监控器

    核心功能：
    1. 监控每层参数的梯度范数
    2. 检测梯度消失/爆炸
    3. 提供 EMA 平滑与历史统计
    """

    def __init__(
        self,
        model: Union[nn.Module, List[nn.Module]],
        gradient_vanish_threshold: float = 1e-6,
        gradient_explode_threshold: float = 100.0,
        ema_beta: float = 0.95,
    ):
        self.model = model
        self.vanish_threshold = gradient_vanish_threshold
        self.explode_threshold = gradient_explode_threshold
        self.ema_beta = ema_beta

        self.gradient_flow_history: Dict[str, List[float]] = defaultdict(list)
        self.gradient_flow_ema: Dict[str, float] = {}

        self.vanish_count: Dict[str, int] = defaultdict(int)
        self.explode_count: Dict[str, int] = defaultdict(int)
        self.total_updates = 0

        # convenience cache (THS 可用)
        self.layer_grads: Dict[str, float] = {}

    @torch.no_grad()
    def update(self, step: int | None = None):
        """API alias，与 compute_gradient_flow 等价。"""
        _ = step
        self.compute_gradient_flow()

    @torch.no_grad()
    def compute_gradient_flow(self) -> Dict[str, float]:
        """
        计算当前的梯度流强度

        Returns:
            Dict[name, grad_norm]
        """
        gradient_flow: Dict[str, float] = {}

        if isinstance(self.model, list):
            iterator = []
            for i, layer in enumerate(self.model):
                for name, param in layer.named_parameters():
                    iterator.append((f"layer_{i}.{name}", param))
        else:
            iterator = self.model.named_parameters()

        for name, param in iterator:
            if param.grad is None:
                continue

            grad_norm = param.grad.norm().item()
            gradient_flow[name] = grad_norm

            self.gradient_flow_history[name].append(grad_norm)

            if name in self.gradient_flow_ema:
                self.gradient_flow_ema[name] = (
                    self.ema_beta * self.gradient_flow_ema[name]
                    + (1.0 - self.ema_beta) * grad_norm
                )
            else:
                self.gradient_flow_ema[name] = grad_norm

            if grad_norm < self.vanish_threshold:
                self.vanish_count[name] += 1
            elif grad_norm > self.explode_threshold:
                self.explode_count[name] += 1

        self.total_updates += 1
        self.layer_grads = dict(self.gradient_flow_ema)
        return gradient_flow

    @torch.no_grad()
    def get_min_gradient_flow(self, use_ema: bool = True) -> float:
        if use_ema and self.gradient_flow_ema:
            return float(min(self.gradient_flow_ema.values()))

        if self.gradient_flow_history:
            latest = [
                hist[-1] for hist in self.gradient_flow_history.values() if hist
            ]
            return float(min(latest)) if latest else 0.0

        return 0.0

    @torch.no_grad()
    def get_avg_gradient_flow(self, use_ema: bool = True) -> float:
        if use_ema and self.gradient_flow_ema:
            return float(np.mean(list(self.gradient_flow_ema.values())))

        if self.gradient_flow_history:
            latest = [
                hist[-1] for hist in self.gradient_flow_history.values() if hist
            ]
            return float(np.mean(latest)) if latest else 0.0

        return 0.0

    @torch.no_grad()
    def detect_gradient_anomalies(self) -> Dict[str, List[str]]:
        anomalies = {"vanishing": [], "exploding": []}
        for name, v in self.gradient_flow_ema.items():
            if v < self.vanish_threshold:
                anomalies["vanishing"].append(name)
            elif v > self.explode_threshold:
                anomalies["exploding"].append(name)
        return anomalies

    @torch.no_grad()
    def get_summary(self) -> Dict[str, object]:
        anomalies = self.detect_gradient_anomalies()
        return {
            "min_flow": self.get_min_gradient_flow(),
            "avg_flow": self.get_avg_gradient_flow(),
            "max_flow": float(max(self.gradient_flow_ema.values()))
            if self.gradient_flow_ema
            else 0.0,
            "vanishing_layers": len(anomalies["vanishing"]),
            "exploding_layers": len(anomalies["exploding"]),
            "vanishing_layer_names": anomalies["vanishing"],
            "exploding_layer_names": anomalies["exploding"],
            "total_layers_monitored": len(self.gradient_flow_ema),
            "total_updates": self.total_updates,
        }

    def plot_gradient_flow(
        self, figsize: Tuple[int, int] = (12, 6), save_path: Optional[str] = None
    ):
        """
        绘制梯度流演化曲线（需要 matplotlib）。
        """
        import matplotlib.pyplot as plt

        if not self.gradient_flow_history:
            return

        plt.figure(figsize=figsize)
        for name, history in self.gradient_flow_history.items():
            if len(history) < 2:
                continue
            plt.plot(history, alpha=0.5, label=name)

        plt.yscale("log")
        plt.title("Gradient Flow Over Time (log scale)")
        plt.xlabel("Update Step")
        plt.ylabel("Gradient Norm")
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=200)
            plt.close()
        else:
            plt.show()

