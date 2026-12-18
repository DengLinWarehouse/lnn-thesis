"""
层间耦合分析器 (Layer Coupling Analyzer / RCC)

迁移来源：DynamicPhysicalSparsity/src/monitoring/rcc_analyzer.py
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, Tuple

import torch
import torch.nn as nn


class LayerCouplingAnalyzer:
    """
    分析层间耦合强度与信息流（Forward/Backward/IO-Corr）。

    Metrics:
    1. Forward Signal Ratio (FSR): ||Output|| / ||Input||
    2. Backward Signal Ratio (BSR): ||Grad_Input|| / ||Grad_Output||
    3. Input-Output Correlation (IO-Corr): CosSim(Input, Output) if shapes match
    """

    def __init__(self, model: nn.Module):
        self.model = model
        self.hooks = []
        self.stats = defaultdict(dict)
        self.enabled = False

    def register_hooks(self, target_types: Tuple[type, ...] = (nn.Linear, nn.Conv2d)):
        self.remove_hooks()

        for name, module in self.model.named_modules():
            if not isinstance(module, target_types):
                continue

            h1 = module.register_forward_hook(
                lambda m, i, o, n=name: self._forward_hook(n, i, o)
            )
            h2 = module.register_full_backward_hook(
                lambda m, gi, go, n=name: self._backward_hook(n, gi, go)
            )
            self.hooks.extend([h1, h2])

        self.enabled = True
        print(f"[LayerCouplingAnalyzer] Registered hooks for {len(self.hooks)//2} layers")

    def remove_hooks(self):
        for h in self.hooks:
            h.remove()
        self.hooks = []
        self.enabled = False

    def _forward_hook(self, name: str, input: Tuple[torch.Tensor], output: torch.Tensor):
        if not self.enabled:
            return

        with torch.no_grad():
            x = input[0] if isinstance(input, tuple) else input
            y = output

            norm_x = x.norm().item()
            norm_y = y.norm().item()
            fsr = norm_y / (norm_x + 1e-8)

            self.stats[name]["fsr"] = fsr
            self.stats[name]["input_norm"] = norm_x
            self.stats[name]["output_norm"] = norm_y

            if x.shape == y.shape:
                x_flat = x.flatten()
                y_flat = y.flatten()
                cos_sim = torch.nn.functional.cosine_similarity(x_flat, y_flat, dim=0).item()
                self.stats[name]["io_corr"] = cos_sim
            else:
                self.stats[name]["io_corr"] = None

    def _backward_hook(
        self,
        name: str,
        grad_input: Tuple[torch.Tensor],
        grad_output: Tuple[torch.Tensor],
    ):
        if not self.enabled:
            return

        with torch.no_grad():
            if grad_input is None or grad_output is None:
                return

            gi = grad_input[0]
            go = grad_output[0]
            if gi is None or go is None:
                return

            norm_gi = gi.norm().item()
            norm_go = go.norm().item()
            bsr = norm_gi / (norm_go + 1e-8)

            self.stats[name]["bsr"] = bsr
            self.stats[name]["grad_in_norm"] = norm_gi
            self.stats[name]["grad_out_norm"] = norm_go

    def get_analysis_report(self) -> Dict[str, Dict[str, str]]:
        report: Dict[str, Dict[str, str]] = {}
        for name, data in self.stats.items():
            layer_report: Dict[str, str] = {}
            if "fsr" in data:
                layer_report["Forward Gain"] = f"{data['fsr']:.4f}"
            if "bsr" in data:
                layer_report["Backward Transmissibility"] = f"{data['bsr']:.4f}"
            if data.get("io_corr", None) is not None:
                layer_report["IO Correlation"] = f"{data['io_corr']:.4f}"

            status = []
            if data.get("fsr", 1.0) < 0.1:
                status.append("Signal Attenuation")
            if data.get("fsr", 1.0) > 10.0:
                status.append("Signal Explosion")
            if data.get("bsr", 1.0) < 0.1:
                status.append("Gradient Blocking")
            if data.get("io_corr", None) is not None and abs(data.get("io_corr", 0.0)) > 0.95:
                status.append("Redundant/Identity")

            layer_report["Status"] = ", ".join(status) if status else "Healthy"
            report[name] = layer_report

        return report

    def print_report(self):
        print("\n" + "=" * 80)
        print("Layer Coupling & Information Flow Analysis (RCC)")
        print("=" * 80)
        print(
            f"{'Layer Name':<40} | {'Fwd Gain':<10} | {'Bwd Trans':<10} | {'IO Corr':<10} | {'Status'}"
        )
        print("-" * 80)

        report = self.get_analysis_report()
        for name, metrics in report.items():
            print(
                f"{name:<40} | {metrics.get('Forward Gain', 'N/A'):<10} | "
                f"{metrics.get('Backward Transmissibility', 'N/A'):<10} | "
                f"{metrics.get('IO Correlation', 'N/A'):<10} | {metrics['Status']}"
            )
        print("=" * 80 + "\n")

