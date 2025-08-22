"""
Life layers used by Life Neural Network (LNN) experiments.

This file contains a minimal, dependency-only subset adapted from
life_neural_network.md to avoid duplication and to keep a clean surface
for import in training scripts.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class LifeLinear(nn.Module):
    """Linear layer with LifeScore, online masking, compact and regrow.

    This is a compact version aligned with the documentation. For full
    details and rationale, refer to life_neural_network.md.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        life_init: float = 1.0,
        life_min: float = 0.0,
        life_max: float = 10.0,
        life_decay: float = 1e-3,
        ema_alpha: float = 0.9,
        ema_input_alpha: float = 0.95,
        death_threshold: float = 0.1,
        kill_fraction_max: float = 0.1,
        name: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.name = name or f"LifeLinear({in_features}->{out_features})"

        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.empty(out_features)) if bias else None
        nn.init.kaiming_normal_(self.weight, nonlinearity="linear")
        if self.bias is not None:
            nn.init.zeros_(self.bias)

        self.register_buffer("life", torch.full((out_features,), float(life_init)))
        self.register_buffer("alive_mask", torch.ones(out_features, dtype=torch.bool))
        self.register_buffer("ema_importance", torch.zeros(out_features))
        self.register_buffer("ema_input_magnitude", torch.zeros(in_features))

        self.life_min = float(life_min)
        self.life_max = float(life_max)
        self.life_decay = float(life_decay)
        self.ema_alpha = float(ema_alpha)
        self.ema_input_alpha = float(ema_input_alpha)
        self.death_threshold = float(death_threshold)
        self.kill_fraction_max = float(kill_fraction_max)
        self.life_init_default = float(life_init)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            with torch.no_grad():
                if x.dim() == 2 and x.size(1) == self.in_features:
                    stat = x.detach().abs().mean(dim=0)
                else:
                    stat = x.detach().abs().view(-1, self.in_features).mean(dim=0)
                self.ema_input_magnitude.mul_(self.ema_input_alpha).add_(stat * (1.0 - self.ema_input_alpha))
        z = F.linear(x, self.weight, self.bias)
        if self.training:
            self._attach_importance_hook(z)
        if self.alive_mask is not None:
            z = z * self.alive_mask.to(z.dtype).view(1, -1)
        return z

    def _attach_importance_hook(self, z: torch.Tensor) -> None:
        z_detached = z.detach()

        def hook_fn(grad: torch.Tensor) -> None:
            with torch.no_grad():
                imp = (z_detached.abs() * grad.abs()).mean(dim=0)
                self.ema_importance.mul_(self.ema_alpha).add_(imp * (1.0 - self.ema_alpha))

        z.register_hook(hook_fn)

    @torch.no_grad()
    def step_life(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        使用 EMA 重要性更新寿命，返回 (alive_indices, dead_indices)
        """
        # If kill_fraction_max is 0.0, this layer is explicitly protected from pruning.
        # Return all active indices and no dead indices.
        if self.kill_fraction_max == 0.0:
            d = self.life.device
            return torch.where(self.alive_mask)[0].to(d), torch.arange(0, device=d)

        u = self.ema_importance
        if u.numel() == 0:
            d = self.life.device
            return torch.arange(0, device=d), torch.arange(0, device=d)
        u_mean, u_std = u.mean(), u.std().clamp_min(1e-6)
        u_norm = (u - u_mean) / u_std
        life_new = self.life * (1.0 - self.life_decay)
        life_new = life_new + 0.10 * torch.clamp(u_norm, min=0.0) - 0.05 * torch.clamp(-u_norm, min=0.0)
        life_new = life_new.clamp(self.life_min, self.life_max)
        self.life.copy_(life_new)

        dead_mask = self.life < self.death_threshold
        num_out = self.out_features
        max_kill = max(1, int(self.kill_fraction_max * num_out))
        dead_indices = torch.where(dead_mask)[0]
        if dead_indices.numel() > max_kill:
            order_within_dead = torch.argsort(self.life[dead_mask])
            dead_indices = dead_indices[order_within_dead[:max_kill]]
        if dead_indices.numel() > 0:
            self.alive_mask[dead_indices] = False
            if not torch.any(self.alive_mask):
                best_idx = torch.argmax(self.life)
                self.alive_mask[best_idx] = True
        alive_indices = torch.where(self.alive_mask)[0]
        return alive_indices, dead_indices

    @torch.no_grad()
    def compact_out(self) -> Tuple["LifeLinear", torch.Tensor]:
        alive_idx = torch.where(self.alive_mask)[0]
        if alive_idx.numel() == 0 and self.out_features > 0:
            _, best_idx = torch.max(self.life, dim=0)
            alive_idx = best_idx.view(1)
        if alive_idx.numel() == self.out_features:
            return self, alive_idx
        new_layer = LifeLinear(
            in_features=self.in_features,
            out_features=int(alive_idx.numel()),
            bias=self.bias is not None,
            life_init=self.life_init_default,
            life_min=self.life_min,
            life_max=self.life_max,
            life_decay=self.life_decay,
            ema_alpha=self.ema_alpha,
            ema_input_alpha=self.ema_input_alpha,
            death_threshold=self.death_threshold,
            kill_fraction_max=self.kill_fraction_max,
            name=self.name + "[compact]",
        )
        new_layer.to(device=self.weight.device, dtype=self.weight.dtype)
        new_layer.weight.copy_(self.weight[alive_idx, :])
        if self.bias is not None:
            new_layer.bias.copy_(self.bias[alive_idx])
        new_layer.life.copy_(self.life[alive_idx].clamp(self.life_min, self.life_max))
        new_layer.alive_mask.copy_(torch.ones_like(new_layer.alive_mask, dtype=torch.bool))
        new_layer.ema_importance.copy_(self.ema_importance[alive_idx])
        new_layer.ema_input_magnitude.copy_(self.ema_input_magnitude)
        return new_layer, alive_idx

    @torch.no_grad()
    def shrink_input_inplace(self, keep_input_indices: torch.Tensor) -> None:
        keep_input_indices = keep_input_indices.to(self.weight.device)
        new_w = self.weight[:, keep_input_indices].contiguous()
        self.weight.set_(new_w)
        self.in_features = int(keep_input_indices.numel())
        new_ema = self.ema_input_magnitude[keep_input_indices].contiguous()
        self.ema_input_magnitude.set_(new_ema)

    @torch.no_grad()
    def expand_input_inplace(self, num_new: int, init_scale: float = 0.1) -> None:
        if num_new <= 0:
            return
        device, dtype = self.weight.device, self.weight.dtype
        new_cols = torch.empty(self.out_features, num_new, device=device, dtype=dtype)
        nn.init.kaiming_normal_(new_cols, nonlinearity="linear")
        new_cols.mul_(float(init_scale))
        self.weight.set_(torch.cat([self.weight, new_cols], dim=1))
        self.in_features = int(self.weight.size(1))
        new_ema = torch.zeros(num_new, device=device, dtype=self.ema_input_magnitude.dtype)
        self.ema_input_magnitude.set_(torch.cat([self.ema_input_magnitude, new_ema], dim=0))

    @torch.no_grad()
    def grow_out(
        self,
        num_new: int,
        init_mode: str = "targeted",
        input_bias_gamma: float = 1.0,
        init_scale: float = 1.0,
        birth_life: Optional[float] = None,
    ) -> "LifeLinear":
        if num_new <= 0:
            return self
        new_out = self.out_features + int(num_new)
        new_layer = LifeLinear(
            in_features=self.in_features,
            out_features=new_out,
            bias=self.bias is not None,
            life_init=self.life_init_default,
            life_min=self.life_min,
            life_max=self.life_max,
            life_decay=self.life_decay,
            ema_alpha=self.ema_alpha,
            ema_input_alpha=self.ema_input_alpha,
            death_threshold=self.death_threshold,
            kill_fraction_max=self.kill_fraction_max,
            name=self.name + "[regrow]",
        )
        new_layer.to(device=self.weight.device, dtype=self.weight.dtype)
        new_layer.weight[:self.out_features, :].copy_(self.weight)
        if self.bias is not None:
            new_layer.bias[:self.out_features].copy_(self.bias)
        new_layer.life[:self.out_features].copy_(self.life)
        new_layer.alive_mask[:self.out_features].copy_(self.alive_mask)
        new_layer.ema_importance[:self.out_features].copy_(self.ema_importance)
        new_layer.ema_input_magnitude.copy_(self.ema_input_magnitude)
        w_new = torch.empty(num_new, self.in_features, device=self.weight.device, dtype=self.weight.dtype)
        nn.init.kaiming_normal_(w_new, nonlinearity="linear")
        if init_mode == "targeted":
            inp = self.ema_input_magnitude
            inp = inp / (inp.mean() + 1e-6)
            if input_bias_gamma != 1.0:
                inp = torch.pow(inp.clamp_min(1e-3), input_bias_gamma)
                inp = inp / (inp.mean() + 1e-6)
            w_new = w_new * inp.view(1, -1)
        with torch.no_grad():
            row_norms = torch.linalg.vector_norm(self.weight, dim=1)
            target = torch.median(row_norms).clamp_min(1e-6)
            new_norms = torch.linalg.vector_norm(w_new, dim=1).clamp_min(1e-6)
            scale = (target / new_norms).view(-1, 1) * float(init_scale)
            w_new = w_new * scale
        new_layer.weight[self.out_features:, :].copy_(w_new)
        if self.bias is not None:
            nn.init.zeros_(new_layer.bias[self.out_features:])
        bl = float(birth_life) if birth_life is not None else max(self.life_init_default, self.death_threshold * 2.0)
        new_layer.life[self.out_features:].fill_(bl)
        new_layer.alive_mask[self.out_features:].fill_(True)
        new_layer.ema_importance[self.out_features:].zero_()
        return new_layer


class LifeSequential(nn.Module):
    """A thin sequential container that propagates shape changes across layers."""

    def __init__(self, layers: List[nn.Module]):
        super().__init__()
        self.layers = nn.ModuleList(layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for m in self.layers:
            x = m(x)
        return x

    @torch.no_grad()
    def step_life(self) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        results = []
        for m in self.layers:
            if isinstance(m, LifeLinear):
                results.append(m.step_life())
        return results

    @torch.no_grad()
    def compact(self) -> None:
        prev_alive_idx: Optional[torch.Tensor] = None
        for i, m in enumerate(self.layers):
            if prev_alive_idx is not None and isinstance(m, LifeLinear):
                m.shrink_input_inplace(prev_alive_idx)
                prev_alive_idx = None
            if isinstance(m, LifeLinear):
                new_m, alive_idx = m.compact_out()
                self.layers[i] = new_m
                prev_alive_idx = alive_idx

    @torch.no_grad()
    def regrow(
        self,
        per_layer_fraction: float = 0.05,
        min_new: int = 0,
        max_new_total: Optional[int] = None,
        strategy: str = "targeted",
        input_bias_gamma: float = 1.2,
        init_scale: float = 1.0,
        birth_life: Optional[float] = None,
    ) -> List[Tuple[int, int]]:
        total_added = 0
        results: List[Tuple[int, int]] = []
        for i, m in enumerate(self.layers):
            if not isinstance(m, LifeLinear):
                continue
            # 找到下一线性层，否则视为输出层
            next_linear_idx: Optional[int] = None
            for k in range(i + 1, len(self.layers)):
                if isinstance(self.layers[k], LifeLinear):
                    next_linear_idx = k
                    break
            if next_linear_idx is None:
                continue
            current_out = m.out_features
            k_new = max(int(round(per_layer_fraction * current_out)), int(min_new))
            if max_new_total is not None and total_added + k_new > max_new_total:
                k_new = max(0, max_new_total - total_added)
            if k_new <= 0:
                continue
            new_m = m.grow_out(
                num_new=k_new,
                init_mode=strategy,
                input_bias_gamma=float(input_bias_gamma),
                init_scale=float(init_scale),
                birth_life=birth_life,
            )
            self.layers[i] = new_m
            next_lin: LifeLinear = self.layers[next_linear_idx]  # type: ignore
            next_lin.expand_input_inplace(k_new, init_scale=0.1)
            total_added += k_new
            results.append((i, k_new))
            if max_new_total is not None and total_added >= max_new_total:
                break
        return results


