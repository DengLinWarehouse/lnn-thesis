
from __future__ import annotations
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn


# 导入 LifeLinear 以进行类型提示
from life_NN.models.life_layers import LifeLinear, LifeSequential

def find_next_linear_indices(model: nn.Module) -> Dict[int, Optional[int]]:
    mapping: Dict[int, Optional[int]] = {}
    layers = getattr(model, "layers", [])
    for i, m in enumerate(layers):
        if isinstance(m, LifeLinear):
            nxt = None
            for j in range(i + 1, len(layers)):
                if isinstance(layers[j], LifeLinear):
                    nxt = j
                    break
            mapping[i] = nxt
    return mapping


@torch.no_grad()
def capture_optimizer_snapshot(opt: torch.optim.Optimizer, model: nn.Module) -> Dict[str, Dict[str, torch.Tensor]]:
    """
    拷贝优化器动量状态的快照，按参数名存储，仅支持 Adam/AdamW 的 exp_avg/exp_avg_sq。
    需在结构手术前调用（张量形状仍为旧形状）。
    """
    name_to_state: Dict[str, Dict[str, torch.Tensor]] = {}
    name_map = dict(model.named_parameters())
    for p, st in opt.state.items():
        # 线性搜索建立 Parameter->name 的映射；工程上可缓存
        for name, q in name_map.items():
            if q is p:
                s = {}
                if "exp_avg" in st and isinstance(st["exp_avg"], torch.Tensor):
                    s["exp_avg"] = st["exp_avg"].detach().clone()
                if "exp_avg_sq" in st and isinstance(st["exp_avg_sq"], torch.Tensor):
                    s["exp_avg_sq"] = st["exp_avg_sq"].detach().clone()
                if len(s) > 0:
                    name_to_state[name] = s
                break
    return name_to_state


@torch.no_grad()
def rebuild_adam_with_state(
    model: nn.Module,
    old_opt: torch.optim.Optimizer,
    old_state_by_name: Dict[str, Dict[str, torch.Tensor]],
    compact_logs: Dict[int, torch.Tensor],  # 层索引 -> alive_idx（压缩保留行，来自压缩前）
    regrow_logs: Dict[int, int],           # 层索引 -> 新增行数 k_new
) -> torch.optim.Optimizer:
    """
    重建 Adam 并将动量状态迁移到新张量形状：
    - 对被压缩的层：按 alive_idx gather 对应行/列
    - 对再生的层：对新增行/列的状态置零
    注意：仅迁移 LifeLinear 的 (weight, bias)。
    """
    # 1) 读取旧超参
    defaults = old_opt.defaults
    lr = defaults.get("lr", 1e-3)
    betas = defaults.get("betas", (0.9, 0.999))
    eps = defaults.get("eps", 1e-8)
    wd = defaults.get("weight_decay", 0.0)

    # 2) 重建 Adam
    new_opt = torch.optim.Adam(model.parameters(), lr=lr, betas=betas, eps=eps, weight_decay=wd)

    # 3) 按日志进行状态迁移
    name_to_param = dict(model.named_parameters())
    layers = getattr(model, "layers", [])
    next_map = find_next_linear_indices(model)
    for i, m in enumerate(layers):
        if not isinstance(m, LifeLinear):
            continue

        li_prefix = f"layers.{i}."
        alive_idx = compact_logs.get(i, None)
        k_new = regrow_logs.get(i, 0)
        # weight
        w_name = li_prefix + "weight"
        if w_name in name_to_param and w_name in old_state_by_name:
            w = name_to_param[w_name]
            st = new_opt.state[w]
            prev = old_state_by_name[w_name]
            ea_old, es_old = prev.get("exp_avg"), prev.get("exp_avg_sq")
            if ea_old is not None and es_old is not None:
                if alive_idx is not None:
                    st["exp_avg"] = ea_old[alive_idx, :].clone()
                    st["exp_avg_sq"] = es_old[alive_idx, :].clone()
                else:
                    st["exp_avg"] = ea_old.clone()
                    st["exp_avg_sq"] = es_old.clone()
                if k_new > 0:
                    st["exp_avg"] = torch.cat([st["exp_avg"], torch.zeros(k_new, w.size(1), device=w.device, dtype=w.dtype)], dim=0)
                    st["exp_avg_sq"] = torch.cat([st["exp_avg_sq"], torch.zeros(k_new, w.size(1), device=w.device, dtype=w.dtype)], dim=0)

        # bias
        b_name = li_prefix + "bias"
        if b_name in name_to_param and b_name in old_state_by_name:
            b = name_to_param[b_name]
            st = new_opt.state[b]
            prev = old_state_by_name[b_name]
            ea, es = prev.get("exp_avg"), prev.get("exp_avg_sq")
            if ea is not None and es is not None:
                if alive_idx is not None:
                    st["exp_avg"] = ea[alive_idx].clone()
                    st["exp_avg_sq"] = es[alive_idx].clone()
                else:
                    st["exp_avg"] = ea.clone()
                    st["exp_avg_sq"] = es.clone()
                if k_new > 0:
                    st["exp_avg"] = torch.cat([st["exp_avg"], torch.zeros(k_new, device=b.device, dtype=b.dtype)], dim=0)
                    st["exp_avg_sq"] = torch.cat([st["exp_avg_sq"], torch.zeros(k_new, device=b.device, dtype=b.dtype)], dim=0)

        # 下一线性层的输入列状态迁移（weight 的列方向）
        j = next_map.get(i, None)
        if j is not None:
            w2_name = f"layers.{j}.weight"
            if alive_idx is not None and w2_name in name_to_param and w2_name in old_state_by_name:
                w2 = name_to_param[w2_name]
                st2 = new_opt.state[w2]
                prev2 = old_state_by_name[w2_name]
                ea2, es2 = prev2.get("exp_avg"), prev2.get("exp_avg_sq")
                if ea2 is not None and es2 is not None:
                    st2["exp_avg"] = ea2[:, alive_idx].clone()
                    st2["exp_avg_sq"] = es2[:, alive_idx].clone()
                    if k_new > 0:
                        zeros_cols = torch.zeros(w2.size(0), k_new, device=w2.device, dtype=w2.dtype)
                        st2["exp_avg"] = torch.cat([st2["exp_avg"], zeros_cols], dim=1)
                        st2["exp_avg_sq"] = torch.cat([st2["exp_avg_sq"], zeros_cols], dim=1)

    return new_opt


@torch.no_grad()
def surgery_step(
    net: LifeSequential,
    old_opt: Optional[torch.optim.Optimizer],
    per_layer_fraction: float = 0.05,
    min_new: int = 1,
    max_new_total: Optional[int] = 64,
    strategy: str = "targeted",
    input_bias_gamma: float = 1.5,
    init_scale: float = 1.0,
    birth_life: Optional[float] = None,
    migrate_adam_state: bool = False,
) -> Optional[torch.optim.Optimizer]:
    """
    统一执行：压缩 -> 再生 -> （可选）动量状态迁移。
    返回新的优化器（若提供 old_opt 并迁移），否则返回 None。
    """
    # 捕获压缩前 alive_idx 与优化器状态
    compact_logs: Dict[int, torch.Tensor] = {}
    for i, m in enumerate(net.layers):
        if isinstance(m, LifeLinear):
            compact_logs[i] = torch.where(m.alive_mask)[0].detach().cpu()

    old_state_by_name = None
    if old_opt is not None and migrate_adam_state:
        old_state_by_name = capture_optimizer_snapshot(old_opt, net)

    # 压缩
    net.compact()

    # 再生
    regrow_list = net.regrow(
        per_layer_fraction=per_layer_fraction,
        min_new=min_new,
        max_new_total=max_new_total,
        strategy=strategy,
        input_bias_gamma=input_bias_gamma,
        init_scale=init_scale,
        birth_life=birth_life,
    )
    regrow_logs = {idx: k for (idx, k) in regrow_list}

    # 优化器处理
    if old_opt is None:
        return None
    if not migrate_adam_state or old_state_by_name is None:
        return torch.optim.Adam(net.parameters(), lr=old_opt.defaults.get("lr", 1e-3))
    else:
        return rebuild_adam_with_state(net, old_opt, old_state_by_name, compact_logs, regrow_logs)
