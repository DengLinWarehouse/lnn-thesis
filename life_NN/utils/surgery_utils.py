
"""
生命神经网络结构手术工具

这个模块提供了LNN结构重建（"手术"）所需的核心工具函数：
- 优化器状态的捕获和迁移
- 神经元删除和添加的具体实现
- 层间连接关系的维护

主要功能：
1. 优化器状态管理：在结构变化前后保持训练的连续性
2. 神经元手术：安全地删除死亡神经元，添加新神经元
3. 权重迁移：确保结构变化后网络功能的连续性
4. 层间关系维护：处理多层网络中的连接依赖

这些工具确保了LNN在动态调整结构时不会破坏已学到的知识。
"""

from __future__ import annotations
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn


# 导入生命层类型以进行类型提示
from life_NN.models.life_layers import LifeLinear, LifeConv2d, LifeSequential

def find_next_life_indices(model: nn.Module) -> Dict[int, Optional[int]]:
    """
    为每个生命层找到其下一个生命层的索引
    
    在多层网络中，当一个层的神经元/通道发生变化时，需要同步调整下一层的输入维度。
    这个函数建立层间的连接关系映射，支持LifeLinear和LifeConv2d层。
    
    参数:
        model: 包含layers属性的模型（如LifeSequential）
    
    返回:
        字典，键为层索引，值为下一个生命层的索引（没有则为None）
    """
    mapping: Dict[int, Optional[int]] = {}
    # 获取模型的层列表
    layers = getattr(model, "layers", [])
    
    # 遍历每一层
    for i, m in enumerate(layers):
        if isinstance(m, (LifeLinear, LifeConv2d)):
            nxt = None
            # 在后续层中找下一个生命层
            for j in range(i + 1, len(layers)):
                if isinstance(layers[j], (LifeLinear, LifeConv2d)):
                    nxt = j
                    break
            mapping[i] = nxt
    return mapping

# 保持向后兼容性的别名
find_next_linear_indices = find_next_life_indices


def find_prev_linear_indices(model: nn.Module) -> Dict[int, Optional[int]]:
    """
    为每个LifeLinear层找到其前一个LifeLinear层的索引
    
    在多层网络中，当一个层的神经元发生变化时，需要同步调整上一层的输出维度。
    这个函数建立反向的层间连接关系映射。
    
    参数:
        model: 包含layers属性的模型（如LifeSequential）
    
    返回:
        字典，键为层索引，值为前一个LifeLinear层的索引（没有则为None）
    """
    mapping: Dict[int, Optional[int]] = {}
    # 获取模型的层列表
    layers = getattr(model, "layers", [])
    last_linear: Optional[int] = None  # 记录上一个LifeLinear层的索引
    
    # 遍历每一层
    for i, m in enumerate(layers):
        if isinstance(m, LifeLinear):
            mapping[i] = last_linear  # 当前层的前一层
            last_linear = i           # 更新上一层的记录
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
                # 记录 step（可能是 int 或 0-dim tensor）
                if "step" in st:
                    step_val = st["step"]
                    try:
                        s["step"] = int(step_val)  # type: ignore[arg-type]
                    except Exception:
                        if isinstance(step_val, torch.Tensor):
                            s["step"] = int(step_val.item())
                        else:
                            s["step"] = 0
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
    prev_map = find_prev_linear_indices(model)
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
                # 先按本层存活输出行 gather（行方向）
                exp_avg = ea_old[alive_idx, :].clone() if alive_idx is not None else ea_old.clone()
                exp_avg_sq = es_old[alive_idx, :].clone() if alive_idx is not None else es_old.clone()

                # 再按前一线性层的存活输出（即本层输入存活列） gather（列方向）
                prev_j = prev_map.get(i, None)
                alive_prev = compact_logs.get(prev_j, None) if prev_j is not None else None
                if alive_prev is not None:
                    exp_avg = exp_avg[:, alive_prev]
                    exp_avg_sq = exp_avg_sq[:, alive_prev]

                # 若前一层发生再生（新增输出）导致本层输入扩展，按列追加零以对齐
                k_new_prev = regrow_logs.get(prev_j, 0) if prev_j is not None else 0
                if k_new_prev > 0:
                    zeros_cols = torch.zeros(exp_avg.size(0), k_new_prev, device=w.device, dtype=w.dtype)
                    exp_avg = torch.cat([exp_avg, zeros_cols], dim=1)
                    exp_avg_sq = torch.cat([exp_avg_sq, zeros_cols], dim=1)

                # 若本层发生再生（新增输出）导致行扩展，按行追加零以对齐
                if k_new > 0:
                    zeros_rows = torch.zeros(k_new, w.size(1), device=w.device, dtype=w.dtype)
                    exp_avg = torch.cat([exp_avg, zeros_rows], dim=0)
                    exp_avg_sq = torch.cat([exp_avg_sq, zeros_rows], dim=0)

                st["exp_avg"] = exp_avg
                st["exp_avg_sq"] = exp_avg_sq
                # 迁移/初始化 step，避免 KeyError('step')
                # 按 PyTorch foreach 约定：step 可为 CPU float32/64，更利于跨设备分组
                old_step = prev.get("step", 0)
                st["step"] = torch.tensor(float(int(old_step)), device="cpu", dtype=torch.float32)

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
                old_step_b = prev.get("step", 0)
                st["step"] = torch.tensor(float(int(old_step_b)), device="cpu", dtype=torch.float32)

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
                    # 同时对下一层的“行”（该层自身压缩后的存活输出）与“列”（来自上一层的存活输入）做 gather
                    alive_out_j = compact_logs.get(j, None)
                    if alive_out_j is not None:
                        ea2_slice = ea2[alive_out_j, :]
                        es2_slice = es2[alive_out_j, :]
                    else:
                        ea2_slice = ea2
                        es2_slice = es2

                    exp_avg = ea2_slice[:, alive_idx].clone()
                    exp_avg_sq = es2_slice[:, alive_idx].clone()

                    # 行方向对齐：若下一层 j 在再生阶段新增了输出行，使其与新参数行数一致
                    rows_needed = w2.size(0) - exp_avg.size(0)
                    if rows_needed > 0:
                        zeros_rows_avg = torch.zeros(rows_needed, exp_avg.size(1), device=w2.device, dtype=w2.dtype)
                        zeros_rows_sq = torch.zeros(rows_needed, exp_avg_sq.size(1), device=w2.device, dtype=w2.dtype)
                        exp_avg = torch.cat([exp_avg, zeros_rows_avg], dim=0)
                        exp_avg_sq = torch.cat([exp_avg_sq, zeros_rows_sq], dim=0)

                    # 列方向对齐：若上一层 i 新增了列（作为本层输入），在列方向追加零
                    if k_new > 0:
                        zeros_cols = torch.zeros(w2.size(0), k_new, device=w2.device, dtype=w2.dtype)
                        exp_avg = torch.cat([exp_avg, zeros_cols], dim=1)
                        exp_avg_sq = torch.cat([exp_avg_sq, zeros_cols], dim=1)

                    st2["exp_avg"] = exp_avg
                    st2["exp_avg_sq"] = exp_avg_sq
                    old_step2 = prev2.get("step", 0)
                    st2["step"] = torch.tensor(float(int(old_step2)), device="cpu", dtype=torch.float32)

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
        if isinstance(m, (LifeLinear, LifeConv2d)):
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
