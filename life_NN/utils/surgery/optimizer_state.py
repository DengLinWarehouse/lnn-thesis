"""
优化器状态管理模块

负责在LNN结构变化前后保持优化器状态的连续性：
- 捕获优化器状态快照
- 迁移优化器状态到新结构
- 恢复优化器状态

主要支持Adam/AdamW优化器的exp_avg和exp_avg_sq状态。
"""
from __future__ import annotations
from typing import Dict, Optional
import torch
import torch.nn as nn


@torch.no_grad()
def capture_optimizer_snapshot(opt: torch.optim.Optimizer, model: nn.Module) -> Dict[str, Dict[str, torch.Tensor]]:
    """
    拷贝优化器动量状态的快照，按参数名存储，仅支持 Adam/AdamW 的 exp_avg/exp_avg_sq。
    需在结构手术前调用（张量形状仍为旧形状）。
    
    参数:
        opt: 优化器实例
        model: 模型实例
    
    返回:
        参数名到状态字典的映射
    """
    name_to_state: Dict[str, Dict[str, torch.Tensor]] = {}
    name_map = dict(model.named_parameters())
    
    for p, st in opt.state.items():
        # 线性搜索建立 Parameter->name 的映射；工程上可缓存
        param_name = None
        for name, q in name_map.items():
            if q is p:
                param_name = name
                break
        
        if param_name is not None:
            s = {}
            if "exp_avg" in st and isinstance(st["exp_avg"], torch.Tensor):
                s["exp_avg"] = st["exp_avg"].clone()
            if "exp_avg_sq" in st and isinstance(st["exp_avg_sq"], torch.Tensor):
                s["exp_avg_sq"] = st["exp_avg_sq"].clone()
            if s:  # 只在有有效状态时才存储
                name_to_state[param_name] = s
    
    return name_to_state


@torch.no_grad()
def migrate_optimizer_state(
    opt: torch.optim.Optimizer,
    model: nn.Module,
    snapshot: Dict[str, Dict[str, torch.Tensor]],
    layer_name: str,
    alive_out_mask: torch.Tensor,
    alive_in_mask: Optional[torch.Tensor] = None
) -> None:
    """
    将已有的优化器状态迁移到压缩后的参数张量。
    需在结构手术后调用（参数张量已更新为新形状）。
    
    参数:
        opt: 优化器实例
        model: 模型实例
        snapshot: 之前捕获的状态快照
        layer_name: 要迁移的层名称
        alive_out_mask: 输出维度的存活掩码
        alive_in_mask: 输入维度的存活掩码（可选）
    """
    param_map = dict(model.named_parameters())
    
    # 迁移权重参数
    weight_name = f"{layer_name}.weight"
    if weight_name in param_map and weight_name in snapshot:
        weight_param = param_map[weight_name]
        old_states = snapshot[weight_name]
        
        # 找到优化器中对应的状态
        for p, st in opt.state.items():
            if p is weight_param:
                _migrate_parameter_state(st, old_states, alive_out_mask, alive_in_mask)
                break
    
    # 迁移偏置参数
    bias_name = f"{layer_name}.bias"
    if bias_name in param_map and bias_name in snapshot:
        bias_param = param_map[bias_name]
        old_states = snapshot[bias_name]
        
        # 找到优化器中对应的状态
        for p, st in opt.state.items():
            if p is weight_param:
                _migrate_parameter_state(st, old_states, alive_out_mask, None)
                break


def _migrate_parameter_state(
    current_state: Dict,
    old_states: Dict[str, torch.Tensor],
    alive_out_mask: torch.Tensor,
    alive_in_mask: Optional[torch.Tensor]
) -> None:
    """
    迁移单个参数的优化器状态
    
    参数:
        current_state: 当前优化器状态
        old_states: 旧的状态快照
        alive_out_mask: 输出维度存活掩码
        alive_in_mask: 输入维度存活掩码
    """
    device = alive_out_mask.device
    
    for state_name in ["exp_avg", "exp_avg_sq"]:
        if state_name in old_states:
            old_tensor = old_states[state_name].to(device)
            
            if alive_in_mask is not None:
                # 二维参数（权重矩阵）
                if old_tensor.dim() == 2:
                    # 先选择存活的输出维度，再选择存活的输入维度
                    migrated = old_tensor[alive_out_mask][:, alive_in_mask]
                elif old_tensor.dim() == 4:
                    # 4D卷积权重：[out_channels, in_channels, H, W]
                    migrated = old_tensor[alive_out_mask][:, alive_in_mask]
                else:
                    # 其他维度，只处理第一维
                    migrated = old_tensor[alive_out_mask]
            else:
                # 一维参数（偏置）或只处理输出维度
                migrated = old_tensor[alive_out_mask]
            
            # 更新当前状态
            current_state[state_name] = migrated


@torch.no_grad()
def restore_optimizer_snapshot(
    opt: torch.optim.Optimizer,
    model: nn.Module,
    snapshot: Dict[str, Dict[str, torch.Tensor]]
) -> None:
    """
    恢复完整的优化器状态快照
    
    参数:
        opt: 优化器实例
        model: 模型实例
        snapshot: 状态快照
    """
    param_map = dict(model.named_parameters())
    
    for param_name, old_states in snapshot.items():
        if param_name in param_map:
            param = param_map[param_name]
            
            # 找到优化器中对应的状态
            for p, st in opt.state.items():
                if p is param:
                    # 直接恢复状态
                    for state_name, state_value in old_states.items():
                        if state_value.shape == param.shape:
                            st[state_name] = state_value.to(param.device)
                    break


def validate_optimizer_state(opt: torch.optim.Optimizer, model: nn.Module) -> bool:
    """
    验证优化器状态与模型参数的一致性
    
    参数:
        opt: 优化器实例
        model: 模型实例
    
    返回:
        验证是否通过
    """
    model_params = {id(p): p for p in model.parameters()}
    
    for param, state in opt.state.items():
        if id(param) not in model_params:
            print(f"警告：优化器包含不属于模型的参数")
            return False
        
        model_param = model_params[id(param)]
        
        # 检查状态张量的形状
        for state_name, state_tensor in state.items():
            if isinstance(state_tensor, torch.Tensor):
                if state_tensor.shape != model_param.shape:
                    print(f"错误：状态 {state_name} 形状 {state_tensor.shape} "
                          f"与参数形状 {model_param.shape} 不匹配")
                    return False
    
    return True


def get_optimizer_state_info(opt: torch.optim.Optimizer) -> Dict[str, any]:
    """
    获取优化器状态信息
    
    参数:
        opt: 优化器实例
    
    返回:
        状态信息字典
    """
    info = {
        'optimizer_type': type(opt).__name__,
        'param_groups_count': len(opt.param_groups),
        'state_entries_count': len(opt.state),
        'state_types': set(),
        'total_state_elements': 0,
    }
    
    for state in opt.state.values():
        for key, value in state.items():
            info['state_types'].add(key)
            if isinstance(value, torch.Tensor):
                info['total_state_elements'] += value.numel()
    
    info['state_types'] = list(info['state_types'])
    
    return info
