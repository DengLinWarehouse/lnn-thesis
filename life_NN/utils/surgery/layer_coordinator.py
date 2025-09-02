"""
层间协调模块

负责LNN多层网络中的层间关系管理和协调手术操作：
- 层间关系映射
- 协调多层的结构变化
- 统一的手术步骤控制
"""
from __future__ import annotations
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
from life_NN.models.layers import LifeLinear, LifeConv2d, LifeSequential

from .optimizer_state import capture_optimizer_snapshot, migrate_optimizer_state
from .neuron_surgery import perform_neuron_surgery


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


def coordinate_layer_changes(
    model: LifeSequential,
    layer_changes: Dict[int, Tuple[torch.Tensor, int]]
) -> None:
    """
    协调多层的结构变化
    
    参数:
        model: LifeSequential模型
        layer_changes: 层变化字典，键为层索引，值为(存活掩码, 新增神经元数)
    """
    # 获取层间关系
    next_indices = find_next_life_indices(model)
    layers = model.layers
    
    # 按层顺序处理变化
    for layer_idx in sorted(layer_changes.keys()):
        if layer_idx >= len(layers):
            continue
        
        alive_mask, num_new = layer_changes[layer_idx]
        current_layer = layers[layer_idx]
        
        # 找到下一层
        next_layer_idx = next_indices.get(layer_idx)
        next_layer = layers[next_layer_idx] if next_layer_idx is not None else None
        
        # 执行神经元手术
        perform_neuron_surgery(
            current_layer, 
            alive_mask, 
            num_new, 
            next_layer
        )
        
        print(f"完成第{layer_idx}层的结构调整")


def surgery_step(
    model: LifeSequential,
    optimizer: torch.optim.Optimizer,
    layer_surgery_plans: Dict[int, Tuple[torch.Tensor, int]]
) -> Dict[str, any]:
    """
    执行一次完整的手术步骤
    
    这是surgery_utils.py中原有surgery_step函数的重构版本，
    整合了优化器状态管理和多层协调。
    
    参数:
        model: LifeSequential模型
        optimizer: 优化器
        layer_surgery_plans: 层手术计划，键为层索引，值为(存活掩码, 新增神经元数)
    
    返回:
        手术统计信息
    """
    # 1. 捕获优化器状态快照
    optimizer_snapshot = capture_optimizer_snapshot(optimizer, model)
    
    # 2. 收集手术前的统计信息
    before_stats = _collect_model_stats(model)
    
    # 3. 执行层协调手术
    coordinate_layer_changes(model, layer_surgery_plans)
    
    # 4. 迁移优化器状态
    _migrate_optimizer_states(optimizer, model, optimizer_snapshot, layer_surgery_plans)
    
    # 5. 收集手术后的统计信息
    after_stats = _collect_model_stats(model)
    
    # 6. 生成手术报告
    surgery_report = {
        'layers_modified': len(layer_surgery_plans),
        'before_stats': before_stats,
        'after_stats': after_stats,
        'compression_summary': _calculate_compression_summary(before_stats, after_stats),
    }
    
    print(f"手术完成：修改了{len(layer_surgery_plans)}层")
    
    return surgery_report


def batch_surgery_step(
    models: List[LifeSequential],
    optimizers: List[torch.optim.Optimizer],
    layer_surgery_plans: List[Dict[int, Tuple[torch.Tensor, int]]]
) -> List[Dict[str, any]]:
    """
    批量执行手术步骤
    
    参数:
        models: 模型列表
        optimizers: 优化器列表
        layer_surgery_plans: 每个模型的手术计划列表
    
    返回:
        每个模型的手术报告列表
    """
    if len(models) != len(optimizers) or len(models) != len(layer_surgery_plans):
        raise ValueError("模型、优化器和手术计划的数量必须一致")
    
    reports = []
    for i, (model, optimizer, surgery_plan) in enumerate(zip(models, optimizers, layer_surgery_plans)):
        print(f"执行第{i+1}个模型的手术...")
        report = surgery_step(model, optimizer, surgery_plan)
        reports.append(report)
    
    return reports


def validate_surgery_plan(
    model: LifeSequential,
    layer_surgery_plans: Dict[int, Tuple[torch.Tensor, int]]
) -> bool:
    """
    验证手术计划的有效性
    
    参数:
        model: 模型
        layer_surgery_plans: 手术计划
    
    返回:
        计划是否有效
    """
    layers = model.layers
    
    for layer_idx, (alive_mask, num_new) in layer_surgery_plans.items():
        # 检查层索引有效性
        if layer_idx >= len(layers):
            print(f"无效的层索引: {layer_idx}")
            return False
        
        # 检查层类型
        layer = layers[layer_idx]
        if not isinstance(layer, (LifeLinear, LifeConv2d)):
            print(f"第{layer_idx}层不是生命层: {type(layer)}")
            return False
        
        # 检查掩码有效性
        expected_size = layer.out_features if isinstance(layer, LifeLinear) else layer.out_channels
        if len(alive_mask) != expected_size:
            print(f"第{layer_idx}层掩码大小错误: 期望{expected_size}, 实际{len(alive_mask)}")
            return False
        
        # 检查存活神经元数量
        num_alive = alive_mask.sum().item()
        if num_alive == 0:
            print(f"第{layer_idx}层没有存活的神经元")
            return False
        
        # 检查新增数量
        if num_new < 0:
            print(f"第{layer_idx}层新增神经元数量不能为负: {num_new}")
            return False
    
    return True


def _collect_model_stats(model: LifeSequential) -> Dict[str, any]:
    """收集模型统计信息"""
    stats = {
        'layer_count': len(model.layers),
        'life_layer_count': 0,
        'total_neurons': 0,
        'layer_details': {},
    }
    
    for i, layer in enumerate(model.layers):
        if isinstance(layer, LifeLinear):
            stats['life_layer_count'] += 1
            stats['total_neurons'] += layer.out_features
            stats['layer_details'][i] = {
                'type': 'LifeLinear',
                'out_features': layer.out_features,
                'in_features': layer.in_features,
            }
        elif isinstance(layer, LifeConv2d):
            stats['life_layer_count'] += 1
            stats['total_neurons'] += layer.out_channels
            stats['layer_details'][i] = {
                'type': 'LifeConv2d',
                'out_channels': layer.out_channels,
                'in_channels': layer.in_channels,
            }
    
    return stats


def _migrate_optimizer_states(
    optimizer: torch.optim.Optimizer,
    model: LifeSequential,
    optimizer_snapshot: Dict[str, Dict[str, torch.Tensor]],
    layer_surgery_plans: Dict[int, Tuple[torch.Tensor, int]]
) -> None:
    """迁移优化器状态"""
    layers = model.layers
    
    for layer_idx, (alive_mask, _) in layer_surgery_plans.items():
        if layer_idx >= len(layers):
            continue
        
        layer = layers[layer_idx]
        layer_name = f"layers.{layer_idx}"
        
        # 迁移该层的优化器状态
        migrate_optimizer_state(
            optimizer, model, optimizer_snapshot, 
            layer_name, alive_mask
        )


def _calculate_compression_summary(before_stats: Dict, after_stats: Dict) -> Dict[str, float]:
    """计算压缩摘要"""
    before_neurons = before_stats.get('total_neurons', 0)
    after_neurons = after_stats.get('total_neurons', 0)
    
    if before_neurons == 0:
        return {'compression_rate': 0.0, 'neurons_removed': 0, 'neurons_added': 0}
    
    neurons_changed = after_neurons - before_neurons
    compression_rate = (before_neurons - after_neurons) / before_neurons * 100
    
    return {
        'compression_rate': compression_rate,
        'neurons_removed': max(0, -neurons_changed),
        'neurons_added': max(0, neurons_changed),
        'before_neurons': before_neurons,
        'after_neurons': after_neurons,
    }


def create_surgery_plan(
    model: LifeSequential,
    death_threshold: float = 0.1,
    target_compression: Optional[float] = None
) -> Dict[int, Tuple[torch.Tensor, int]]:
    """
    基于当前模型状态创建手术计划
    
    参数:
        model: 模型
        death_threshold: 死亡阈值
        target_compression: 目标压缩率（可选）
    
    返回:
        手术计划
    """
    surgery_plan = {}
    
    for i, layer in enumerate(model.layers):
        if isinstance(layer, (LifeLinear, LifeConv2d)):
            if hasattr(layer, 'life'):
                # 基于生命值确定存活掩码
                alive_mask = layer.life > death_threshold
                
                # 确保至少保留一些神经元
                if alive_mask.sum() == 0:
                    alive_mask[0] = True  # 至少保留第一个
                
                # 暂时不添加新神经元（可以根据需要扩展）
                num_new = 0
                
                surgery_plan[i] = (alive_mask, num_new)
    
    return surgery_plan
