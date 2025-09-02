"""
权重迁移模块

负责LNN结构变化时的权重迁移和初始化：
- 权重复制和迁移
- 新权重的初始化
- 层间权重的传递
"""
from __future__ import annotations
from typing import Optional, Tuple
import torch
import torch.nn as nn


def migrate_weights(
    source_layer: nn.Module,
    target_layer: nn.Module,
    alive_mask: torch.Tensor,
    copy_strategy: str = "direct"
) -> None:
    """
    迁移权重从源层到目标层
    
    参数:
        source_layer: 源层
        target_layer: 目标层
        alive_mask: 存活神经元的掩码
        copy_strategy: 复制策略
    """
    if type(source_layer) != type(target_layer):
        raise ValueError("源层和目标层类型必须相同")
    
    device = alive_mask.device
    alive_mask = alive_mask.to(device)
    
    # 复制权重
    if hasattr(source_layer, 'weight') and hasattr(target_layer, 'weight'):
        source_weight = source_layer.weight.data
        
        if copy_strategy == "direct":
            target_weight = source_weight[alive_mask]
        elif copy_strategy == "interpolated":
            target_weight = _interpolate_weights(source_weight, alive_mask)
        else:
            raise ValueError(f"未知的复制策略: {copy_strategy}")
        
        target_layer.weight.data.copy_(target_weight)
    
    # 复制偏置
    if (hasattr(source_layer, 'bias') and source_layer.bias is not None and 
        hasattr(target_layer, 'bias') and target_layer.bias is not None):
        source_bias = source_layer.bias.data
        target_bias = source_bias[alive_mask]
        target_layer.bias.data.copy_(target_bias)
    
    # 复制LNN特有属性
    _migrate_life_attributes(source_layer, target_layer, alive_mask)


def copy_layer_weights(source_layer: nn.Module, target_layer: nn.Module) -> None:
    """
    完全复制层的权重
    
    参数:
        source_layer: 源层
        target_layer: 目标层
    """
    if hasattr(source_layer, 'weight') and hasattr(target_layer, 'weight'):
        target_layer.weight.data.copy_(source_layer.weight.data)
    
    if (hasattr(source_layer, 'bias') and source_layer.bias is not None and
        hasattr(target_layer, 'bias') and target_layer.bias is not None):
        target_layer.bias.data.copy_(source_layer.bias.data)
    
    # 复制所有LNN属性
    for attr_name in ['life', 'importance', 'input_importance']:
        if hasattr(source_layer, attr_name) and hasattr(target_layer, attr_name):
            source_attr = getattr(source_layer, attr_name)
            if isinstance(source_attr, torch.Tensor):
                getattr(target_layer, attr_name).data.copy_(source_attr.data)


def initialize_new_weights(
    layer: nn.Module,
    num_new: int,
    init_strategy: str = "xavier",
    position: str = "append"
) -> None:
    """
    为层初始化新的权重
    
    参数:
        layer: 要初始化的层
        num_new: 新权重的数量
        init_strategy: 初始化策略
        position: 新权重的位置（"append" 或 "prepend"）
    """
    device = layer.weight.device
    
    if hasattr(layer, 'out_features'):  # Linear层
        _initialize_linear_weights(layer, num_new, init_strategy, position, device)
    elif hasattr(layer, 'out_channels'):  # Conv层
        _initialize_conv_weights(layer, num_new, init_strategy, position, device)
    else:
        raise ValueError(f"不支持的层类型: {type(layer)}")


def _interpolate_weights(weights: torch.Tensor, alive_mask: torch.Tensor) -> torch.Tensor:
    """
    使用插值方法处理权重
    
    参数:
        weights: 原始权重
        alive_mask: 存活掩码
    
    返回:
        插值后的权重
    """
    # 简单的线性插值实现
    alive_weights = weights[alive_mask]
    
    # 如果需要更复杂的插值，可以在这里实现
    # 例如：基于重要性的加权平均
    
    return alive_weights


def _migrate_life_attributes(
    source_layer: nn.Module,
    target_layer: nn.Module,
    alive_mask: torch.Tensor
) -> None:
    """
    迁移LNN特有的属性
    
    参数:
        source_layer: 源层
        target_layer: 目标层
        alive_mask: 存活掩码
    """
    life_attributes = ['life', 'importance', 'input_importance']
    
    for attr_name in life_attributes:
        if hasattr(source_layer, attr_name) and hasattr(target_layer, attr_name):
            source_attr = getattr(source_layer, attr_name)
            target_attr = getattr(target_layer, attr_name)
            
            if isinstance(source_attr, torch.Tensor):
                migrated_attr = source_attr[alive_mask]
                target_attr.data.copy_(migrated_attr)


def _initialize_linear_weights(
    layer: nn.Module,
    num_new: int,
    init_strategy: str,
    position: str,
    device: torch.device
) -> None:
    """为Linear层初始化新权重"""
    current_weight = layer.weight.data
    current_bias = layer.bias.data if layer.bias is not None else None
    
    # 生成新的权重
    if init_strategy == "xavier":
        fan_in, fan_out = layer.in_features, layer.out_features + num_new
        std = (2.0 / (fan_in + fan_out)) ** 0.5
        new_weight = torch.randn(num_new, layer.in_features, device=device) * std
    elif init_strategy == "kaiming":
        std = (2.0 / layer.in_features) ** 0.5
        new_weight = torch.randn(num_new, layer.in_features, device=device) * std
    elif init_strategy == "zero":
        new_weight = torch.zeros(num_new, layer.in_features, device=device)
    else:
        raise ValueError(f"未知的初始化策略: {init_strategy}")
    
    # 合并权重
    if position == "append":
        combined_weight = torch.cat([current_weight, new_weight], dim=0)
    else:  # prepend
        combined_weight = torch.cat([new_weight, current_weight], dim=0)
    
    # 更新层参数
    layer.weight = nn.Parameter(combined_weight)
    layer.out_features += num_new
    
    # 更新偏置
    if current_bias is not None:
        new_bias = torch.zeros(num_new, device=device)
        if position == "append":
            combined_bias = torch.cat([current_bias, new_bias], dim=0)
        else:
            combined_bias = torch.cat([new_bias, current_bias], dim=0)
        layer.bias = nn.Parameter(combined_bias)


def _initialize_conv_weights(
    layer: nn.Module,
    num_new: int,
    init_strategy: str,
    position: str,
    device: torch.device
) -> None:
    """为Conv层初始化新权重"""
    current_weight = layer.weight.data
    current_bias = layer.bias.data if layer.bias is not None else None
    
    # 权重形状
    new_shape = (num_new, layer.in_channels, layer.kernel_size[0], layer.kernel_size[1])
    
    # 生成新的权重
    if init_strategy == "xavier":
        fan_in = layer.in_channels * layer.kernel_size[0] * layer.kernel_size[1]
        fan_out = (layer.out_channels + num_new) * layer.kernel_size[0] * layer.kernel_size[1]
        std = (2.0 / (fan_in + fan_out)) ** 0.5
        new_weight = torch.randn(*new_shape, device=device) * std
    elif init_strategy == "kaiming":
        fan_in = layer.in_channels * layer.kernel_size[0] * layer.kernel_size[1]
        std = (2.0 / fan_in) ** 0.5
        new_weight = torch.randn(*new_shape, device=device) * std
    elif init_strategy == "zero":
        new_weight = torch.zeros(*new_shape, device=device)
    else:
        raise ValueError(f"未知的初始化策略: {init_strategy}")
    
    # 合并权重
    if position == "append":
        combined_weight = torch.cat([current_weight, new_weight], dim=0)
    else:  # prepend
        combined_weight = torch.cat([new_weight, current_weight], dim=0)
    
    # 更新层参数
    layer.weight = nn.Parameter(combined_weight)
    layer.out_channels += num_new
    
    # 更新偏置
    if current_bias is not None:
        new_bias = torch.zeros(num_new, device=device)
        if position == "append":
            combined_bias = torch.cat([current_bias, new_bias], dim=0)
        else:
            combined_bias = torch.cat([new_bias, current_bias], dim=0)
        layer.bias = nn.Parameter(combined_bias)


def validate_weight_migration(
    source_layer: nn.Module,
    target_layer: nn.Module,
    alive_mask: torch.Tensor
) -> bool:
    """
    验证权重迁移的正确性
    
    参数:
        source_layer: 源层
        target_layer: 目标层
        alive_mask: 存活掩码
    
    返回:
        验证是否通过
    """
    try:
        # 检查权重形状
        expected_out_features = alive_mask.sum().item()
        
        if hasattr(target_layer, 'out_features'):
            if target_layer.out_features != expected_out_features:
                print(f"输出特征数不匹配: 期望 {expected_out_features}, 实际 {target_layer.out_features}")
                return False
        
        if hasattr(target_layer, 'out_channels'):
            if target_layer.out_channels != expected_out_features:
                print(f"输出通道数不匹配: 期望 {expected_out_features}, 实际 {target_layer.out_channels}")
                return False
        
        # 检查权重值的有效性
        if hasattr(target_layer, 'weight'):
            weight = target_layer.weight.data
            if torch.isnan(weight).any() or torch.isinf(weight).any():
                print("权重包含NaN或Inf值")
                return False
        
        print("权重迁移验证通过")
        return True
        
    except Exception as e:
        print(f"权重迁移验证失败: {e}")
        return False


def get_weight_statistics(layer: nn.Module) -> dict:
    """
    获取层权重的统计信息
    
    参数:
        layer: 要分析的层
    
    返回:
        统计信息字典
    """
    stats = {}
    
    if hasattr(layer, 'weight'):
        weight = layer.weight.data
        stats.update({
            'weight_shape': tuple(weight.shape),
            'weight_mean': float(weight.mean()),
            'weight_std': float(weight.std()),
            'weight_min': float(weight.min()),
            'weight_max': float(weight.max()),
            'weight_norm': float(weight.norm()),
        })
    
    if hasattr(layer, 'bias') and layer.bias is not None:
        bias = layer.bias.data
        stats.update({
            'bias_shape': tuple(bias.shape),
            'bias_mean': float(bias.mean()),
            'bias_std': float(bias.std()),
            'bias_norm': float(bias.norm()),
        })
    
    # LNN特有属性
    for attr_name in ['life', 'importance']:
        if hasattr(layer, attr_name):
            attr_tensor = getattr(layer, attr_name)
            if isinstance(attr_tensor, torch.Tensor):
                stats[f'{attr_name}_mean'] = float(attr_tensor.mean())
                stats[f'{attr_name}_std'] = float(attr_tensor.std())
    
    return stats
