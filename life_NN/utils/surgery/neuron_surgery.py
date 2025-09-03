"""
神经元手术操作模块

负责LNN中神经元和通道的删除、添加操作：
- 压缩操作：删除死亡神经元/通道
- 扩展操作：添加新的神经元/通道
- 手术协调：整合压缩和扩展操作

支持LifeLinear和LifeConv2d层的结构调整。
"""
from __future__ import annotations
from typing import Optional, Tuple
import torch
import torch.nn as nn
from life_NN.models.layers import LifeLinear, LifeConv2d


@torch.no_grad()
def compact_neurons(
    layer: nn.Module,
    alive_mask: torch.Tensor,
    next_layer: Optional[nn.Module] = None
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """
    压缩神经元：删除死亡的神经元/通道
    
    参数:
        layer: 要压缩的层
        alive_mask: 存活神经元的布尔掩码
        next_layer: 下一层（用于调整输入维度）
    
    返回:
        (输出掩码, 输入掩码) 的元组
    """
    if isinstance(layer, LifeLinear):
        return _compact_linear_layer(layer, alive_mask, next_layer)
    elif isinstance(layer, LifeConv2d):
        return _compact_conv_layer(layer, alive_mask, next_layer)
    else:
        raise ValueError(f"不支持的层类型: {type(layer)}")


@torch.no_grad()
def add_new_neurons(
    layer: nn.Module,
    num_new: int,
    next_layer: Optional[nn.Module] = None,
    init_strategy: str = "xavier"
) -> None:
    """
    添加新神经元/通道
    
    参数:
        layer: 要扩展的层
        num_new: 要添加的神经元/通道数量
        next_layer: 下一层（用于调整输入维度）
        init_strategy: 初始化策略
    """
    if isinstance(layer, LifeLinear):
        _add_linear_neurons(layer, num_new, next_layer, init_strategy)
    elif isinstance(layer, LifeConv2d):
        _add_conv_channels(layer, num_new, next_layer, init_strategy)
    else:
        raise ValueError(f"不支持的层类型: {type(layer)}")


def perform_neuron_surgery(
    layer: nn.Module,
    alive_mask: torch.Tensor,
    num_new: int = 0,
    next_layer: Optional[nn.Module] = None,
    init_strategy: str = "xavier"
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """
    执行完整的神经元手术：先压缩再扩展
    
    参数:
        layer: 要操作的层
        alive_mask: 存活神经元的布尔掩码
        num_new: 要添加的新神经元数量
        next_layer: 下一层
        init_strategy: 初始化策略
    
    返回:
        (输出掩码, 输入掩码) 的元组
    """
    # 先执行压缩
    out_mask, in_mask = compact_neurons(layer, alive_mask, next_layer)
    
    # 再添加新神经元
    if num_new > 0:
        add_new_neurons(layer, num_new, next_layer, init_strategy)
    
    return out_mask, in_mask


def _compact_linear_layer(
    layer: LifeLinear,
    alive_mask: torch.Tensor,
    next_layer: Optional[nn.Module]
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """压缩LifeLinear层"""
    device = layer.weight.device
    alive_mask = alive_mask.to(device)
    
    # 压缩权重和偏置
    old_weight = layer.weight.data
    old_bias = layer.bias.data if layer.bias is not None else None
    
    # 选择存活的输出神经元
    new_weight = old_weight[alive_mask]
    new_bias = old_bias[alive_mask] if old_bias is not None else None
    
    # 更新层的输出维度
    new_out_features = alive_mask.sum().item()
    layer.out_features = new_out_features
    
    # 重新创建参数
    layer.weight = nn.Parameter(new_weight)
    if layer.bias is not None:
        layer.bias = nn.Parameter(new_bias)
    
    # 更新life相关张量
    if hasattr(layer, 'life'):
        layer.life = layer.life[alive_mask]
    if hasattr(layer, 'alive_mask'):
        # 重要：更新alive_mask的大小以匹配新的输出维度
        layer.alive_mask = torch.ones(new_out_features, dtype=torch.bool, device=device)
    if hasattr(layer, 'ema_importance'):
        layer.ema_importance = layer.ema_importance[alive_mask]
    if hasattr(layer, 'importance'):
        layer.importance = layer.importance[alive_mask]
    
    # 处理下一层的输入维度
    next_in_mask = None
    if next_layer is not None and isinstance(next_layer, LifeLinear):
        next_weight = next_layer.weight.data
        new_next_weight = next_weight[:, alive_mask]
        
        # 更新下一层
        next_layer.in_features = new_out_features
        next_layer.weight = nn.Parameter(new_next_weight)
        
        # 重要：同时更新下一层的输入相关EMA统计信息
        if hasattr(next_layer, 'ema_input_magnitude'):
            # 选择对应的输入特征EMA统计
            next_layer.ema_input_magnitude = next_layer.ema_input_magnitude[alive_mask]
        
        next_in_mask = alive_mask
    
    return alive_mask, next_in_mask


def _compact_conv_layer(
    layer: LifeConv2d,
    alive_mask: torch.Tensor,
    next_layer: Optional[nn.Module]
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """压缩LifeConv2d层"""
    device = layer.weight.device
    alive_mask = alive_mask.to(device)
    
    # 压缩权重和偏置
    old_weight = layer.weight.data  # [out_channels, in_channels, H, W]
    old_bias = layer.bias.data if layer.bias is not None else None
    
    # 选择存活的输出通道
    new_weight = old_weight[alive_mask]
    new_bias = old_bias[alive_mask] if old_bias is not None else None
    
    # 更新层的输出通道数
    new_out_channels = alive_mask.sum().item()
    layer.out_channels = new_out_channels
    
    # 重新创建参数
    layer.weight = nn.Parameter(new_weight)
    if layer.bias is not None:
        layer.bias = nn.Parameter(new_bias)
    
    # 更新life相关张量
    if hasattr(layer, 'life'):
        layer.life = layer.life[alive_mask]
    if hasattr(layer, 'alive_mask'):
        # 重要：更新alive_mask的大小以匹配新的输出通道数
        layer.alive_mask = torch.ones(new_out_channels, dtype=torch.bool, device=device)
    if hasattr(layer, 'ema_importance'):
        layer.ema_importance = layer.ema_importance[alive_mask]
    if hasattr(layer, 'importance'):
        layer.importance = layer.importance[alive_mask]
    
    # 处理下一层的输入通道
    next_in_mask = None
    if next_layer is not None:
        if isinstance(next_layer, LifeConv2d):
            next_weight = next_layer.weight.data
            new_next_weight = next_weight[:, alive_mask]
            
            # 更新下一层
            next_layer.in_channels = new_out_channels
            next_layer.weight = nn.Parameter(new_next_weight)
            
            next_in_mask = alive_mask
        elif isinstance(next_layer, LifeLinear):
            # Conv到Linear的连接需要特殊处理
            # 这里假设已经正确计算了展平后的维度
            pass
    
    return alive_mask, next_in_mask


def _add_linear_neurons(
    layer: LifeLinear,
    num_new: int,
    next_layer: Optional[nn.Module],
    init_strategy: str
) -> None:
    """向LifeLinear层添加新神经元"""
    device = layer.weight.device
    current_out = layer.out_features
    new_out = current_out + num_new
    
    # 扩展权重
    old_weight = layer.weight.data
    new_weight_part = _initialize_weights(
        (num_new, layer.in_features), init_strategy, device
    )
    new_weight = torch.cat([old_weight, new_weight_part], dim=0)
    
    # 扩展偏置
    new_bias = None
    if layer.bias is not None:
        old_bias = layer.bias.data
        new_bias_part = torch.zeros(num_new, device=device)
        new_bias = torch.cat([old_bias, new_bias_part], dim=0)
    
    # 更新层参数
    layer.out_features = new_out
    layer.weight = nn.Parameter(new_weight)
    if layer.bias is not None:
        layer.bias = nn.Parameter(new_bias)
    
    # 扩展life相关张量
    if hasattr(layer, 'life'):
        # 使用默认的新生神经元生命值
        birth_life = getattr(layer, 'life_init', 1.0)  # 使用life_init作为默认值
        new_life = torch.ones(num_new, device=device) * birth_life
        layer.life = torch.cat([layer.life, new_life], dim=0)
    
    if hasattr(layer, 'alive_mask'):
        # 扩展alive_mask以匹配新的输出维度
        new_alive = torch.ones(num_new, dtype=torch.bool, device=device)
        layer.alive_mask = torch.cat([layer.alive_mask, new_alive], dim=0)
    
    if hasattr(layer, 'ema_importance'):
        new_importance = torch.zeros(num_new, device=device)
        layer.ema_importance = torch.cat([layer.ema_importance, new_importance], dim=0)
        
    if hasattr(layer, 'importance'):
        new_importance = torch.zeros(num_new, device=device)
        layer.importance = torch.cat([layer.importance, new_importance], dim=0)
    
    # 更新下一层的输入维度
    if next_layer is not None and isinstance(next_layer, LifeLinear):
        next_old_weight = next_layer.weight.data
        next_new_weight_part = _initialize_weights(
            (next_layer.out_features, num_new), init_strategy, device
        )
        next_new_weight = torch.cat([next_old_weight, next_new_weight_part], dim=1)
        
        next_layer.in_features = new_out
        next_layer.weight = nn.Parameter(next_new_weight)
        
        # 重要：同时扩展下一层的输入相关EMA统计信息
        if hasattr(next_layer, 'ema_input_magnitude'):
            # 为新的输入特征添加零值EMA统计
            new_input_ema = torch.zeros(num_new, device=device)
            next_layer.ema_input_magnitude = torch.cat([next_layer.ema_input_magnitude, new_input_ema], dim=0)


def _add_conv_channels(
    layer: LifeConv2d,
    num_new: int,
    next_layer: Optional[nn.Module],
    init_strategy: str
) -> None:
    """向LifeConv2d层添加新通道"""
    device = layer.weight.device
    current_out = layer.out_channels
    new_out = current_out + num_new
    
    # 扩展权重
    old_weight = layer.weight.data  # [out_channels, in_channels, H, W]
    new_weight_shape = (num_new, layer.in_channels, layer.kernel_size[0], layer.kernel_size[1])
    new_weight_part = _initialize_weights(new_weight_shape, init_strategy, device)
    new_weight = torch.cat([old_weight, new_weight_part], dim=0)
    
    # 扩展偏置
    new_bias = None
    if layer.bias is not None:
        old_bias = layer.bias.data
        new_bias_part = torch.zeros(num_new, device=device)
        new_bias = torch.cat([old_bias, new_bias_part], dim=0)
    
    # 更新层参数
    layer.out_channels = new_out
    layer.weight = nn.Parameter(new_weight)
    if layer.bias is not None:
        layer.bias = nn.Parameter(new_bias)
    
    # 扩展life相关张量
    if hasattr(layer, 'life'):
        # 使用默认的新生通道生命值
        birth_life = getattr(layer, 'life_init', 1.0)  # 使用life_init作为默认值
        new_life = torch.ones(num_new, device=device) * birth_life
        layer.life = torch.cat([layer.life, new_life], dim=0)
    
    if hasattr(layer, 'alive_mask'):
        # 扩展alive_mask以匹配新的输出通道数
        new_alive = torch.ones(num_new, dtype=torch.bool, device=device)
        layer.alive_mask = torch.cat([layer.alive_mask, new_alive], dim=0)
    
    if hasattr(layer, 'ema_importance'):
        new_importance = torch.zeros(num_new, device=device)
        layer.ema_importance = torch.cat([layer.ema_importance, new_importance], dim=0)
        
    if hasattr(layer, 'importance'):
        new_importance = torch.zeros(num_new, device=device)
        layer.importance = torch.cat([layer.importance, new_importance], dim=0)
    
    # 更新下一层的输入通道
    if next_layer is not None and isinstance(next_layer, LifeConv2d):
        next_old_weight = next_layer.weight.data
        next_new_weight_shape = (next_layer.out_channels, num_new, 
                                next_layer.kernel_size[0], next_layer.kernel_size[1])
        next_new_weight_part = _initialize_weights(next_new_weight_shape, init_strategy, device)
        next_new_weight = torch.cat([next_old_weight, next_new_weight_part], dim=1)
        
        next_layer.in_channels = new_out
        next_layer.weight = nn.Parameter(next_new_weight)


def _initialize_weights(shape: Tuple[int, ...], strategy: str, device: torch.device) -> torch.Tensor:
    """
    初始化权重张量
    
    参数:
        shape: 张量形状
        strategy: 初始化策略
        device: 设备
    
    返回:
        初始化的权重张量
    """
    if strategy == "xavier":
        return torch.empty(shape, device=device).normal_(0, (2.0 / (shape[0] + shape[1])) ** 0.5)
    elif strategy == "kaiming":
        return torch.empty(shape, device=device).normal_(0, (2.0 / shape[1]) ** 0.5)
    elif strategy == "zero":
        return torch.zeros(shape, device=device)
    elif strategy == "small_random":
        return torch.empty(shape, device=device).normal_(0, 0.01)
    elif strategy == "targeted":
        # 目标化初始化：基于输入特征统计的智能初始化
        # 这里使用改进的Xavier初始化，考虑了网络的深度和宽度
        fan_in = shape[1] if len(shape) > 1 else shape[0]
        fan_out = shape[0]
        # 使用适应性的标准差
        std = (2.0 / (fan_in + fan_out)) ** 0.5 * 0.8  # 稍微保守一点
        return torch.empty(shape, device=device).normal_(0, std)
    else:
        raise ValueError(f"未知的初始化策略: {strategy}")


def validate_layer_dimensions(layer: nn.Module) -> bool:
    """
    验证层的维度一致性
    
    参数:
        layer: 要验证的层
    
    返回:
        验证是否通过
    """
    if isinstance(layer, LifeLinear):
        expected_weight_shape = (layer.out_features, layer.in_features)
        if layer.weight.shape != expected_weight_shape:
            print(f"LifeLinear权重形状错误: 期望 {expected_weight_shape}, 实际 {layer.weight.shape}")
            return False
        
        if layer.bias is not None and layer.bias.shape != (layer.out_features,):
            print(f"LifeLinear偏置形状错误: 期望 ({layer.out_features},), 实际 {layer.bias.shape}")
            return False
    
    elif isinstance(layer, LifeConv2d):
        expected_weight_shape = (layer.out_channels, layer.in_channels, 
                                layer.kernel_size[0], layer.kernel_size[1])
        if layer.weight.shape != expected_weight_shape:
            print(f"LifeConv2d权重形状错误: 期望 {expected_weight_shape}, 实际 {layer.weight.shape}")
            return False
        
        if layer.bias is not None and layer.bias.shape != (layer.out_channels,):
            print(f"LifeConv2d偏置形状错误: 期望 ({layer.out_channels},), 实际 {layer.bias.shape}")
            return False
    
    return True
