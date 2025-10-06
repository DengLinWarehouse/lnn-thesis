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
        print(f"    [HeadSync] Layer {layer.__class__.__name__} output: {layer.out_features} -> {new_out}")
        print(f"    [HeadSync] Next layer input: {next_layer.in_features} -> {new_out}")
        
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
        
        print(f"    [HeadSync] Successfully synced: next layer now expects {next_layer.in_features} inputs")
    elif next_layer is not None:
        print(f"    [HeadSync] Next layer is not LifeLinear: {type(next_layer)}")
    else:
        print(f"    [HeadSync] No next layer found for layer with {new_out} outputs")


def _add_conv_channels(
    layer: LifeConv2d,
    num_new: int,
    next_layer: Optional[nn.Module],
    init_strategy: str
) -> None:
    """向LifeConv2d层添加新通道"""
    device = layer.weight.device
    current_out = layer.out_channels
    original_out_channels = current_out  # 记录原始输出通道数，用于下游同步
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
        
    # 🔧 关键修复：同步更新后续的BatchNorm层和下游LifeConv2d层
    _sync_batchnorm_after_conv_growth(layer, new_out, device)
    _sync_all_downstream_lifeconv_layers(layer, new_out, original_out_channels, device)
    
    # 🚀 新增：检查并同步Backbone-Head连接
    _sync_backbone_head_connection(layer, new_out, original_out_channels, device)
    
    # 🔥 新增：延迟Feature Fusion同步（避免多次覆盖）
    _register_feature_fusion_sync_needed(layer, device)
        
    if hasattr(layer, 'importance'):
        new_importance = torch.zeros(num_new, device=device)
        layer.importance = torch.cat([layer.importance, new_importance], dim=0)
    

def _sync_batchnorm_after_conv_growth(conv_layer: LifeConv2d, new_out_channels: int, device: torch.device) -> None:
    """同步更新LifeConv2d层后的BatchNorm层，解决通道数不匹配问题"""
    
    # 🔧 新策略：通过递归搜索所有模块树，找到LifeConv2d后的BatchNorm层
    def find_and_update_batchnorm(module, target_conv):
        """递归查找目标Conv层并更新后续的BatchNorm层"""
        # 检查当前模块的子模块
        if hasattr(module, '_modules'):
            children_list = list(module.children())
            
            # 在当前级别查找target_conv
            for i, child in enumerate(children_list):
                if child is target_conv:
                    # 找到target_conv，搜索后续的BatchNorm和LifeConv2d层
                    updated_something = False
                    for j in range(i + 1, len(children_list)):
                        next_child = children_list[j]
                        if isinstance(next_child, (nn.BatchNorm2d, nn.BatchNorm1d)):
                            old_features = next_child.num_features
                            _update_batchnorm_channels(next_child, new_out_channels, device)
                            print(f"    BatchNorm updated: {old_features} -> {new_out_channels} channels")
                            updated_something = True
                            # 继续搜索后续的LifeConv2d层
                        elif isinstance(next_child, (nn.ReLU, nn.Dropout, nn.Dropout2d, nn.Identity)):
                            # 跳过这些层，继续搜索
                            continue
                        elif hasattr(next_child, 'ema_input_magnitude'):
                            # 🔧 新增：同步后续LifeConv2d层的ema_input_magnitude
                            old_input_channels = next_child.ema_input_magnitude.size(0)
                            if old_input_channels != new_out_channels:
                                _update_lifeconv_input_channels(next_child, new_out_channels, device)
                                print(f"    LifeConv2d ema_input_magnitude updated: {old_input_channels} -> {new_out_channels}")
                                updated_something = True
                            return True  # 找到并处理了LifeConv2d，可以返回
                        else:
                            # 遇到其他类型的层，停止当前分支搜索
                            break
                    
                    # 如果更新了BatchNorm但没有找到后续的LifeConv2d，也返回True
                    if updated_something:
                        return True
                
                # 递归搜索子模块
                if find_and_update_batchnorm(child, target_conv):
                    return True
        
        return False
    
    # 🔧 全局搜索策略：遍历所有可能的根模块
    import gc
    success = False
    
    # 方法1：通过垃圾回收器查找所有引用conv_layer的模块
    for obj in gc.get_referrers(conv_layer):
        if isinstance(obj, nn.Module) and obj is not conv_layer:
            if find_and_update_batchnorm(obj, conv_layer):
                success = True
                break
    
    # 方法2：如果方法1失败，尝试查找已知的根模块类型
    if not success:
        for obj in gc.get_objects():
            if isinstance(obj, nn.Sequential) and any(child is conv_layer for child in obj.children()):
                if find_and_update_batchnorm(obj, conv_layer):
                    success = True
                    break
    
    if not success:
        print(f"    Warning: No BatchNorm layer found for LifeConv2d")


def _find_parent_module(target_layer: nn.Module) -> Optional[nn.Module]:
    """查找目标层的父模块"""
    import gc
    
    # 通过垃圾收集器查找引用该层的模块
    for obj in gc.get_referrers(target_layer):
        if isinstance(obj, nn.Module) and hasattr(obj, '_modules'):
            for child in obj.children():
                if child is target_layer:
                    return obj
    return None


def _update_batchnorm_channels(bn_layer: nn.Module, new_num_features: int, device: torch.device) -> None:
    """更新BatchNorm层的通道数和相关缓冲区"""
    old_num_features = bn_layer.num_features
    num_new = new_num_features - old_num_features
    
    if num_new <= 0:
        return  # 没有新增通道
    
    # 更新num_features
    bn_layer.num_features = new_num_features
    
    # 扩展weight和bias参数
    if bn_layer.affine:
        # 扩展weight (scale)
        old_weight = bn_layer.weight.data
        new_weight_part = torch.ones(num_new, device=device)  # 新通道的scale初始化为1
        bn_layer.weight = nn.Parameter(torch.cat([old_weight, new_weight_part], dim=0))
        
        # 扩展bias (shift)
        old_bias = bn_layer.bias.data
        new_bias_part = torch.zeros(num_new, device=device)  # 新通道的bias初始化为0
        bn_layer.bias = nn.Parameter(torch.cat([old_bias, new_bias_part], dim=0))
    
    # 扩展running_mean和running_var缓冲区
    if bn_layer.track_running_stats:
        # 扩展running_mean
        old_running_mean = bn_layer.running_mean.data
        new_mean_part = torch.zeros(num_new, device=device)  # 新通道的均值初始化为0
        bn_layer.running_mean = torch.cat([old_running_mean, new_mean_part], dim=0)
        
        # 扩展running_var
        old_running_var = bn_layer.running_var.data
        new_var_part = torch.ones(num_new, device=device)   # 新通道的方差初始化为1
        bn_layer.running_var = torch.cat([old_running_var, new_var_part], dim=0)
        
        # 更新num_batches_tracked（保持不变，因为它不依赖于通道数）


def _sync_all_downstream_lifeconv_layers(conv_layer: LifeConv2d, new_out_channels: int, original_out_channels: int, device: torch.device) -> None:
    """
    智能同步所有可能受影响的下游LifeConv2d层的ema_input_magnitude
    
    新策略：基于网络拓扑结构和层命名模式进行智能跨容器同步
    """
    import gc
    
    def _layer_in_module(target_layer, module):
        """检查target_layer是否在module中"""
        try:
            for child in module.modules():
                if child is target_layer:
                    return True
            return False
        except:
            return False
    
    def find_root_backbone_module(target_layer):
        """找到OptimizedLifeCnnBackbone根模块 - 改进版"""
        import gc
        
        # 策略1：直接通过垃圾收集器查找所有可能的backbone实例
        for obj in gc.get_objects():
            if (hasattr(obj, '__class__') and 
                ('OptimizedLifeCnnBackbone' in obj.__class__.__name__ or
                 'LifeCnnBackbone' in obj.__class__.__name__ or
                 obj.__class__.__name__ == 'OptimizedLifeCnnBackbone')):
                # 验证这个backbone是否包含我们的target_layer
                if _layer_in_module(target_layer, obj):
                    return obj
        
        # 策略2：通过引用链向上查找
        visited = set()
        def recursive_search(current_obj, depth=0):
            if depth > 5 or id(current_obj) in visited:  # 防止无限递归
                return None
            visited.add(id(current_obj))
            
            # 检查当前对象是否是backbone
            if (isinstance(current_obj, nn.Module) and 
                hasattr(current_obj, '__class__') and
                ('Backbone' in current_obj.__class__.__name__ or 
                 'OptimizedLife' in current_obj.__class__.__name__)):
                if _layer_in_module(target_layer, current_obj):
                    return current_obj
            
            # 向上查找引用者
            for ref in gc.get_referrers(current_obj):
                if isinstance(ref, nn.Module) and ref is not current_obj:
                    result = recursive_search(ref, depth + 1)
                    if result:
                        return result
            return None
        
        return recursive_search(target_layer)
    
    def analyze_layer_topology(backbone_module, target_layer):
        """
        分析层拓扑结构，识别跨Sequential的连接关系
        
        OptimizedLifeCnnBackbone结构：
        - stage1: [conv1(3->64), conv2(64->64)] -> 输出64
        - stage2: [conv1(64->128), conv2(128->128)] -> 输出128  
        - stage3: [conv1(128->256), conv2(256->256)] -> 输出256
        - 等等...
        """
        stage_info = {}
        
        # 收集各个stage的信息
        for stage_name in ['stage1', 'stage2', 'stage3', 'stage4', 'stage5']:
            if hasattr(backbone_module, stage_name):
                stage_module = getattr(backbone_module, stage_name)
                stage_convs = []
                for child in stage_module.modules():
                    if hasattr(child, 'ema_input_magnitude'):
                        stage_convs.append(child)
                stage_info[stage_name] = {
                    'module': stage_module,
                    'conv_layers': stage_convs
                }
        
        return stage_info
    
    def find_target_stage_and_position(stage_info, target_layer):
        """找到target_layer所在的stage和位置"""
        for stage_name, info in stage_info.items():
            for i, conv_layer in enumerate(info['conv_layers']):
                if conv_layer is target_layer:
                    return stage_name, i
        return None, None
    
    def determine_affected_layers(stage_info, target_stage, target_position, old_out_channels):
        """
        确定受影响的层
        
        规则：
        1. 如果是stage内的第一个conv(conv1)增长，影响同stage的第二个conv(conv2)
        2. 如果是stage内的第二个conv(conv2)增长，影响下一个stage的第一个conv
        """
        affected_layers = []
        
        # 获取stage编号
        current_stage_num = int(target_stage[-1])  # 从stage1获取1
        
        if target_position == 0:  # 第一个conv (conv1)
            # 影响同stage的第二个conv
            if len(stage_info[target_stage]['conv_layers']) > 1:
                conv2 = stage_info[target_stage]['conv_layers'][1]
                if conv2.ema_input_magnitude.size(0) == old_out_channels:
                    affected_layers.append(conv2)
                    
        elif target_position == 1:  # 第二个conv (conv2)
            # 影响下一个stage的第一个conv
            next_stage = f'stage{current_stage_num + 1}'
            if next_stage in stage_info and stage_info[next_stage]['conv_layers']:
                next_conv1 = stage_info[next_stage]['conv_layers'][0]
                if next_conv1.ema_input_magnitude.size(0) == old_out_channels:
                    affected_layers.append(next_conv1)
        
        return affected_layers
    
    # 执行智能同步
    backbone_module = find_root_backbone_module(conv_layer)
    if not backbone_module:
        # 添加更详细的调试信息
        print(f"    [Debug] Failed to find backbone for layer: {type(conv_layer).__name__}")
        
        # 尝试简化策略：直接通过引用链查找包含多个stage的模块
        import gc
        for obj in gc.get_referrers(conv_layer):
            if (isinstance(obj, nn.Module) and obj is not conv_layer and
                hasattr(obj, 'stage1') and hasattr(obj, 'stage2')):
                print(f"    [Debug] Found module with stages: {type(obj).__name__}")
                backbone_module = obj
                break
        
        if not backbone_module:
            print("    [Warning] Could not find backbone module, using fallback EMA sync")
            # 备用策略：简单的全局EMA同步
            _fallback_ema_sync(conv_layer, new_out_channels, original_out_channels, device)
            return
    
    # 分析网络拓扑
    stage_info = analyze_layer_topology(backbone_module, conv_layer)
    target_stage, target_position = find_target_stage_and_position(stage_info, conv_layer)
    
    if target_stage is None:
        print(f"    [Warning] Could not locate target layer in backbone structure")
        return
    
    # 使用传入的原始输出通道数（精确值）
    old_out_channels = original_out_channels
    
    # 找到需要更新的层
    affected_layers = determine_affected_layers(stage_info, target_stage, target_position, old_out_channels)
    
    print(f"    [Topology] Target: {target_stage}[{target_position}], Old channels: {old_out_channels}, New: {new_out_channels}")
    
    # 更新受影响的层
    for affected_layer in affected_layers:
        current_input_channels = affected_layer.ema_input_magnitude.size(0)
        if current_input_channels != new_out_channels:
            _update_lifeconv_input_channels(affected_layer, new_out_channels, device)
            print(f"    [Topology] LifeConv2d ema_input_magnitude updated: {current_input_channels} -> {new_out_channels}")


def _fallback_ema_sync(conv_layer: LifeConv2d, new_out_channels: int, original_out_channels: int, device: torch.device) -> None:
    """
    备用的EMA同步策略：简单粗暴但有效
    
    当无法找到backbone模块时，使用这个方法进行全局搜索和同步
    """
    import gc
    
    old_out_channels = original_out_channels  # 使用精确的原始输出通道数
    
    print(f"    [Fallback] Searching for LifeConv2d layers with input_channels={old_out_channels}")
    
    # 全局搜索所有LifeConv2d层
    updated_count = 0
    for obj in gc.get_objects():
        if (hasattr(obj, 'ema_input_magnitude') and 
            obj is not conv_layer and 
            isinstance(obj, type(conv_layer))):
            
            current_input_channels = obj.ema_input_magnitude.size(0)
            
            # 如果这个层的输入通道数匹配我们要更新的输出通道数
            if current_input_channels == old_out_channels:
                _update_lifeconv_input_channels(obj, new_out_channels, device)
                print(f"    [Fallback] Updated LifeConv2d: {current_input_channels} -> {new_out_channels}")
                updated_count += 1
                
                # 为了避免过度更新，限制更新数量
                if updated_count >= 3:  # 最多更新3个层
                    break
    
    if updated_count == 0:
        print(f"    [Fallback] No matching LifeConv2d layers found for update")
    else:
        print(f"    [Fallback] Successfully updated {updated_count} LifeConv2d layers")


def _update_lifeconv_input_channels(conv_layer: nn.Module, new_input_channels: int, device: torch.device) -> None:
    """更新LifeConv2d层的输入通道相关状态"""
    if not hasattr(conv_layer, 'ema_input_magnitude'):
        return
    
    old_input_channels = conv_layer.ema_input_magnitude.size(0)
    if old_input_channels == new_input_channels:
        return  # 已经匹配，无需更新
    
    if new_input_channels > old_input_channels:
        # 输入通道增加，需要扩展ema_input_magnitude
        num_new = new_input_channels - old_input_channels
        new_ema_part = torch.zeros(num_new, device=device, dtype=conv_layer.ema_input_magnitude.dtype)
        conv_layer.ema_input_magnitude = torch.cat([conv_layer.ema_input_magnitude, new_ema_part], dim=0)
    else:
        # 输入通道减少，需要截断ema_input_magnitude
        conv_layer.ema_input_magnitude = conv_layer.ema_input_magnitude[:new_input_channels].contiguous()
    
    # 同时更新权重的输入通道维度
    if hasattr(conv_layer, 'weight') and isinstance(conv_layer.weight, nn.Parameter):
        old_weight = conv_layer.weight.data  # [out_channels, old_in_channels, H, W]
        out_channels, old_in_channels, h, w = old_weight.shape
        
        if old_in_channels != new_input_channels:
            if new_input_channels > old_in_channels:
                # 扩展权重的输入维度
                num_new_inputs = new_input_channels - old_in_channels
                new_weight_part = torch.zeros(out_channels, num_new_inputs, h, w, 
                                            device=device, dtype=old_weight.dtype)
                # 使用小的随机值初始化新的输入连接
                nn.init.normal_(new_weight_part, mean=0, std=0.01)
                new_weight = torch.cat([old_weight, new_weight_part], dim=1)
            else:
                # 截断权重的输入维度
                new_weight = old_weight[:, :new_input_channels]
            
            # 更新权重参数
            conv_layer.weight = nn.Parameter(new_weight)
            
            # 更新in_channels属性
            conv_layer.in_channels = new_input_channels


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


def _sync_backbone_head_connection(conv_layer: LifeConv2d, new_out_channels: int, original_out_channels: int, device: torch.device) -> None:
    """
    智能同步Backbone-Head连接，确保维度匹配（带去重机制）
    
    当OptimizedLifeCnnBackbone的最后一层（stage5）通道数改变时，
    需要同步更新LifeMLP head的第一层LifeLinear的输入维度
    
    新增功能：避免同一训练步骤中的重复同步
    """
    import gc
    # 延迟导入避免循环依赖
    try:
        from ..layers.life_linear import LifeLinear
        from ..layers.life_sequential import LifeSequential
    except ImportError:
        # 备用导入策略
        LifeLinear = None
        LifeSequential = None
    
    # 步骤1：检查是否是backbone的最后一层
    if not _is_backbone_final_layer(conv_layer):
        return  # 只有backbone的最后一层改变才需要同步head
    
    # 步骤2：生成连接标识符，避免重复同步
    backbone_module = _find_backbone_module(conv_layer)
    if not backbone_module:
        return
    
    connection_id = (id(backbone_module), id(conv_layer))
    
    # 检查是否已经在这个训练步骤中同步过
    if connection_id in _synced_backbone_head_connections:
        print(f"    [BackboneHead] Skipping duplicate sync for backbone connection {connection_id}")
        return
    
    print(f"    [BackboneHead] Detected backbone final layer growth: {original_out_channels} -> {new_out_channels}")
    
    # 步骤3：查找相关的head模块
    head_module = _find_connected_head_module(conv_layer)
    if not head_module:
        print("    [BackboneHead] No connected head module found")
        return
    
    # 步骤4：智能确定当前head的输入维度（而不是使用固定的original_out_channels）
    current_head_input_dim = _get_current_head_input_dim(head_module)
    if current_head_input_dim is None:
        print("    [BackboneHead] Could not determine current head input dimension")
        return
    
    # 步骤5：智能计算实际的backbone输出维度
    actual_output_dim = _calculate_actual_backbone_output_dim(backbone_module, new_out_channels)
    
    # 步骤6：更新head的第一层
    success = _update_head_first_layer(head_module, actual_output_dim, current_head_input_dim, device)
    if success:
        print(f"    [BackboneHead] Successfully updated head input: {current_head_input_dim} -> {actual_output_dim}")
        # 标记这个连接已经同步，避免重复
        _synced_backbone_head_connections.add(connection_id)
    else:
        print(f"    [BackboneHead] Failed to update head input dimensions")


def _calculate_actual_backbone_output_dim(backbone_module, stage5_channels: int) -> int:
    """
    计算backbone的实际输出维度
    
    关键逻辑：
    - 如果启用了feature_fusion，输出始终是512通道
    - 如果未启用feature_fusion，输出是stage5的通道数
    """
    try:
        # 检查是否有特征融合层
        if hasattr(backbone_module, 'feature_fusion') and backbone_module.feature_fusion is not None:
            # 特征融合层始终输出512通道（根据optimized_life_cnn.py第277行）
            print(f"    [BackboneHead] Feature fusion enabled, actual output: 512")
            return 512
        else:
            # 无特征融合时，输出等于stage5的通道数
            print(f"    [BackboneHead] No feature fusion, actual output: {stage5_channels}")
            return stage5_channels
            
    except Exception as e:
        print(f"    [BackboneHead] Error calculating actual output dim: {e}")
        # 默认使用stage5通道数作为安全回退
        return stage5_channels


def _is_backbone_final_layer(conv_layer: LifeConv2d) -> bool:
    """
    判断给定的LifeConv2d层是否是backbone的最后一层
    
    对于OptimizedLifeCnnBackbone，最后一层是stage5的第二个conv层
    """
    # 通过层的名称判断
    layer_name = getattr(conv_layer, 'name', '')
    if 'stage5' in layer_name:
        # 进一步检查是否是stage5的最后一个conv层
        return True  # 简化判断，stage5的所有层都可能影响输出维度
    
    # 通过模块遍历判断（备用策略）
    import gc
    for obj in gc.get_referrers(conv_layer):
        if hasattr(obj, '__class__') and 'OptimizedLifeCnnBackbone' in obj.__class__.__name__:
            # 找到backbone，检查stage5
            if hasattr(obj, 'stage5'):
                stage5_convs = []
                for module in obj.stage5.modules():
                    if hasattr(module, 'out_channels') and module is not obj.stage5:
                        stage5_convs.append(module)
                
                # 如果是stage5的任一conv层，都可能影响输出
                if conv_layer in stage5_convs:
                    return True
    
    return False


def _find_connected_head_module(backbone_layer: LifeConv2d):
    """
    查找与backbone连接的head模块
    
    在CIFAR-100模型中，通常是nn.Sequential([backbone, head])的结构
    """
    import gc
    # 使用字符串比较避免导入问题
    LifeSequential = None
    try:
        from ..layers.life_sequential import LifeSequential
    except ImportError:
        pass
    
    # 策略1：通过Sequential容器查找
    for obj in gc.get_objects():
        # 使用类名字符串比较避免导入问题
        is_target_sequential = (isinstance(obj, nn.Sequential) or 
                              (LifeSequential is not None and isinstance(obj, LifeSequential)) or
                              'LifeSequential' in str(type(obj)))
        
        if is_target_sequential:
            try:
                children = list(obj.children())
                if len(children) >= 2:
                    backbone_candidate = children[0]
                    head_candidate = children[1]
                    
                    # 检查backbone是否包含我们的层
                    if _contains_layer(backbone_candidate, backbone_layer):
                        # 检查head是否是LifeSequential或类似结构
                        if ('LifeSequential' in str(type(head_candidate)) or
                            (LifeSequential is not None and isinstance(head_candidate, LifeSequential))):
                            return head_candidate
                        elif hasattr(head_candidate, '__iter__'):  # 可能是ModuleList等
                            return head_candidate
            except:
                continue
    
    return None


def _contains_layer(module: nn.Module, target_layer: nn.Module) -> bool:
    """检查module是否包含target_layer"""
    try:
        for child in module.modules():
            if child is target_layer:
                return True
        return False
    except:
        return False


def _get_current_head_input_dim(head_module) -> int:
    """
    智能获取head模块第一层的当前输入维度
    
    这避免了使用固定的original_out_channels，
    而是基于实际的head状态确定当前输入维度
    """
    try:
        from ..layers.life_linear import LifeLinear
        from ..layers.life_sequential import LifeSequential
    except ImportError:
        LifeLinear = None
        LifeSequential = None
    
    try:
        is_life_sequential = ('LifeSequential' in str(type(head_module)) or
                            (LifeSequential is not None and isinstance(head_module, LifeSequential)))
        
        if is_life_sequential:
            # 获取第一层
            if len(head_module.layers) > 0:
                first_layer = head_module.layers[0]
                
                is_life_linear = ('LifeLinear' in str(type(first_layer)) or
                                (LifeLinear is not None and isinstance(first_layer, LifeLinear)))
                
                if is_life_linear:
                    return first_layer.in_features
        
        # 处理其他类型的head模块
        elif hasattr(head_module, '__iter__'):
            for layer in head_module:
                is_life_linear = ('LifeLinear' in str(type(layer)) or
                                (LifeLinear is not None and isinstance(layer, LifeLinear)))
                
                if is_life_linear:
                    return layer.in_features
                break  # 只检查第一层
        
        return None
        
    except Exception as e:
        print(f"    [BackboneHead] Error getting current head input dim: {e}")
        return None


def _update_head_first_layer(head_module, new_input_dim: int, old_input_dim: int, device: torch.device) -> bool:
    """
    更新head模块的第一层LifeLinear的输入维度
    
    参数：
    - head_module: head模块（通常是LifeSequential）
    - new_input_dim: 新的输入维度
    - old_input_dim: 原始输入维度
    - device: 设备
    """
    try:
        from ..layers.life_linear import LifeLinear
        from ..layers.life_sequential import LifeSequential
    except ImportError:
        LifeLinear = None
        LifeSequential = None
        
    try:
        is_life_sequential = ('LifeSequential' in str(type(head_module)) or
                            (LifeSequential is not None and isinstance(head_module, LifeSequential)))
        
        if is_life_sequential:
            # 获取第一层
            if len(head_module.layers) > 0:
                first_layer = head_module.layers[0]
                
                is_life_linear = ('LifeLinear' in str(type(first_layer)) or
                                (LifeLinear is not None and isinstance(first_layer, LifeLinear)))
                
                if is_life_linear:
                    # 检查输入维度是否匹配
                    current_in_features = first_layer.in_features
                    if current_in_features == old_input_dim:
                        # 更新输入维度
                        _resize_lifelinear_input(first_layer, new_input_dim, device)
                        return True
                    else:
                        print(f"    [BackboneHead] Dimension mismatch: expected {old_input_dim}, got {current_in_features}")
                        return False
        
        # 处理其他类型的head模块
        elif hasattr(head_module, '__iter__'):
            for layer in head_module:
                is_life_linear = ('LifeLinear' in str(type(layer)) or
                                (LifeLinear is not None and isinstance(layer, LifeLinear)))
                
                if is_life_linear:
                    current_in_features = layer.in_features
                    if current_in_features == old_input_dim:
                        _resize_lifelinear_input(layer, new_input_dim, device)
                        return True
                    break  # 只处理第一层
        
        return False
        
    except Exception as e:
        print(f"    [BackboneHead] Error updating head first layer: {e}")
        return False


def _resize_lifelinear_input(layer: 'LifeLinear', new_input_dim: int, device: torch.device) -> None:
    """
    调整LifeLinear层的输入维度
    
    这涉及调整weight张量和相关的生命机制状态
    """
    try:
        old_input_dim = layer.in_features
        
        # 更新in_features
        layer.in_features = new_input_dim
        
        # 调整weight张量：[out_features, in_features]
        old_weight = layer.weight.data  # [out_features, old_input_dim]
        
        if new_input_dim > old_input_dim:
            # 扩展输入维度：添加新的输入连接
            num_new_inputs = new_input_dim - old_input_dim
            new_weight_part = torch.randn(layer.out_features, num_new_inputs, device=device) * 0.01
            new_weight = torch.cat([old_weight, new_weight_part], dim=1)
        else:
            # 缩减输入维度：移除多余的输入连接
            new_weight = old_weight[:, :new_input_dim]
        
        # 更新权重
        layer.weight = nn.Parameter(new_weight)
        
        # 更新相关的生命机制状态（如果存在）
        if hasattr(layer, 'ema_input_magnitude'):
            if new_input_dim > old_input_dim:
                # 扩展ema_input_magnitude
                num_new = new_input_dim - old_input_dim
                new_ema_part = torch.zeros(num_new, device=device)
                layer.ema_input_magnitude = torch.cat([layer.ema_input_magnitude, new_ema_part], dim=0)
            else:
                # 缩减ema_input_magnitude
                layer.ema_input_magnitude = layer.ema_input_magnitude[:new_input_dim]
        
        print(f"    [BackboneHead] LifeLinear input resized: {old_input_dim} -> {new_input_dim}")
        
    except Exception as e:
        print(f"    [BackboneHead] Error resizing LifeLinear input: {e}")
        raise


# 全局状态：追踪需要Feature Fusion同步的backbone
_pending_feature_fusion_syncs = set()

# 全局状态：追踪已同步的Backbone-Head连接（避免重复同步）
_synced_backbone_head_connections = set()


def _register_feature_fusion_sync_needed(conv_layer: LifeConv2d, device: torch.device) -> None:
    """
    注册需要Feature Fusion同步的backbone，但延迟到批量处理
    
    这避免了多个层增长时的重复同步覆盖问题
    """
    backbone_module = _find_backbone_module(conv_layer)
    if backbone_module and hasattr(backbone_module, 'feature_fusion') and backbone_module.feature_fusion is not None:
        _pending_feature_fusion_syncs.add((id(backbone_module), backbone_module, device))
        print(f"    [FeatureFusion] Registered backbone {type(backbone_module).__name__} for delayed sync")


def perform_pending_feature_fusion_syncs():
    """
    执行所有待处理的Feature Fusion同步
    
    这个函数应该在所有层增长操作完成后调用
    """
    global _pending_feature_fusion_syncs
    
    if not _pending_feature_fusion_syncs:
        return
    
    print(f"    [FeatureFusion] Performing batch sync for {len(_pending_feature_fusion_syncs)} backbones")
    
    for backbone_id, backbone_module, device in _pending_feature_fusion_syncs:
        _sync_feature_fusion_layer_immediate(backbone_module, device)
    
    # 清空待处理列表
    _pending_feature_fusion_syncs.clear()


def _sync_feature_fusion_layer_immediate(backbone_module, device: torch.device) -> None:
    """
    立即同步单个backbone的Feature Fusion层
    """
    print(f"    [FeatureFusion] Syncing feature_fusion for {type(backbone_module).__name__}")
    
    # 计算当前所有stage的实际输出通道数
    current_channels = _calculate_current_stage_channels(backbone_module)
    expected_channels = _get_feature_fusion_expected_channels(backbone_module.feature_fusion)
    
    print(f"    [FeatureFusion] Current stage channels: {current_channels} (total: {sum(current_channels)})")
    print(f"    [FeatureFusion] Expected fusion input: {expected_channels}")
    
    if sum(current_channels) != expected_channels:
        print(f"    [FeatureFusion] Channel mismatch detected: expected {expected_channels}, got {sum(current_channels)}")
        
        # 更新feature_fusion层
        success = _update_feature_fusion_conv(backbone_module.feature_fusion, sum(current_channels), device)
        if success:
            print(f"    [FeatureFusion] Successfully updated: {expected_channels} -> {sum(current_channels)} channels")
        else:
            print(f"    [FeatureFusion] Failed to update feature fusion layer")
    else:
        print(f"    [FeatureFusion] No update needed: channels={sum(current_channels)}")


def _sync_feature_fusion_layer(conv_layer: LifeConv2d, new_out_channels: int, original_out_channels: int, device: torch.device) -> None:
    """
    ⚠️ 已废弃：此函数被新的延迟批量同步机制替代
    
    现在的流程：
    1. _register_feature_fusion_sync_needed: 注册需要同步的backbone
    2. perform_pending_feature_fusion_syncs: 在适当时机批量同步
    
    这避免了多个层增长时的重复同步覆盖问题
    """
    # 保留空实现以维持兼容性，实际同步工作由批量同步机制完成
    pass


def _find_backbone_module(conv_layer: LifeConv2d):
    """查找包含conv_layer的OptimizedLifeCnnBackbone模块"""
    import gc
    
    # 策略1：直接通过引用者查找
    for obj in gc.get_referrers(conv_layer):
        if hasattr(obj, '__class__') and 'OptimizedLifeCnnBackbone' in obj.__class__.__name__:
            return obj
    
    # 策略2：通过全局搜索所有backbone实例
    for obj in gc.get_objects():
        if (hasattr(obj, '__class__') and 
            'OptimizedLifeCnnBackbone' in obj.__class__.__name__):
            # 验证这个backbone是否包含我们的conv_layer
            for module in obj.modules():
                if module is conv_layer:
                    return obj
    
    # 策略3：递归搜索（限制深度避免性能问题）
    visited = set()
    def recursive_search(current_obj, depth=0):
        if depth > 3 or id(current_obj) in visited:
            return None
        visited.add(id(current_obj))
        
        for ref in gc.get_referrers(current_obj):
            if (isinstance(ref, nn.Module) and ref is not current_obj and
                hasattr(ref, '__class__') and 'OptimizedLifeCnnBackbone' in ref.__class__.__name__):
                return ref
            elif isinstance(ref, nn.Module) and depth < 2:
                result = recursive_search(ref, depth + 1)
                if result:
                    return result
        return None
    
    return recursive_search(conv_layer)


def _calculate_current_stage_channels(backbone_module) -> list:
    """
    计算OptimizedLifeCnnBackbone所有stage的当前输出通道数
    
    返回：[stage1_channels, stage2_channels, stage3_channels, stage4_channels, stage5_channels]
    """
    stage_channels = []
    
    for stage_name in ['stage1', 'stage2', 'stage3', 'stage4', 'stage5']:
        if hasattr(backbone_module, stage_name):
            stage_module = getattr(backbone_module, stage_name)
            
            # 找到该stage的最后一个LifeConv2d层
            last_conv = None
            for module in stage_module.modules():
                if hasattr(module, 'out_channels') and module is not stage_module:
                    last_conv = module
            
            if last_conv and hasattr(last_conv, 'out_channels'):
                stage_channels.append(last_conv.out_channels)
            else:
                # 备用：使用默认值
                default_channels = {'stage1': 64, 'stage2': 128, 'stage3': 256, 'stage4': 512, 'stage5': 512}
                stage_channels.append(default_channels.get(stage_name, 512))
        else:
            # stage不存在，使用默认值
            default_channels = {'stage1': 64, 'stage2': 128, 'stage3': 256, 'stage4': 512, 'stage5': 512}
            stage_channels.append(default_channels.get(stage_name, 512))
    
    return stage_channels


def _get_feature_fusion_expected_channels(feature_fusion_module) -> int:
    """获取feature_fusion层当前期望的输入通道数"""
    try:
        # feature_fusion是一个Sequential，第一个是Conv2d
        conv_layer = None
        for module in feature_fusion_module.modules():
            if isinstance(module, nn.Conv2d):
                conv_layer = module
                break
        
        if conv_layer:
            return conv_layer.in_channels
        else:
            return 1472  # 默认值
    except:
        return 1472  # 默认值


def _update_feature_fusion_conv(feature_fusion_module, new_input_channels: int, device: torch.device) -> bool:
    """
    更新feature_fusion模块中Conv2d层的输入通道数
    
    参数：
    - feature_fusion_module: feature_fusion模块（通常是nn.Sequential）
    - new_input_channels: 新的输入通道数
    - device: 设备
    """
    try:
        # 找到feature_fusion中的Conv2d层
        conv_layer = None
        for module in feature_fusion_module.modules():
            if isinstance(module, nn.Conv2d):
                conv_layer = module
                break
        
        if not conv_layer:
            print("    [FeatureFusion] No Conv2d layer found in feature_fusion")
            return False
        
        old_input_channels = conv_layer.in_channels
        if old_input_channels == new_input_channels:
            return True  # 已经是正确的维度
        
        # 更新Conv2d层的输入通道数
        old_weight = conv_layer.weight.data  # [out_channels, in_channels, H, W]
        out_channels, _, kernel_h, kernel_w = old_weight.shape
        
        # 创建新的权重张量
        if new_input_channels > old_input_channels:
            # 扩展输入通道：添加新的通道权重
            num_new_channels = new_input_channels - old_input_channels
            new_weight_part = torch.randn(out_channels, num_new_channels, kernel_h, kernel_w, device=device) * 0.01
            new_weight = torch.cat([old_weight, new_weight_part], dim=1)
        else:
            # 缩减输入通道：移除多余的通道权重
            new_weight = old_weight[:, :new_input_channels, :, :]
        
        # 更新权重（注意：不能直接修改in_channels属性，但权重更新后会自动适配）
        conv_layer.weight = nn.Parameter(new_weight)
        
        print(f"    [FeatureFusion] Conv2d input channels updated: {old_input_channels} -> {new_input_channels}")
        return True
        
    except Exception as e:
        print(f"    [FeatureFusion] Error updating feature fusion Conv2d: {e}")
        return False
