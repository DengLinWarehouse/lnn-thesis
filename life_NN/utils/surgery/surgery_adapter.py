"""
手术函数适配器

为了保持向后兼容性，提供传统surgery_step接口的适配器。
这个适配器将传统的参数转换为新的layer_surgery_plans格式。
"""

from typing import Optional, Dict, Any, Tuple
import torch
import torch.nn as nn
from life_NN.models.layers import LifeSequential, LifeLinear, LifeConv2d


def get_layer_type_name(layer):
    """
    获取层的类型名称，便于在日志中显示
    
    参数:
        layer: 神经网络层
    
    返回:
        str: 层类型的友好显示名称
    """
    layer_name = layer.__class__.__name__
    
    # 映射到更友好的显示名称
    type_mapping = {
        'LifeLinear': 'LifeLinear',
        'LifeConv2d': 'LifeConv2d', 
        'ReLU': 'ReLU',
        'BatchNorm2d': 'BatchNorm',
        'MaxPool2d': 'MaxPool',
        'AdaptiveAvgPool2d': 'AdaptiveAvgPool',
        'Dropout': 'Dropout',
        'Sequential': 'Sequential',
        'LifeSequential': 'LifeSequential'
    }
    
    return type_mapping.get(layer_name, layer_name)
# from .layer_coordinator import surgery_step as new_surgery_step, create_surgery_plan
# 注意：layer_coordinator已删除，这些函数需要从其他地方导入或重新实现


def surgery_step(
    net: LifeSequential,
    old_opt: torch.optim.Optimizer,
    per_layer_fraction: float = 0.03,
    min_new: int = 1,
    max_new_total: int = 128,
    strategy: str = "targeted",
    input_bias_gamma: float = 1.5,
    init_scale: float = 1.0,
    birth_life: Optional[float] = None,
    migrate_adam_state: bool = True
) -> Optional[torch.optim.Optimizer]:
    """
    传统surgery_step函数的适配器 - 专注于再生操作
    
    这个适配器直接使用现有的add_new_neurons功能进行网络扩展，
    避免复杂的layer_surgery_plans逻辑。
    
    参数:
        net: LifeSequential网络
        old_opt: 旧的优化器
        per_layer_fraction: 每层再生比例
        min_new: 最小新增神经元数
        max_new_total: 最大总新增数
        strategy: 再生策略
        input_bias_gamma: 输入偏置伽马
        init_scale: 初始化缩放
        birth_life: 新生神经元生命值
        migrate_adam_state: 是否迁移Adam状态
    
    返回:
        新的优化器（如果migrate_adam_state为True）
    """
    
    # 实现完整的生命神经网络机制：死亡与再生的平衡
    try:
        death_count, birth_count = _perform_life_balance(
            net=net,
            per_layer_fraction=per_layer_fraction,
            min_new=min_new,
            max_new_total=max_new_total,
            birth_life=birth_life,
            init_strategy=strategy
        )
        
        if death_count > 0 or birth_count > 0:
            print(f"\n🧬 神经元生命循环完成：死亡 {death_count} 个神经元，再生 {birth_count} 个新神经元")
            print(f"    📈 净变化：{birth_count - death_count:+d} 个神经元")
            
            # 使用真实活力计算（考虑生命值质量）
            from life_NN.utils.true_vitality_calculator import compute_true_vitality, format_vitality_report
            try:
                metrics = compute_true_vitality(net)
                report = format_vitality_report(metrics, death_count, birth_count)
                print(report)
            except Exception as e:
                # 如果真实活力计算失败，回退到传统计算
                print(f"    [WARNING] 真实活力计算失败: {e}")
                total_neurons = 0
                alive_neurons = 0
                for layer in net.layers:
                    if hasattr(layer, 'out_features'):
                        total_neurons += layer.out_features
                        if hasattr(layer, 'alive_mask'):
                            alive_neurons += layer.alive_mask.sum().item()
                        else:
                            alive_neurons += layer.out_features
                    elif hasattr(layer, 'out_channels'):
                        total_neurons += layer.out_channels
                        if hasattr(layer, 'alive_mask'):
                            alive_neurons += layer.alive_mask.sum().item()
                        else:
                            alive_neurons += layer.out_channels
                
                if total_neurons > 0:
                    alive_ratio = alive_neurons / total_neurons
                    print(f"    [传统计算] 神经元存活率：{alive_neurons}/{total_neurons} ({alive_ratio:.1%})")
        else:
            print("🔄 网络生命平衡：无需调整")
        
        # 返回优化器
        return old_opt if migrate_adam_state else None
        
    except Exception as e:
        print(f"再生失败：{e}")
        import traceback
        traceback.print_exc()
        # 如果再生失败，返回原优化器
        return old_opt if migrate_adam_state else None


def _perform_life_balance(
    net: LifeSequential,
    per_layer_fraction: float,
    min_new: int,
    max_new_total: int,
    birth_life: Optional[float] = None,
    init_strategy: str = "targeted"
) -> Tuple[int, int]:
    """
    执行完整的生命神经网络循环：死亡与再生的平衡
    
    参数:
        net: 网络
        per_layer_fraction: 每层再生比例
        min_new: 最小新增数
        max_new_total: 最大总新增数
        birth_life: 新生神经元生命值
        init_strategy: 初始化策略
    
    返回:
        (死亡神经元数, 新生神经元数)
    """
    from .neuron_surgery import add_new_neurons, compact_neurons
    
    total_deaths = 0
    total_births = 0
    layers = net.layers
    
    # 第一阶段：自然死亡 - 移除生命值过低的神经元
    for i, layer in enumerate(layers):
        if isinstance(layer, (LifeLinear, LifeConv2d)) and hasattr(layer, 'life') and hasattr(layer, 'alive_mask'):
            # 检查是否有神经元需要死亡
            current_alive = layer.alive_mask.sum().item()
            
            # 基于生命值进行自然淘汰
            death_mask = (layer.life <= 0.1) & layer.alive_mask  # 生命值过低的神经元
            
            # 确保至少保留一些核心神经元
            min_survive = max(current_alive // 4, 10)  # 至少保留25%或10个神经元
            if current_alive - death_mask.sum().item() < min_survive:
                # 如果死亡太多，只淘汰生命值最低的一些
                if current_alive > min_survive:
                    num_to_kill = current_alive - min_survive
                    _, lowest_indices = torch.topk(layer.life[layer.alive_mask], 
                                                 k=num_to_kill, largest=False)
                    alive_indices = torch.where(layer.alive_mask)[0]
                    kill_indices = alive_indices[lowest_indices]
                    
                    # 更新alive_mask
                    layer.alive_mask[kill_indices] = False
                    deaths = num_to_kill
                else:
                    deaths = 0
            else:
                layer.alive_mask &= ~death_mask
                deaths = death_mask.sum().item()
            
            total_deaths += deaths
            if deaths > 0:
                remaining = layer.alive_mask.sum().item()
                life_mean = layer.life[layer.alive_mask].mean().item() if remaining > 0 else 0.0
                layer_type = get_layer_type_name(layer)
                print(f"💀 Layer {i} ({layer_type}): {deaths} 个神经元自然死亡 (剩余: {remaining}, 平均生命值: {life_mean:.3f})")
    
    # 第二阶段：智能再生 - 根据网络需求添加新神经元
    for i, layer in enumerate(layers):
        if isinstance(layer, (LifeLinear, LifeConv2d)):
            # 计算当前活跃神经元数
            if hasattr(layer, 'alive_mask'):
                current_active = layer.alive_mask.sum().item()
            else:
                current_active = layer.out_features if isinstance(layer, LifeLinear) else layer.out_channels
            
            # 计算理想的神经元数量（基于原始大小和增长需求）
            if isinstance(layer, LifeLinear):
                original_size = layer.out_features
            else:
                original_size = layer.out_channels
            
            # 智能增长策略
            growth_factor = 1.0 + per_layer_fraction
            target_size = min(int(original_size * growth_factor), original_size + max_new_total)
            
            # 计算需要添加的神经元数
            num_to_add = max(0, target_size - current_active)
            num_to_add = min(num_to_add, max_new_total - total_births)
            num_to_add = max(num_to_add, min_new) if num_to_add > 0 else 0
            
            if num_to_add > 0 and total_births < max_new_total:
                # 找到下一层
                next_layer = None
                for j in range(i + 1, len(layers)):
                    if isinstance(layers[j], (LifeLinear, LifeConv2d)):
                        next_layer = layers[j]
                        break
                
                # 添加新神经元
                layer_type = get_layer_type_name(layer)
                print(f"🌱 Layer {i} ({layer_type}): 再生 {num_to_add} 个新神经元 (当前活跃: {current_active} -> {current_active + num_to_add})")
                
                # 设置新生神经元的生命值
                if birth_life is not None and hasattr(layer, 'life_init'):
                    original_life_init = layer.life_init
                    layer.life_init = birth_life
                
                add_new_neurons(
                    layer=layer,
                    num_new=num_to_add,
                    next_layer=next_layer,
                    init_strategy=init_strategy
                )
                
                # 恢复原始life_init
                if birth_life is not None and hasattr(layer, 'life_init'):
                    layer.life_init = original_life_init
                
                total_births += num_to_add
                
                # 如果达到总数限制，停止
                if total_births >= max_new_total:
                    break
    
    return total_deaths, total_births


def _perform_regrow_only(
    net: LifeSequential,
    per_layer_fraction: float,
    min_new: int,
    max_new_total: int,
    birth_life: Optional[float] = None,
    init_strategy: str = "targeted"
) -> int:
    """
    只进行再生操作，不进行压缩
    
    参数:
        net: 网络
        per_layer_fraction: 每层再生比例
        min_new: 最小新增数
        max_new_total: 最大总新增数
        birth_life: 新生神经元生命值
        init_strategy: 初始化策略
    
    返回:
        总共添加的神经元数量
    """
    from .neuron_surgery import add_new_neurons
    
    total_added = 0
    layers = net.layers
    
    for i, layer in enumerate(layers):
        if isinstance(layer, (LifeLinear, LifeConv2d)):
            # 计算当前层的神经元数
            if isinstance(layer, LifeLinear):
                current_neurons = layer.out_features
            else:  # LifeConv2d
                current_neurons = layer.out_channels
            
            # 基于比例计算新增数量
            new_by_fraction = max(1, int(current_neurons * per_layer_fraction))
            
            # 应用最小值限制
            num_new = max(min_new, new_by_fraction)
            
            # 检查总数限制
            if total_added + num_new > max_new_total:
                num_new = max(0, max_new_total - total_added)
            
            if num_new > 0:
                # 找到下一层
                next_layer = None
                for j in range(i + 1, len(layers)):
                    if isinstance(layers[j], (LifeLinear, LifeConv2d)):
                        next_layer = layers[j]
                        break
                
                # 添加新神经元
                layer_type = get_layer_type_name(layer)
                print(f"Layer {i} ({layer_type}): 添加 {num_new} 个新神经元 (当前: {current_neurons})")
                
                # 设置新生神经元的生命值
                if birth_life is not None and hasattr(layer, 'life_init'):
                    original_life_init = layer.life_init
                    layer.life_init = birth_life
                
                add_new_neurons(
                    layer=layer,
                    num_new=num_new,
                    next_layer=next_layer,
                    init_strategy=init_strategy
                )
                
                # 恢复原始life_init
                if birth_life is not None and hasattr(layer, 'life_init'):
                    layer.life_init = original_life_init
                
                total_added += num_new
                
                # 如果达到总数限制，停止
                if total_added >= max_new_total:
                    break
    
    return total_added


def _create_regrow_surgery_plan(
    net: LifeSequential,
    per_layer_fraction: float,
    min_new: int,
    max_new_total: int,
    birth_life: Optional[float] = None
) -> Dict[int, tuple]:
    """
    基于再生参数创建手术计划
    
    参数:
        net: 网络
        per_layer_fraction: 每层再生比例
        min_new: 最小新增数
        max_new_total: 最大总新增数
        birth_life: 新生神经元生命值
    
    返回:
        手术计划字典
    """
    surgery_plan = {}
    total_new_added = 0
    
    for i, layer in enumerate(net.layers):
        if isinstance(layer, (LifeLinear, LifeConv2d)):
            # 获取当前层的存活掩码
            if hasattr(layer, 'life') and layer.life is not None:
                # 对于再生操作，我们保留所有当前存活的神经元
                # 使用当前层的alive_mask，不进行额外剪枝
                if hasattr(layer, 'alive_mask'):
                    alive_mask = layer.alive_mask.clone()
                else:
                    # 如果没有alive_mask，默认所有神经元都存活
                    alive_mask = torch.ones_like(layer.life, dtype=torch.bool)
                
                # 计算要添加的新神经元数量
                current_neurons = alive_mask.sum().item()
                
                # 基于比例计算新增数量
                new_by_fraction = max(1, int(current_neurons * per_layer_fraction))
                
                # 应用最小值和最大值限制
                num_new = max(min_new, new_by_fraction)
                
                # 检查总数限制
                if total_new_added + num_new > max_new_total:
                    num_new = max(0, max_new_total - total_new_added)
                
                if num_new > 0:
                    surgery_plan[i] = (alive_mask, num_new)
                    total_new_added += num_new
                    
                    layer_type = get_layer_type_name(layer)
                    print(f"Layer {i} ({layer_type}): 计划添加 {num_new} 个新神经元 (当前: {current_neurons})")
                
                # 如果达到总数限制，停止
                if total_new_added >= max_new_total:
                    break
            else:
                layer_type = get_layer_type_name(layer)
                print(f"Layer {i} ({layer_type}): 跳过，不是生命层或没有生命属性")
    
    print(f"总计划添加神经元数: {total_new_added}")
    return surgery_plan


def _calculate_alive_mask_conservative(layer: nn.Module, death_threshold: float = 0.01) -> torch.Tensor:
    """
    保守地计算存活掩码，主要用于再生而不是剪枝
    
    参数:
        layer: 神经网络层
        death_threshold: 死亡阈值（非常低）
    
    返回:
        存活神经元的布尔掩码
    """
    if hasattr(layer, 'life') and layer.life is not None:
        alive_mask = layer.life > death_threshold
        # 确保至少保留大部分神经元
        if alive_mask.sum() < len(alive_mask) * 0.8:
            # 如果存活率低于80%，选择生命值最高的80%
            k = int(len(alive_mask) * 0.8)
            _, top_k_indices = torch.topk(layer.life, k)
            alive_mask = torch.zeros_like(layer.life, dtype=torch.bool)
            alive_mask[top_k_indices] = True
        
        return alive_mask
    else:
        # 如果没有生命属性，默认所有神经元存活
        if hasattr(layer, 'weight'):
            return torch.ones(layer.weight.shape[0], dtype=torch.bool)
        else:
            return torch.ones(1, dtype=torch.bool)
