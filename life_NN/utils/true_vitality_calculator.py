"""
真实网络活力计算器

实现科学的活力计算方法，考虑神经元生命值的质量而不仅仅是数量。

Author: Life Neural Network Team
Date: 2025-10-09
"""

from typing import Dict, Any, Tuple, Optional
import torch
import torch.nn as nn


def compute_true_vitality(net: nn.Module) -> Dict[str, Any]:
    """
    计算网络的真实活力指标
    
    真实活力 = Σ(存活神经元生命值) / (存活数量 × 最大生命值)
    
    这个指标考虑了神经元的质量，而不仅仅是数量。例如：
    - 100个生命值接近阈值的神经元：低活力
    - 50个生命值很高的神经元：高活力
    
    Args:
        net: 神经网络模型
    
    Returns:
        包含以下指标的字典：
        - survival_rate: 存活率（传统计算）
        - true_vitality: 真实活力（加权计算）
        - alive_neurons: 存活神经元数量
        - total_params: 分配的参数数量
        - avg_life_value: 平均生命值
        - health_score: 健康评分（0-100）
        - dying_neurons: 濒死神经元数量（生命值接近阈值）
        - healthy_neurons: 健康神经元数量（生命值远高于阈值）
    """
    
    total_params = 0          # 分配的参数空间（包括死神经元）
    alive_neurons = 0         # 存活神经元数量
    total_life_sum = 0.0      # 所有存活神经元的生命值总和
    max_life_capacity = 0.0   # 理论最大生命值总和
    dying_neurons = 0         # 濒死神经元（life < threshold * 1.5）
    healthy_neurons = 0       # 健康神经元（life > threshold * 2.0）
    
    layers_processed = 0
    
    # 遍历所有层
    for name, module in net.named_modules():
        # LifeLinear层
        if hasattr(module, 'out_features') and hasattr(module, 'life_values'):
            total_params += module.out_features
            
            life = module.life_values
            threshold = module.death_threshold
            max_life = getattr(module, 'life_max', 10.0)  # 默认最大生命值
            
            # 计算存活神经元
            alive_mask = life > threshold
            alive_count = alive_mask.sum().item()
            alive_neurons += alive_count
            
            if alive_count > 0:
                # 只计算存活神经元的生命值
                alive_life = life[alive_mask]
                total_life_sum += alive_life.sum().item()
                max_life_capacity += alive_count * max_life
                
                # 统计健康状况
                dying_mask = (life > threshold) & (life < threshold * 1.5)
                dying_neurons += dying_mask.sum().item()
                
                healthy_mask = life > threshold * 2.0
                healthy_neurons += healthy_mask.sum().item()
            
            layers_processed += 1
        
        # LifeConv2d层
        elif hasattr(module, 'out_channels') and hasattr(module, 'life_values'):
            total_params += module.out_channels
            
            life = module.life_values
            threshold = module.death_threshold
            max_life = getattr(module, 'life_max', 10.0)
            
            alive_mask = life > threshold
            alive_count = alive_mask.sum().item()
            alive_neurons += alive_count
            
            if alive_count > 0:
                alive_life = life[alive_mask]
                total_life_sum += alive_life.sum().item()
                max_life_capacity += alive_count * max_life
                
                dying_mask = (life > threshold) & (life < threshold * 1.5)
                dying_neurons += dying_mask.sum().item()
                
                healthy_mask = life > threshold * 2.0
                healthy_neurons += healthy_mask.sum().item()
            
            layers_processed += 1
    
    # 计算指标
    survival_rate = alive_neurons / total_params if total_params > 0 else 0.0
    true_vitality = total_life_sum / max_life_capacity if max_life_capacity > 0 else 0.0
    avg_life_value = total_life_sum / alive_neurons if alive_neurons > 0 else 0.0
    
    # 健康评分（0-100）
    # 综合考虑存活率和真实活力
    health_score = (survival_rate * 0.4 + true_vitality * 0.6) * 100
    
    return {
        'survival_rate': survival_rate,
        'true_vitality': true_vitality,
        'alive_neurons': alive_neurons,
        'total_params': total_params,
        'avg_life_value': avg_life_value,
        'health_score': health_score,
        'dying_neurons': dying_neurons,
        'healthy_neurons': healthy_neurons,
        'layers_processed': layers_processed,
    }


def format_vitality_report(metrics: Dict[str, Any], 
                          death_count: int = 0, 
                          birth_count: int = 0) -> str:
    """
    格式化活力报告输出
    
    Args:
        metrics: compute_true_vitality返回的指标字典
        death_count: 本次手术死亡的神经元数量
        birth_count: 本次手术再生的神经元数量
    
    Returns:
        格式化的报告字符串
    """
    
    lines = []
    
    # 基本信息
    alive = metrics['alive_neurons']
    total = metrics['total_params']
    survival = metrics['survival_rate']
    vitality = metrics['true_vitality']
    avg_life = metrics['avg_life_value']
    health = metrics['health_score']
    
    lines.append(f"    [真实活力] 神经元存活: {alive}/{total} (存活率: {survival:.1%})")
    lines.append(f"    [真实活力] 生命质量: {vitality:.1%} (平均生命值: {avg_life:.3f})")
    lines.append(f"    [真实活力] 健康评分: {health:.1f}/100")
    
    # 健康状态详情
    healthy = metrics['healthy_neurons']
    dying = metrics['dying_neurons']
    
    if healthy > 0 or dying > 0:
        lines.append(f"    [健康分布] 健康: {healthy} | 濒死: {dying} | 其他: {alive - healthy - dying}")
    
    # 健康等级
    if health >= 80:
        status = "优秀"
        icon = "[OK]"
    elif health >= 60:
        status = "良好"
        icon = "[GOOD]"
    elif health >= 40:
        status = "需要关注"
        icon = "[WARNING]"
    else:
        status = "危险"
        icon = "[DANGER]"
    
    lines.append(f"    [健康等级] {icon} {status}")
    
    # 如果有濒死神经元，添加警告
    if dying > 0 and dying / alive > 0.2:  # 超过20%濒死
        lines.append(f"    [WARNING] {dying}个神经元濒临死亡，建议增加学习率或调整参数")
    
    return "\n".join(lines)


def get_layer_vitality_stats(net: nn.Module) -> Dict[str, Dict[str, Any]]:
    """
    获取每一层的详细活力统计
    
    Args:
        net: 神经网络模型
    
    Returns:
        字典，key为层名称，value为该层的活力指标
    """
    
    layer_stats = {}
    
    for name, module in net.named_modules():
        if hasattr(module, 'life_values'):
            life = module.life_values
            threshold = module.death_threshold
            max_life = getattr(module, 'life_max', 10.0)
            
            # 获取参数数量
            if hasattr(module, 'out_features'):
                total = module.out_features
            elif hasattr(module, 'out_channels'):
                total = module.out_channels
            else:
                continue
            
            alive_mask = life > threshold
            alive_count = alive_mask.sum().item()
            
            if alive_count > 0:
                alive_life = life[alive_mask]
                avg_life = alive_life.mean().item()
                max_life_sum = alive_count * max_life
                layer_vitality = alive_life.sum().item() / max_life_sum
            else:
                avg_life = 0.0
                layer_vitality = 0.0
            
            layer_stats[name] = {
                'total': total,
                'alive': alive_count,
                'survival_rate': alive_count / total if total > 0 else 0,
                'true_vitality': layer_vitality,
                'avg_life': avg_life,
            }
    
    return layer_stats


# 便捷函数：直接打印活力报告
def print_vitality_report(net: nn.Module, 
                         death_count: int = 0, 
                         birth_count: int = 0,
                         show_layer_details: bool = False):
    """
    直接打印网络活力报告
    
    Args:
        net: 神经网络模型
        death_count: 本次手术死亡的神经元数量
        birth_count: 本次手术再生的神经元数量
        show_layer_details: 是否显示每层的详细信息
    """
    
    metrics = compute_true_vitality(net)
    report = format_vitality_report(metrics, death_count, birth_count)
    print(report)
    
    if show_layer_details:
        layer_stats = get_layer_vitality_stats(net)
        if layer_stats:
            print("\n    [分层统计]")
            for layer_name, stats in layer_stats.items():
                print(f"      {layer_name}:")
                print(f"        存活: {stats['alive']}/{stats['total']} ({stats['survival_rate']:.1%})")
                print(f"        活力: {stats['true_vitality']:.1%} (平均生命: {stats['avg_life']:.3f})")

