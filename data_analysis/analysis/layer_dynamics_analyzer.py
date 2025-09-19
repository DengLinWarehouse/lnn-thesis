"""
层级动态变化分析模块

专门分析生命神经网络2.0的层级动态变化统计信息：
- 网络深度变化分析
- 层级生死统计
- 安全机制效果评估
- 结构变化事件分析
- 性能影响评估

作者：DengLinWarehouse
"""
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
import pandas as pd


def analyze_layer_dynamics(log_data: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    分析层级动态变化统计信息
    
    参数:
        log_data: 训练日志数据
    
    返回:
        层级动态变化分析结果字典
    """
    # 提取包含层级动态变化统计的条目
    dynamics_entries = [
        entry for entry in log_data 
        if 'layer_dynamics' in entry and entry['layer_dynamics'].get('enabled', False)
    ]
    
    if not dynamics_entries:
        return {
            'enabled': False,
            'reason': 'no_layer_dynamics_data',
            'total_entries': len(log_data)
        }
    
    # 基础统计
    basic_stats = analyze_basic_dynamics_stats(dynamics_entries)
    
    # 网络深度变化分析
    depth_analysis = analyze_network_depth_changes(dynamics_entries)
    
    # 结构变化事件分析
    structure_events = analyze_structure_change_events(dynamics_entries)
    
    # 安全机制效果分析
    safety_analysis = analyze_safety_mechanisms(dynamics_entries)
    
    # 层级生命状态分析
    layer_life_analysis = analyze_layer_life_status(dynamics_entries)
    
    # 性能影响分析
    performance_impact = analyze_performance_impact(dynamics_entries)
    
    return {
        'enabled': True,
        'total_entries': len(dynamics_entries),
        'coverage_ratio': len(dynamics_entries) / len(log_data),
        'basic_stats': basic_stats,
        'depth_analysis': depth_analysis,
        'structure_events': structure_events,
        'safety_analysis': safety_analysis,
        'layer_life_analysis': layer_life_analysis,
        'performance_impact': performance_impact
    }


def analyze_basic_dynamics_stats(entries: List[Dict[str, Any]]) -> Dict[str, Any]:
    """分析基础的层级动态变化统计"""
    if not entries:
        return {}
    
    # 提取基础统计字段
    safety_modes = [entry['layer_dynamics'].get('safety_mode', 'unknown') for entry in entries]
    network_depths = [entry['layer_dynamics'].get('network_depth', 0) for entry in entries]
    life_layers_counts = [entry['layer_dynamics'].get('life_layers_count', 0) for entry in entries]
    structure_changes = [entry['layer_dynamics'].get('structure_changes', 0) for entry in entries]
    successful_ops = [entry['layer_dynamics'].get('successful_operations', 0) for entry in entries]
    failed_ops = [entry['layer_dynamics'].get('failed_operations', 0) for entry in entries]
    rollbacks = [entry['layer_dynamics'].get('rollbacks', 0) for entry in entries]
    
    return {
        'safety_mode': max(set(safety_modes), key=safety_modes.count) if safety_modes else 'unknown',
        'network_depth': {
            'initial': network_depths[0] if network_depths else 0,
            'final': network_depths[-1] if network_depths else 0,
            'min': min(network_depths) if network_depths else 0,
            'max': max(network_depths) if network_depths else 0,
            'mean': np.mean(network_depths) if network_depths else 0,
            'std': np.std(network_depths) if network_depths else 0
        },
        'life_layers_count': {
            'initial': life_layers_counts[0] if life_layers_counts else 0,
            'final': life_layers_counts[-1] if life_layers_counts else 0,
            'mean': np.mean(life_layers_counts) if life_layers_counts else 0
        },
        'operations_summary': {
            'total_structure_changes': max(structure_changes) if structure_changes else 0,
            'total_successful_operations': max(successful_ops) if successful_ops else 0,
            'total_failed_operations': max(failed_ops) if failed_ops else 0,
            'total_rollbacks': max(rollbacks) if rollbacks else 0,
            'success_rate': (max(successful_ops) / (max(successful_ops) + max(failed_ops))) if (max(successful_ops) + max(failed_ops)) > 0 else 1.0
        }
    }


def analyze_network_depth_changes(entries: List[Dict[str, Any]]) -> Dict[str, Any]:
    """分析网络深度变化"""
    if not entries:
        return {}
    
    depths = []
    steps = []
    
    for entry in entries:
        if 'global_step' in entry and 'layer_dynamics' in entry:
            steps.append(entry['global_step'])
            depths.append(entry['layer_dynamics'].get('network_depth', 0))
    
    if not depths:
        return {}
    
    # 检测深度变化事件
    depth_changes = []
    for i in range(1, len(depths)):
        if depths[i] != depths[i-1]:
            depth_changes.append({
                'step': steps[i],
                'from_depth': depths[i-1],
                'to_depth': depths[i],
                'change': depths[i] - depths[i-1],
                'change_type': 'growth' if depths[i] > depths[i-1] else 'death'
            })
    
    return {
        'depth_timeline': list(zip(steps, depths)),
        'depth_changes': depth_changes,
        'total_changes': len(depth_changes),
        'growth_events': len([c for c in depth_changes if c['change'] > 0]),
        'death_events': len([c for c in depth_changes if c['change'] < 0]),
        'max_depth_change': max([abs(c['change']) for c in depth_changes]) if depth_changes else 0,
        'depth_stability': 1.0 - (len(depth_changes) / len(depths)) if depths else 0.0
    }


def analyze_structure_change_events(entries: List[Dict[str, Any]]) -> Dict[str, Any]:
    """分析结构变化事件"""
    if not entries:
        return {}
    
    events = []
    
    for entry in entries:
        dynamics = entry.get('layer_dynamics', {})
        step = entry.get('global_step', 0)
        
        # 检测结构变化
        structure_changes = dynamics.get('structure_changes', 0)
        if structure_changes > 0:
            events.append({
                'step': step,
                'structure_changes': structure_changes,
                'successful_operations': dynamics.get('successful_operations', 0),
                'failed_operations': dynamics.get('failed_operations', 0),
                'rollbacks': dynamics.get('rollbacks', 0)
            })
    
    # 分析事件频率
    if events:
        event_intervals = []
        for i in range(1, len(events)):
            interval = events[i]['step'] - events[i-1]['step']
            event_intervals.append(interval)
    else:
        event_intervals = []
    
    return {
        'total_events': len(events),
        'event_timeline': events,
        'event_frequency': len(events) / entries[-1].get('global_step', 1) if entries else 0,
        'average_interval': np.mean(event_intervals) if event_intervals else 0,
        'event_clustering': analyze_event_clustering(events) if events else {}
    }


def analyze_safety_mechanisms(entries: List[Dict[str, Any]]) -> Dict[str, Any]:
    """分析安全机制效果"""
    if not entries:
        return {}
    
    safety_stats = []
    
    for entry in entries:
        dynamics = entry.get('layer_dynamics', {})
        
        safety_info = {
            'step': entry.get('global_step', 0),
            'safety_enabled': dynamics.get('safety_enabled', False),
            'emergency_active': dynamics.get('emergency_active', False),
            'performance_degradation': dynamics.get('performance_degradation', False),
            'stability_score': dynamics.get('stability_score', 1.0),
            'consecutive_degradations': dynamics.get('consecutive_degradations', 0),
            'rollbacks': dynamics.get('rollbacks', 0)
        }
        safety_stats.append(safety_info)
    
    # 计算安全机制统计
    emergency_activations = sum(1 for s in safety_stats if s['emergency_active'])
    performance_degradations = sum(1 for s in safety_stats if s['performance_degradation'])
    stability_scores = [s['stability_score'] for s in safety_stats if s['stability_score'] > 0]
    
    return {
        'safety_enabled_ratio': sum(1 for s in safety_stats if s['safety_enabled']) / len(safety_stats),
        'emergency_activation_rate': emergency_activations / len(safety_stats),
        'performance_degradation_rate': performance_degradations / len(safety_stats),
        'stability_score_stats': {
            'mean': np.mean(stability_scores) if stability_scores else 0,
            'min': min(stability_scores) if stability_scores else 0,
            'max': max(stability_scores) if stability_scores else 0,
            'std': np.std(stability_scores) if stability_scores else 0
        },
        'total_rollbacks': max([s['rollbacks'] for s in safety_stats]) if safety_stats else 0,
        'safety_effectiveness': calculate_safety_effectiveness(safety_stats)
    }


def analyze_layer_life_status(entries: List[Dict[str, Any]]) -> Dict[str, Any]:
    """分析层级生命状态"""
    if not entries:
        return {}
    
    # 提取层级生命值数据
    layer_life_timeline = []
    dying_layers_timeline = []
    
    for entry in entries:
        dynamics = entry.get('layer_dynamics', {})
        step = entry.get('global_step', 0)
        
        # 层级生命值
        layer_life_values = dynamics.get('layer_life_values', {})
        if layer_life_values:
            layer_life_timeline.append({
                'step': step,
                'layer_life_values': layer_life_values
            })
        
        # 渐进式死亡状态
        dying_layers_count = dynamics.get('dying_layers_count', 0)
        dying_layers_progress = dynamics.get('dying_layers_progress', {})
        
        if dying_layers_count > 0:
            dying_layers_timeline.append({
                'step': step,
                'dying_count': dying_layers_count,
                'dying_progress': dying_layers_progress
            })
    
    return {
        'layer_life_timeline': layer_life_timeline,
        'dying_layers_timeline': dying_layers_timeline,
        'life_value_analysis': analyze_life_values(layer_life_timeline),
        'dying_process_analysis': analyze_dying_process(dying_layers_timeline)
    }


def analyze_performance_impact(entries: List[Dict[str, Any]]) -> Dict[str, Any]:
    """分析层级动态变化对性能的影响"""
    if not entries:
        return {}
    
    # 提取性能和结构变化数据
    performance_data = []
    
    for entry in entries:
        dynamics = entry.get('layer_dynamics', {})
        
        perf_point = {
            'step': entry.get('global_step', 0),
            'loss': entry.get('loss', 0),
            'accuracy': entry.get('val_top1', 0),
            'structure_changes': dynamics.get('structure_changes', 0),
            'network_depth': dynamics.get('network_depth', 0),
            'stability_score': dynamics.get('stability_score', 1.0)
        }
        performance_data.append(perf_point)
    
    # 分析结构变化前后的性能变化
    structure_change_impacts = []
    
    for i in range(1, len(performance_data)):
        curr = performance_data[i]
        prev = performance_data[i-1]
        
        if curr['structure_changes'] > prev['structure_changes']:
            # 发生了结构变化
            impact = {
                'step': curr['step'],
                'loss_change': curr['loss'] - prev['loss'],
                'accuracy_change': curr['accuracy'] - prev['accuracy'],
                'depth_change': curr['network_depth'] - prev['network_depth'],
                'stability_change': curr['stability_score'] - prev['stability_score']
            }
            structure_change_impacts.append(impact)
    
    return {
        'performance_timeline': performance_data,
        'structure_change_impacts': structure_change_impacts,
        'correlation_analysis': calculate_performance_correlations(performance_data),
        'impact_summary': summarize_performance_impacts(structure_change_impacts)
    }


# 辅助函数
def analyze_event_clustering(events: List[Dict[str, Any]]) -> Dict[str, Any]:
    """分析事件聚类情况"""
    if len(events) < 2:
        return {}
    
    intervals = []
    for i in range(1, len(events)):
        interval = events[i]['step'] - events[i-1]['step']
        intervals.append(interval)
    
    # 简单的聚类分析
    mean_interval = np.mean(intervals)
    short_intervals = [i for i in intervals if i < mean_interval * 0.5]
    
    return {
        'clustering_tendency': len(short_intervals) / len(intervals),
        'mean_interval': mean_interval,
        'min_interval': min(intervals),
        'max_interval': max(intervals)
    }


def calculate_safety_effectiveness(safety_stats: List[Dict[str, Any]]) -> float:
    """计算安全机制有效性"""
    if not safety_stats:
        return 0.0
    
    # 简单的有效性评分：基于稳定性分数和紧急激活频率
    avg_stability = np.mean([s['stability_score'] for s in safety_stats])
    emergency_rate = sum(1 for s in safety_stats if s['emergency_active']) / len(safety_stats)
    
    # 高稳定性、低紧急激活率表示高有效性
    effectiveness = avg_stability * (1.0 - emergency_rate)
    return min(1.0, max(0.0, effectiveness))


def analyze_life_values(timeline: List[Dict[str, Any]]) -> Dict[str, Any]:
    """分析层级生命值变化"""
    if not timeline:
        return {}
    
    # 提取所有层的生命值变化
    all_layers = set()
    for entry in timeline:
        all_layers.update(entry['layer_life_values'].keys())
    
    layer_life_trends = {}
    for layer in all_layers:
        values = []
        steps = []
        for entry in timeline:
            if layer in entry['layer_life_values']:
                values.append(entry['layer_life_values'][layer])
                steps.append(entry['step'])
        
        if values:
            layer_life_trends[layer] = {
                'initial_value': values[0],
                'final_value': values[-1],
                'min_value': min(values),
                'max_value': max(values),
                'mean_value': np.mean(values),
                'trend': 'increasing' if values[-1] > values[0] else 'decreasing' if values[-1] < values[0] else 'stable'
            }
    
    return {
        'tracked_layers': list(all_layers),
        'layer_trends': layer_life_trends,
        'overall_health': calculate_overall_layer_health(layer_life_trends)
    }


def analyze_dying_process(timeline: List[Dict[str, Any]]) -> Dict[str, Any]:
    """分析渐进式死亡过程"""
    if not timeline:
        return {}
    
    dying_events = []
    for entry in timeline:
        if entry['dying_count'] > 0:
            dying_events.append(entry)
    
    return {
        'total_dying_events': len(dying_events),
        'max_simultaneous_dying': max([e['dying_count'] for e in dying_events]) if dying_events else 0,
        'dying_duration_analysis': analyze_dying_duration(dying_events)
    }


def calculate_performance_correlations(data: List[Dict[str, Any]]) -> Dict[str, float]:
    """计算性能指标与结构变化的相关性"""
    if len(data) < 2:
        return {}
    
    # 提取数据序列
    losses = [d['loss'] for d in data]
    accuracies = [d['accuracy'] for d in data]
    depths = [d['network_depth'] for d in data]
    stability_scores = [d['stability_score'] for d in data]
    
    correlations = {}
    
    try:
        # 计算相关系数
        correlations['loss_vs_depth'] = np.corrcoef(losses, depths)[0, 1] if len(set(depths)) > 1 else 0.0
        correlations['accuracy_vs_depth'] = np.corrcoef(accuracies, depths)[0, 1] if len(set(depths)) > 1 else 0.0
        correlations['loss_vs_stability'] = np.corrcoef(losses, stability_scores)[0, 1] if len(set(stability_scores)) > 1 else 0.0
        correlations['accuracy_vs_stability'] = np.corrcoef(accuracies, stability_scores)[0, 1] if len(set(stability_scores)) > 1 else 0.0
    except:
        # 处理数值异常
        correlations = {k: 0.0 for k in ['loss_vs_depth', 'accuracy_vs_depth', 'loss_vs_stability', 'accuracy_vs_stability']}
    
    return correlations


def summarize_performance_impacts(impacts: List[Dict[str, Any]]) -> Dict[str, Any]:
    """总结性能影响"""
    if not impacts:
        return {}
    
    loss_changes = [i['loss_change'] for i in impacts]
    accuracy_changes = [i['accuracy_change'] for i in impacts]
    
    return {
        'total_structure_changes': len(impacts),
        'average_loss_impact': np.mean(loss_changes),
        'average_accuracy_impact': np.mean(accuracy_changes),
        'positive_accuracy_changes': sum(1 for a in accuracy_changes if a > 0),
        'negative_accuracy_changes': sum(1 for a in accuracy_changes if a < 0),
        'overall_impact_assessment': 'positive' if np.mean(accuracy_changes) > 0 else 'negative' if np.mean(accuracy_changes) < 0 else 'neutral'
    }


def calculate_overall_layer_health(layer_trends: Dict[str, Dict[str, Any]]) -> float:
    """计算整体层级健康度"""
    if not layer_trends:
        return 0.0
    
    health_scores = []
    for layer, trend in layer_trends.items():
        # 基于平均生命值和趋势计算健康分数
        base_score = min(1.0, trend['mean_value'])
        trend_bonus = 0.1 if trend['trend'] == 'increasing' else -0.1 if trend['trend'] == 'decreasing' else 0.0
        health_score = max(0.0, min(1.0, base_score + trend_bonus))
        health_scores.append(health_score)
    
    return np.mean(health_scores) if health_scores else 0.0


def analyze_dying_duration(dying_events: List[Dict[str, Any]]) -> Dict[str, Any]:
    """分析死亡持续时间"""
    if not dying_events:
        return {}
    
    # 简化分析：计算死亡事件的持续时间
    durations = []
    current_dying = None
    
    for event in dying_events:
        if current_dying is None:
            current_dying = event['step']
        elif event['dying_count'] == 0:
            if current_dying is not None:
                duration = event['step'] - current_dying
                durations.append(duration)
                current_dying = None
    
    return {
        'average_dying_duration': np.mean(durations) if durations else 0,
        'max_dying_duration': max(durations) if durations else 0,
        'total_dying_periods': len(durations)
    }
