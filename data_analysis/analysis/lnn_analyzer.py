"""
LNN特有分析模块

专门分析生命神经网络的特有统计信息：
- 神经元数量变化
- 生命值统计
- 网络压缩率
- 层级分析
"""
import numpy as np
from typing import Dict, List, Any, Optional


def analyze_lnn_stats(log_data: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    分析LNN特有的统计信息
    
    参数:
        log_data: 训练日志数据
    
    返回:
        LNN分析结果字典
    """
    # 提取包含LNN统计的条目
    lnn_entries = [
        entry for entry in log_data 
        if 'lnn_stats' in entry and entry['lnn_stats']
    ]
    
    if not lnn_entries:
        return {}
    
    # 识别所有LNN层
    layer_names = identify_lnn_layers(lnn_entries)
    
    # 分析每一层
    layer_results = {}
    for layer_name in layer_names:
        layer_analysis = analyze_single_layer(lnn_entries, layer_name)
        layer_results.update(layer_analysis)
    
    # 计算整体统计
    overall_results = compute_overall_lnn_stats(layer_results, layer_names)
    
    # 合并结果
    results = {**layer_results, **overall_results}
    
    return results


def identify_lnn_layers(lnn_entries: List[Dict[str, Any]]) -> List[str]:
    """
    识别所有的LNN层名称
    
    参数:
        lnn_entries: 包含LNN统计的日志条目
    
    返回:
        层名称列表
    """
    layer_names = set()
    
    for entry in lnn_entries:
        lnn_stats = entry['lnn_stats']
        for key in lnn_stats.keys():
            if '_out_features' in key:
                layer_name = key.replace('_out_features', '')
                layer_names.add(layer_name)
            elif '_out_channels' in key:
                layer_name = key.replace('_out_channels', '')
                layer_names.add(layer_name)
    
    return sorted(list(layer_names))


def analyze_single_layer(lnn_entries: List[Dict[str, Any]], layer_name: str) -> Dict[str, Any]:
    """
    分析单个LNN层的统计信息
    
    参数:
        lnn_entries: LNN统计条目
        layer_name: 层名称
    
    返回:
        该层的分析结果
    """
    results = {}
    
    # 分析神经元/通道数量变化
    neuron_analysis = analyze_neuron_changes(lnn_entries, layer_name)
    if neuron_analysis:
        results.update(neuron_analysis)
    
    # 分析生命值统计
    life_analysis = analyze_life_statistics(lnn_entries, layer_name)
    if life_analysis:
        results.update(life_analysis)
    
    return results


def analyze_neuron_changes(lnn_entries: List[Dict[str, Any]], layer_name: str) -> Dict[str, Any]:
    """
    分析神经元/通道数量变化
    
    参数:
        lnn_entries: LNN统计条目
        layer_name: 层名称
    
    返回:
        神经元变化分析结果
    """
    results = {}
    
    # 尝试不同的键名（支持Linear和Conv2d层）
    possible_keys = [
        f'{layer_name}_out_features',  # Linear层
        f'{layer_name}_out_channels',  # Conv2d层
    ]
    
    neuron_counts = None
    used_key = None
    
    for key in possible_keys:
        counts = extract_time_series(lnn_entries, key)
        if counts:
            neuron_counts = counts
            used_key = key
            break
    
    if not neuron_counts:
        return results
    
    # 基本统计
    initial_count = neuron_counts[0]
    final_count = neuron_counts[-1]
    min_count = min(neuron_counts)
    max_count = max(neuron_counts)
    
    results.update({
        f'{layer_name}_initial_neurons': initial_count,
        f'{layer_name}_final_neurons': final_count,
        f'{layer_name}_min_neurons': min_count,
        f'{layer_name}_max_neurons': max_count,
        f'{layer_name}_avg_neurons': float(np.mean(neuron_counts)),
        f'{layer_name}_neuron_std': float(np.std(neuron_counts)),
    })
    
    # 压缩率计算
    if initial_count > 0:
        compression_rate = (initial_count - final_count) / initial_count * 100
        results[f'{layer_name}_neuron_reduction_rate'] = compression_rate
        
        # 最大压缩率
        max_compression = (initial_count - min_count) / initial_count * 100
        results[f'{layer_name}_max_compression_rate'] = max_compression
    
    # 变化趋势分析
    if len(neuron_counts) > 1:
        # 计算斜率（线性拟合）
        x = np.arange(len(neuron_counts))
        slope, _ = np.polyfit(x, neuron_counts, 1)
        results[f'{layer_name}_neuron_change_slope'] = float(slope)
        
        # 计算变化的稳定性（方差系数）
        if np.mean(neuron_counts) > 0:
            cv = np.std(neuron_counts) / np.mean(neuron_counts)
            results[f'{layer_name}_neuron_stability'] = float(cv)
    
    return results


def analyze_life_statistics(lnn_entries: List[Dict[str, Any]], layer_name: str) -> Dict[str, Any]:
    """
    分析生命值统计
    
    参数:
        lnn_entries: LNN统计条目
        layer_name: 层名称
    
    返回:
        生命值分析结果
    """
    results = {}
    
    # 生命值均值
    life_means = extract_time_series(lnn_entries, f'{layer_name}_life_mean')
    if life_means:
        results.update({
            f'{layer_name}_avg_life_mean': float(np.mean(life_means)),
            f'{layer_name}_final_life_mean': life_means[-1],
            f'{layer_name}_initial_life_mean': life_means[0],
            f'{layer_name}_min_life_mean': min(life_means),
            f'{layer_name}_max_life_mean': max(life_means),
        })
        
        # 生命值趋势
        if len(life_means) > 1:
            x = np.arange(len(life_means))
            slope, _ = np.polyfit(x, life_means, 1)
            results[f'{layer_name}_life_mean_trend'] = float(slope)
    
    # 生命值标准差
    life_stds = extract_time_series(lnn_entries, f'{layer_name}_life_std')
    if life_stds:
        results.update({
            f'{layer_name}_avg_life_std': float(np.mean(life_stds)),
            f'{layer_name}_final_life_std': life_stds[-1],
            f'{layer_name}_initial_life_std': life_stds[0],
        })
    
    # 活跃神经元比例
    alive_ratios = extract_time_series(lnn_entries, f'{layer_name}_alive_ratio')
    if alive_ratios:
        # 转换为百分比
        alive_ratios_percent = [ratio * 100 for ratio in alive_ratios]
        results.update({
            f'{layer_name}_avg_alive_ratio': float(np.mean(alive_ratios_percent)),
            f'{layer_name}_final_alive_ratio': alive_ratios_percent[-1],
            f'{layer_name}_min_alive_ratio': min(alive_ratios_percent),
        })
    
    return results


def compute_overall_lnn_stats(layer_results: Dict[str, Any], layer_names: List[str]) -> Dict[str, Any]:
    """
    计算整体LNN统计信息
    
    参数:
        layer_results: 各层分析结果
        layer_names: 层名称列表
    
    返回:
        整体统计结果
    """
    results = {}
    
    # 总神经元数统计
    total_initial = sum(
        layer_results.get(f'{layer}_initial_neurons', 0) 
        for layer in layer_names
    )
    total_final = sum(
        layer_results.get(f'{layer}_final_neurons', 0) 
        for layer in layer_names
    )
    
    if total_initial > 0:
        results.update({
            'total_initial_neurons': total_initial,
            'total_final_neurons': total_final,
            'overall_compression_rate': (total_initial - total_final) / total_initial * 100,
            'lnn_layers_analyzed': len(layer_names),
        })
    
    # 平均生命值统计
    life_means = [
        layer_results.get(f'{layer}_avg_life_mean', 0) 
        for layer in layer_names
        if f'{layer}_avg_life_mean' in layer_results
    ]
    
    if life_means:
        results.update({
            'overall_avg_life_mean': float(np.mean(life_means)),
            'overall_min_life_mean': min(life_means),
            'overall_max_life_mean': max(life_means),
        })
    
    # 整体活跃比例
    alive_ratios = [
        layer_results.get(f'{layer}_final_alive_ratio', 100) 
        for layer in layer_names
        if f'{layer}_final_alive_ratio' in layer_results
    ]
    
    if alive_ratios:
        results['overall_avg_alive_ratio'] = float(np.mean(alive_ratios))
    
    return results


def extract_time_series(lnn_entries: List[Dict[str, Any]], key: str) -> List[float]:
    """
    从LNN统计中提取时间序列数据
    
    参数:
        lnn_entries: LNN统计条目
        key: 要提取的键名
    
    返回:
        时间序列数据列表
    """
    values = []
    for entry in lnn_entries:
        lnn_stats = entry['lnn_stats']
        if key in lnn_stats and lnn_stats[key] is not None:
            try:
                values.append(float(lnn_stats[key]))
            except (ValueError, TypeError):
                continue
    return values


def get_lnn_summary(results: Dict[str, Any]) -> Dict[str, str]:
    """
    生成LNN分析摘要
    
    参数:
        results: LNN分析结果
    
    返回:
        格式化的摘要信息
    """
    summary = {}
    
    # 整体压缩信息
    if 'overall_compression_rate' in results:
        compression = results['overall_compression_rate']
        summary['网络压缩'] = f"整体压缩率: {compression:.1f}%"
    
    if 'total_initial_neurons' in results and 'total_final_neurons' in results:
        initial = results['total_initial_neurons']
        final = results['total_final_neurons']
        summary['神经元变化'] = f"{initial} → {final} ({final-initial:+d})"
    
    # 生命值信息
    if 'overall_avg_life_mean' in results:
        life_mean = results['overall_avg_life_mean']
        summary['平均生命值'] = f"{life_mean:.2f}"
    
    # 活跃比例
    if 'overall_avg_alive_ratio' in results:
        alive_ratio = results['overall_avg_alive_ratio']
        summary['平均活跃率'] = f"{alive_ratio:.1f}%"
    
    return summary
