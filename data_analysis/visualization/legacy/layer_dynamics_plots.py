"""
层级动态变化可视化模块

生成层级动态变化的专门可视化图表：
- 网络深度变化时间线
- 结构变化事件图
- 安全机制状态图
- 层级生命值热图
- 性能影响分析图

作者：DengLinWarehouse
"""
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from typing import List, Dict, Any, Optional
from pathlib import Path
from ..output_manager import save_analysis_plot
import pandas as pd

# 设置matplotlib配置文件，使其支持中文显示
plt.rcParams['font.sans-serif'] = ['SimHei']  # 指定默认字体为黑体
plt.rcParams['axes.unicode_minus'] = False  # 正确显示负号


def plot_layer_dynamics_overview(dynamics_analysis: Dict[str, Any], save_path: Optional[Path] = None) -> None:
    """
    绘制层级动态变化概览图
    
    参数:
        dynamics_analysis: 层级动态变化分析结果
        save_path: 保存路径
    """
    if not dynamics_analysis.get('enabled', False):
        print("层级动态变化未启用，跳过可视化")
        return
    
    # 创建子图布局
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    fig.suptitle('生命神经网络层级动态变化概览', fontsize=16, fontweight='bold')
    
    # 1. 网络深度变化
    plot_network_depth_changes(dynamics_analysis.get('depth_analysis', {}), axes[0, 0])
    
    # 2. 结构变化事件
    plot_structure_change_events(dynamics_analysis.get('structure_events', {}), axes[0, 1])
    
    # 3. 安全机制状态
    plot_safety_mechanisms_status(dynamics_analysis.get('safety_analysis', {}), axes[0, 2])
    
    # 4. 操作成功率
    plot_operations_success_rate(dynamics_analysis.get('basic_stats', {}), axes[1, 0])
    
    # 5. 性能影响分析
    plot_performance_impact_summary(dynamics_analysis.get('performance_impact', {}), axes[1, 1])
    
    # 6. 层级健康状况
    plot_layer_health_overview(dynamics_analysis.get('layer_life_analysis', {}), axes[1, 2])
    
    plt.tight_layout()
    
    if save_path:
        # 使用输出管理器保存图表
        from ..output_manager import get_output_manager
        manager = get_output_manager()
        actual_path = manager.save_plot(plt.gcf(), 'log_analysis', 'plot', task='unknown')
        print(f"图表已保存到: {actual_path}")
    
    plt.show()


def plot_network_depth_changes(depth_analysis: Dict[str, Any], ax: plt.Axes) -> None:
    """绘制网络深度变化图"""
    if not depth_analysis or 'depth_timeline' not in depth_analysis:
        ax.text(0.5, 0.5, '无网络深度数据', ha='center', va='center', transform=ax.transAxes)
        ax.set_title('网络深度变化')
        return
    
    timeline = depth_analysis['depth_timeline']
    if not timeline:
        ax.text(0.5, 0.5, '无深度变化数据', ha='center', va='center', transform=ax.transAxes)
        ax.set_title('网络深度变化')
        return
    
    steps, depths = zip(*timeline)
    
    # 绘制深度变化曲线
    ax.plot(steps, depths, 'b-', linewidth=2, label='网络深度')
    ax.fill_between(steps, depths, alpha=0.3)
    
    # 标记深度变化事件
    depth_changes = depth_analysis.get('depth_changes', [])
    for change in depth_changes:
        color = 'green' if change['change'] > 0 else 'red'
        marker = '↑' if change['change'] > 0 else '↓'
        ax.scatter(change['step'], change['to_depth'], color=color, s=100, marker='o')
        ax.annotate(f"{marker}{abs(change['change'])}", 
                   (change['step'], change['to_depth']), 
                   xytext=(5, 5), textcoords='offset points', fontsize=8)
    
    ax.set_xlabel('训练步数')
    ax.set_ylabel('网络深度')
    ax.set_title(f'网络深度变化 (变化次数: {depth_analysis.get("total_changes", 0)})')
    ax.grid(True, alpha=0.3)
    ax.legend()


def plot_structure_change_events(structure_events: Dict[str, Any], ax: plt.Axes) -> None:
    """绘制结构变化事件图"""
    if not structure_events or 'event_timeline' not in structure_events:
        ax.text(0.5, 0.5, '无结构变化事件', ha='center', va='center', transform=ax.transAxes)
        ax.set_title('结构变化事件')
        return
    
    events = structure_events['event_timeline']
    if not events:
        ax.text(0.5, 0.5, '无结构变化事件', ha='center', va='center', transform=ax.transAxes)
        ax.set_title('结构变化事件')
        return
    
    steps = [e['step'] for e in events]
    successful = [e['successful_operations'] for e in events]
    failed = [e['failed_operations'] for e in events]
    rollbacks = [e['rollbacks'] for e in events]
    
    # 堆叠柱状图
    width = 0.8
    ax.bar(steps, successful, width, label='成功操作', color='green', alpha=0.7)
    ax.bar(steps, failed, width, bottom=successful, label='失败操作', color='red', alpha=0.7)
    ax.bar(steps, rollbacks, width, bottom=np.array(successful) + np.array(failed), 
           label='回滚操作', color='orange', alpha=0.7)
    
    ax.set_xlabel('训练步数')
    ax.set_ylabel('操作次数')
    ax.set_title(f'结构变化事件 (总计: {structure_events.get("total_events", 0)})')
    ax.legend()
    ax.grid(True, alpha=0.3)


def plot_safety_mechanisms_status(safety_analysis: Dict[str, Any], ax: plt.Axes) -> None:
    """绘制安全机制状态图"""
    if not safety_analysis:
        ax.text(0.5, 0.5, '无安全机制数据', ha='center', va='center', transform=ax.transAxes)
        ax.set_title('安全机制状态')
        return
    
    # 创建安全机制状态饼图
    labels = []
    sizes = []
    colors = []
    
    # 安全启用率
    safety_enabled_ratio = safety_analysis.get('safety_enabled_ratio', 0)
    if safety_enabled_ratio > 0:
        labels.append(f'安全启用 ({safety_enabled_ratio:.1%})')
        sizes.append(safety_enabled_ratio)
        colors.append('green')
    
    # 紧急激活率
    emergency_rate = safety_analysis.get('emergency_activation_rate', 0)
    if emergency_rate > 0:
        labels.append(f'紧急激活 ({emergency_rate:.1%})')
        sizes.append(emergency_rate)
        colors.append('red')
    
    # 性能退化率
    degradation_rate = safety_analysis.get('performance_degradation_rate', 0)
    if degradation_rate > 0:
        labels.append(f'性能退化 ({degradation_rate:.1%})')
        sizes.append(degradation_rate)
        colors.append('orange')
    
    # 正常状态
    normal_rate = 1.0 - emergency_rate - degradation_rate
    if normal_rate > 0:
        labels.append(f'正常状态 ({normal_rate:.1%})')
        sizes.append(normal_rate)
        colors.append('lightblue')
    
    if sizes:
        ax.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
    else:
        ax.text(0.5, 0.5, '无安全状态数据', ha='center', va='center', transform=ax.transAxes)
    
    effectiveness = safety_analysis.get('safety_effectiveness', 0)
    ax.set_title(f'安全机制状态 (有效性: {effectiveness:.2f})')


def plot_operations_success_rate(basic_stats: Dict[str, Any], ax: plt.Axes) -> None:
    """绘制操作成功率图"""
    if not basic_stats or 'operations_summary' not in basic_stats:
        ax.text(0.5, 0.5, '无操作统计数据', ha='center', va='center', transform=ax.transAxes)
        ax.set_title('操作成功率')
        return
    
    ops_summary = basic_stats['operations_summary']
    
    categories = ['结构变化', '成功操作', '失败操作', '回滚操作']
    values = [
        ops_summary.get('total_structure_changes', 0),
        ops_summary.get('total_successful_operations', 0),
        ops_summary.get('total_failed_operations', 0),
        ops_summary.get('total_rollbacks', 0)
    ]
    colors = ['blue', 'green', 'red', 'orange']
    
    bars = ax.bar(categories, values, color=colors, alpha=0.7)
    
    # 添加数值标签
    for bar, value in zip(bars, values):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                f'{int(value)}', ha='center', va='bottom')
    
    success_rate = ops_summary.get('success_rate', 0)
    ax.set_ylabel('操作次数')
    ax.set_title(f'操作统计 (成功率: {success_rate:.1%})')
    ax.grid(True, alpha=0.3)
    
    # 旋转x轴标签
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right')


def plot_performance_impact_summary(performance_impact: Dict[str, Any], ax: plt.Axes) -> None:
    """绘制性能影响总结图"""
    if not performance_impact or 'impact_summary' not in performance_impact:
        ax.text(0.5, 0.5, '无性能影响数据', ha='center', va='center', transform=ax.transAxes)
        ax.set_title('性能影响分析')
        return
    
    impact_summary = performance_impact['impact_summary']
    
    # 绘制准确率变化影响
    positive_changes = impact_summary.get('positive_accuracy_changes', 0)
    negative_changes = impact_summary.get('negative_accuracy_changes', 0)
    
    categories = ['正面影响', '负面影响']
    values = [positive_changes, negative_changes]
    colors = ['green', 'red']
    
    bars = ax.bar(categories, values, color=colors, alpha=0.7)
    
    # 添加数值标签
    for bar, value in zip(bars, values):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                f'{int(value)}', ha='center', va='bottom')
    
    avg_impact = impact_summary.get('average_accuracy_impact', 0)
    overall_assessment = impact_summary.get('overall_impact_assessment', 'neutral')
    
    ax.set_ylabel('变化次数')
    ax.set_title(f'性能影响 (平均: {avg_impact:+.3f}, 评估: {overall_assessment})')
    ax.grid(True, alpha=0.3)


def plot_layer_health_overview(layer_life_analysis: Dict[str, Any], ax: plt.Axes) -> None:
    """绘制层级健康概览图"""
    if not layer_life_analysis or 'life_value_analysis' not in layer_life_analysis:
        ax.text(0.5, 0.5, '无层级健康数据', ha='center', va='center', transform=ax.transAxes)
        ax.set_title('层级健康状况')
        return
    
    life_analysis = layer_life_analysis['life_value_analysis']
    
    if 'layer_trends' not in life_analysis:
        ax.text(0.5, 0.5, '无层级趋势数据', ha='center', va='center', transform=ax.transAxes)
        ax.set_title('层级健康状况')
        return
    
    layer_trends = life_analysis['layer_trends']
    
    if not layer_trends:
        ax.text(0.5, 0.5, '无层级数据', ha='center', va='center', transform=ax.transAxes)
        ax.set_title('层级健康状况')
        return
    
    # 提取层级健康数据
    layers = list(layer_trends.keys())
    mean_values = [trend['mean_value'] for trend in layer_trends.values()]
    trends = [trend['trend'] for trend in layer_trends.values()]
    
    # 根据趋势设置颜色
    colors = []
    for trend in trends:
        if trend == 'increasing':
            colors.append('green')
        elif trend == 'decreasing':
            colors.append('red')
        else:
            colors.append('blue')
    
    bars = ax.bar(layers, mean_values, color=colors, alpha=0.7)
    
    # 添加数值标签
    for bar, value, trend in zip(bars, mean_values, trends):
        height = bar.get_height()
        trend_symbol = '↑' if trend == 'increasing' else '↓' if trend == 'decreasing' else '→'
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{value:.2f}{trend_symbol}', ha='center', va='bottom', fontsize=8)
    
    overall_health = life_analysis.get('overall_health', 0)
    ax.set_ylabel('平均生命值')
    ax.set_title(f'层级健康状况 (整体健康度: {overall_health:.2f})')
    ax.grid(True, alpha=0.3)
    
    # 旋转x轴标签
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right')


def plot_detailed_layer_dynamics(dynamics_analysis: Dict[str, Any], save_path: Optional[Path] = None) -> None:
    """
    绘制详细的层级动态变化分析图
    
    参数:
        dynamics_analysis: 层级动态变化分析结果
        save_path: 保存路径
    """
    if not dynamics_analysis.get('enabled', False):
        print("层级动态变化未启用，跳过详细可视化")
        return
    
    # 创建多个详细图表
    fig, axes = plt.subplots(3, 2, figsize=(16, 18))
    fig.suptitle('生命神经网络层级动态变化详细分析', fontsize=16, fontweight='bold')
    
    # 1. 网络深度时间线（详细）
    plot_detailed_depth_timeline(dynamics_analysis.get('depth_analysis', {}), axes[0, 0])
    
    # 2. 安全机制稳定性分数
    plot_stability_score_timeline(dynamics_analysis.get('safety_analysis', {}), axes[0, 1])
    
    # 3. 层级生命值热图
    plot_layer_life_heatmap(dynamics_analysis.get('layer_life_analysis', {}), axes[1, 0])
    
    # 4. 结构变化频率分析
    plot_structure_change_frequency(dynamics_analysis.get('structure_events', {}), axes[1, 1])
    
    # 5. 性能相关性分析
    plot_performance_correlations(dynamics_analysis.get('performance_impact', {}), axes[2, 0])
    
    # 6. 渐进式死亡过程
    plot_dying_process_analysis(dynamics_analysis.get('layer_life_analysis', {}), axes[2, 1])
    
    plt.tight_layout()
    
    if save_path:
        # 使用输出管理器保存图表
        from ..output_manager import get_output_manager
        manager = get_output_manager()
        actual_path = manager.save_plot(plt.gcf(), 'log_analysis', 'plot', task='unknown')
        print(f"图表已保存到: {actual_path}")
    
    plt.show()


def plot_detailed_depth_timeline(depth_analysis: Dict[str, Any], ax: plt.Axes) -> None:
    """绘制详细的网络深度时间线"""
    if not depth_analysis or 'depth_timeline' not in depth_analysis:
        ax.text(0.5, 0.5, '无深度时间线数据', ha='center', va='center', transform=ax.transAxes)
        ax.set_title('网络深度详细时间线')
        return
    
    timeline = depth_analysis['depth_timeline']
    if not timeline:
        ax.text(0.5, 0.5, '无深度数据', ha='center', va='center', transform=ax.transAxes)
        ax.set_title('网络深度详细时间线')
        return
    
    steps, depths = zip(*timeline)
    
    # 绘制深度变化曲线
    ax.plot(steps, depths, 'b-', linewidth=2, marker='o', markersize=3, label='网络深度')
    
    # 添加统计信息
    depth_stats = depth_analysis.get('network_depth', {})
    min_depth = depth_stats.get('min', 0)
    max_depth = depth_stats.get('max', 0)
    mean_depth = depth_stats.get('mean', 0)
    
    ax.axhline(y=mean_depth, color='red', linestyle='--', alpha=0.7, label=f'平均深度: {mean_depth:.1f}')
    ax.axhline(y=min_depth, color='orange', linestyle=':', alpha=0.7, label=f'最小深度: {min_depth}')
    ax.axhline(y=max_depth, color='green', linestyle=':', alpha=0.7, label=f'最大深度: {max_depth}')
    
    stability = depth_analysis.get('depth_stability', 0)
    ax.set_xlabel('训练步数')
    ax.set_ylabel('网络深度')
    ax.set_title(f'网络深度时间线 (稳定性: {stability:.2f})')
    ax.legend()
    ax.grid(True, alpha=0.3)


def plot_stability_score_timeline(safety_analysis: Dict[str, Any], ax: plt.Axes) -> None:
    """绘制稳定性分数时间线"""
    # 这里需要从原始数据中提取稳定性分数时间线
    # 由于当前分析结果中没有时间线数据，我们显示一个占位符
    ax.text(0.5, 0.5, '稳定性分数时间线\n(需要原始时间线数据)', ha='center', va='center', transform=ax.transAxes)
    ax.set_title('安全机制稳定性分数')


def plot_layer_life_heatmap(layer_life_analysis: Dict[str, Any], ax: plt.Axes) -> None:
    """绘制层级生命值热图"""
    if not layer_life_analysis or 'layer_life_timeline' not in layer_life_analysis:
        ax.text(0.5, 0.5, '无层级生命值数据', ha='center', va='center', transform=ax.transAxes)
        ax.set_title('层级生命值热图')
        return
    
    timeline = layer_life_analysis['layer_life_timeline']
    if not timeline:
        ax.text(0.5, 0.5, '无生命值时间线', ha='center', va='center', transform=ax.transAxes)
        ax.set_title('层级生命值热图')
        return
    
    # 构建热图数据
    all_layers = set()
    for entry in timeline:
        all_layers.update(entry['layer_life_values'].keys())
    
    if not all_layers:
        ax.text(0.5, 0.5, '无层级数据', ha='center', va='center', transform=ax.transAxes)
        ax.set_title('层级生命值热图')
        return
    
    all_layers = sorted(list(all_layers))
    steps = [entry['step'] for entry in timeline]
    
    # 创建生命值矩阵
    life_matrix = []
    for entry in timeline:
        row = []
        for layer in all_layers:
            value = entry['layer_life_values'].get(layer, 0)
            row.append(value)
        life_matrix.append(row)
    
    life_matrix = np.array(life_matrix).T  # 转置，层为行，时间为列
    
    # 绘制热图
    im = ax.imshow(life_matrix, cmap='RdYlGn', aspect='auto', interpolation='nearest')
    
    # 设置标签
    ax.set_yticks(range(len(all_layers)))
    ax.set_yticklabels(all_layers)
    ax.set_xlabel('时间步')
    ax.set_ylabel('网络层')
    ax.set_title('层级生命值热图')
    
    # 添加颜色条
    plt.colorbar(im, ax=ax, label='生命值')


def plot_structure_change_frequency(structure_events: Dict[str, Any], ax: plt.Axes) -> None:
    """绘制结构变化频率分析"""
    if not structure_events:
        ax.text(0.5, 0.5, '无结构变化数据', ha='center', va='center', transform=ax.transAxes)
        ax.set_title('结构变化频率')
        return
    
    frequency = structure_events.get('event_frequency', 0)
    avg_interval = structure_events.get('average_interval', 0)
    total_events = structure_events.get('total_events', 0)
    
    # 创建频率信息的文本显示
    info_text = f"""结构变化频率分析
    
总事件数: {total_events}
事件频率: {frequency:.6f} 次/步
平均间隔: {avg_interval:.0f} 步

聚类分析:
{structure_events.get('event_clustering', {})}"""
    
    ax.text(0.1, 0.9, info_text, transform=ax.transAxes, fontsize=10, 
            verticalalignment='top', fontfamily='monospace')
    ax.set_title('结构变化频率分析')
    ax.axis('off')


def plot_performance_correlations(performance_impact: Dict[str, Any], ax: plt.Axes) -> None:
    """绘制性能相关性分析"""
    if not performance_impact or 'correlation_analysis' not in performance_impact:
        ax.text(0.5, 0.5, '无相关性数据', ha='center', va='center', transform=ax.transAxes)
        ax.set_title('性能相关性分析')
        return
    
    correlations = performance_impact['correlation_analysis']
    
    # 创建相关性条形图
    corr_names = list(correlations.keys())
    corr_values = list(correlations.values())
    
    colors = ['green' if v > 0 else 'red' for v in corr_values]
    bars = ax.barh(corr_names, corr_values, color=colors, alpha=0.7)
    
    # 添加数值标签
    for bar, value in zip(bars, corr_values):
        width = bar.get_width()
        ax.text(width + 0.01 if width >= 0 else width - 0.01, bar.get_y() + bar.get_height()/2,
                f'{value:.3f}', ha='left' if width >= 0 else 'right', va='center')
    
    ax.set_xlabel('相关系数')
    ax.set_title('性能指标相关性分析')
    ax.axvline(x=0, color='black', linestyle='-', alpha=0.3)
    ax.grid(True, alpha=0.3)


def plot_dying_process_analysis(layer_life_analysis: Dict[str, Any], ax: plt.Axes) -> None:
    """绘制渐进式死亡过程分析"""
    if not layer_life_analysis or 'dying_process_analysis' not in layer_life_analysis:
        ax.text(0.5, 0.5, '无渐进式死亡数据', ha='center', va='center', transform=ax.transAxes)
        ax.set_title('渐进式死亡过程')
        return
    
    dying_analysis = layer_life_analysis['dying_process_analysis']
    
    # 显示死亡过程统计信息
    total_events = dying_analysis.get('total_dying_events', 0)
    max_simultaneous = dying_analysis.get('max_simultaneous_dying', 0)
    duration_analysis = dying_analysis.get('dying_duration_analysis', {})
    
    info_text = f"""渐进式死亡过程分析
    
总死亡事件: {total_events}
最大同时死亡层数: {max_simultaneous}

持续时间分析:
平均持续时间: {duration_analysis.get('average_dying_duration', 0):.0f} 步
最大持续时间: {duration_analysis.get('max_dying_duration', 0):.0f} 步
死亡周期数: {duration_analysis.get('total_dying_periods', 0)}"""
    
    ax.text(0.1, 0.9, info_text, transform=ax.transAxes, fontsize=10,
            verticalalignment='top', fontfamily='monospace')
    ax.set_title('渐进式死亡过程分析')
    ax.axis('off')
