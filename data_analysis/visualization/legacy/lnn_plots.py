"""
LNN特有可视化模块

生成LNN特有的可视化图表，包括：
- 神经元数量变化
- 生命值统计图表
- 网络结构动态图
- 压缩率变化
"""
import matplotlib.pyplot as plt
import numpy as np
from typing import List, Dict, Any, Optional
from pathlib import Path
from ..output_manager import save_analysis_plot

# 设置matplotlib配置文件，使其支持中文显示
plt.rcParams['font.sans-serif'] = ['SimHei']  # 指定默认字体为黑体
plt.rcParams['axes.unicode_minus'] = False  # 正确显示负号

def plot_lnn_stats(lnn_data: List[Dict[str, Any]], save_path: Optional[Path] = None) -> None:
    """
    绘制LNN统计信息的完整图表
    
    参数:
        lnn_data: LNN训练数据
        save_path: 保存路径
    """
    # 提取LNN统计条目
    lnn_entries = [entry for entry in lnn_data if 'lnn_stats' in entry and entry['lnn_stats']]
    
    if not lnn_entries:
        print("未找到LNN统计数据")
        return
    
    # 识别所有层
    layer_names = identify_lnn_layers(lnn_entries)
    
    if not layer_names:
        print("未找到LNN层数据")
        return
    
    # 创建子图布局
    n_layers = len(layer_names)
    fig, axes = plt.subplots(n_layers, 3, figsize=(18, 6 * n_layers))
    
    if n_layers == 1:
        axes = axes.reshape(1, -1)
    
    for i, layer_name in enumerate(layer_names):
        # 绘制神经元数量变化
        plot_neuron_changes_single(lnn_entries, layer_name, axes[i, 0])
        
        # 绘制生命值均值
        plot_life_mean_single(lnn_entries, layer_name, axes[i, 1])
        
        # 绘制生命值标准差
        plot_life_std_single(lnn_entries, layer_name, axes[i, 2])
    
    plt.tight_layout()
    
    if save_path:
        # 使用输出管理器保存图表
        from ..output_manager import get_output_manager
        manager = get_output_manager()
        actual_path = manager.save_plot(plt.gcf(), 'log_analysis', 'plot', task='unknown')
        print(f"图表已保存到: {actual_path}")
    
    try:
        plt.show()
    except Exception:
        pass


def plot_neuron_changes(lnn_data: List[Dict[str, Any]], save_path: Optional[Path] = None) -> None:
    """
    绘制神经元数量变化图
    
    参数:
        lnn_data: LNN训练数据
        save_path: 保存路径
    """
    lnn_entries = [entry for entry in lnn_data if 'lnn_stats' in entry and entry['lnn_stats']]
    
    if not lnn_entries:
        print("未找到LNN统计数据")
        return
    
    layer_names = identify_lnn_layers(lnn_entries)
    
    plt.figure(figsize=(12, 8))
    
    colors = plt.cm.Set1(np.linspace(0, 1, len(layer_names)))
    
    for i, layer_name in enumerate(layer_names):
        epochs, neuron_counts = extract_neuron_data(lnn_entries, layer_name)
        
        if neuron_counts:
            plt.plot(epochs, neuron_counts, label=f'{layer_name}', 
                    color=colors[i], linewidth=2, marker='o', markersize=4)
    
    plt.title('神经元数量变化')
    plt.xlabel('Epoch')
    plt.ylabel('神经元数量')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    try:
        plt.show()
    except Exception:
        pass


def plot_life_statistics(lnn_data: List[Dict[str, Any]], save_path: Optional[Path] = None) -> None:
    """
    绘制生命值统计图
    
    参数:
        lnn_data: LNN训练数据
        save_path: 保存路径
    """
    lnn_entries = [entry for entry in lnn_data if 'lnn_stats' in entry and entry['lnn_stats']]
    
    if not lnn_entries:
        print("未找到LNN统计数据")
        return
    
    layer_names = identify_lnn_layers(lnn_entries)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    colors = plt.cm.Set1(np.linspace(0, 1, len(layer_names)))
    
    # 生命值均值
    for i, layer_name in enumerate(layer_names):
        epochs, life_means = extract_life_data(lnn_entries, layer_name, 'life_mean')
        
        if life_means:
            ax1.plot(epochs, life_means, label=f'{layer_name}', 
                    color=colors[i], linewidth=2, marker='o', markersize=4)
    
    ax1.set_title('生命值均值变化')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('平均生命值')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 生命值标准差
    for i, layer_name in enumerate(layer_names):
        epochs, life_stds = extract_life_data(lnn_entries, layer_name, 'life_std')
        
        if life_stds:
            ax2.plot(epochs, life_stds, label=f'{layer_name}', 
                    color=colors[i], linewidth=2, marker='s', markersize=4)
    
    ax2.set_title('生命值标准差变化')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('生命值标准差')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    try:
        plt.show()
    except Exception:
        pass


def plot_compression_analysis(lnn_data: List[Dict[str, Any]], save_path: Optional[Path] = None) -> None:
    """
    绘制网络压缩分析图
    
    参数:
        lnn_data: LNN训练数据
        save_path: 保存路径
    """
    lnn_entries = [entry for entry in lnn_data if 'lnn_stats' in entry and entry['lnn_stats']]
    
    if not lnn_entries:
        print("未找到LNN统计数据")
        return
    
    layer_names = identify_lnn_layers(lnn_entries)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # 计算每层的压缩率
    compression_rates = []
    layer_labels = []
    
    for layer_name in layer_names:
        _, neuron_counts = extract_neuron_data(lnn_entries, layer_name)
        if neuron_counts and len(neuron_counts) > 0:
            initial_count = neuron_counts[0]
            final_count = neuron_counts[-1]
            if initial_count > 0:
                compression_rate = (initial_count - final_count) / initial_count * 100
                compression_rates.append(compression_rate)
                layer_labels.append(layer_name)
    
    # 压缩率柱状图
    if compression_rates:
        bars = ax1.bar(layer_labels, compression_rates, alpha=0.7)
        ax1.set_title('各层压缩率')
        ax1.set_xlabel('层名称')
        ax1.set_ylabel('压缩率 (%)')
        ax1.grid(True, alpha=0.3)
        
        # 添加数值标签
        for bar, rate in zip(bars, compression_rates):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                    f'{rate:.1f}%', ha='center', va='bottom')
    
    # 总神经元数量变化
    total_neurons = []
    epochs = []
    
    for entry in lnn_entries:
        epoch = entry.get('epoch', 0)
        total_count = 0
        
        for layer_name in layer_names:
            neuron_key = f'{layer_name}_out_features'
            if neuron_key not in entry['lnn_stats']:
                neuron_key = f'{layer_name}_out_channels'
            
            if neuron_key in entry['lnn_stats']:
                total_count += entry['lnn_stats'][neuron_key]
        
        if total_count > 0:
            epochs.append(epoch)
            total_neurons.append(total_count)
    
    if total_neurons:
        ax2.plot(epochs, total_neurons, linewidth=3, marker='o', markersize=6, color='red')
        ax2.set_title('总神经元数量变化')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('总神经元数量')
        ax2.grid(True, alpha=0.3)
        
        # 添加初始和最终数量标注
        if len(total_neurons) > 1:
            ax2.annotate(f'初始: {total_neurons[0]}', 
                        xy=(epochs[0], total_neurons[0]),
                        xytext=(10, 10), textcoords='offset points',
                        bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7))
            ax2.annotate(f'最终: {total_neurons[-1]}', 
                        xy=(epochs[-1], total_neurons[-1]),
                        xytext=(10, -20), textcoords='offset points',
                        bbox=dict(boxstyle='round,pad=0.3', facecolor='lightgreen', alpha=0.7))
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    try:
        plt.show()
    except Exception:
        pass


# 辅助函数
def identify_lnn_layers(lnn_entries: List[Dict[str, Any]]) -> List[str]:
    """识别所有LNN层名称"""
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


def extract_neuron_data(lnn_entries: List[Dict[str, Any]], layer_name: str) -> tuple[List[int], List[int]]:
    """提取神经元数量数据"""
    epochs = []
    neuron_counts = []
    
    # 尝试不同的键名
    possible_keys = [f'{layer_name}_out_features', f'{layer_name}_out_channels']
    
    for entry in lnn_entries:
        epoch = entry.get('epoch', 0)
        lnn_stats = entry['lnn_stats']
        
        for key in possible_keys:
            if key in lnn_stats and lnn_stats[key] is not None:
                epochs.append(epoch)
                neuron_counts.append(lnn_stats[key])
                break
    
    return epochs, neuron_counts


def extract_life_data(lnn_entries: List[Dict[str, Any]], layer_name: str, stat_type: str) -> tuple[List[int], List[float]]:
    """提取生命值数据"""
    epochs = []
    life_values = []
    
    key = f'{layer_name}_{stat_type}'
    
    for entry in lnn_entries:
        epoch = entry.get('epoch', 0)
        lnn_stats = entry['lnn_stats']
        
        if key in lnn_stats and lnn_stats[key] is not None:
            epochs.append(epoch)
            life_values.append(lnn_stats[key])
    
    return epochs, life_values


def plot_neuron_changes_single(lnn_entries: List[Dict[str, Any]], layer_name: str, ax) -> None:
    """在指定轴上绘制单层神经元变化"""
    epochs, neuron_counts = extract_neuron_data(lnn_entries, layer_name)
    
    if neuron_counts:
        ax.plot(epochs, neuron_counts, linewidth=2, marker='o', markersize=4)
        ax.set_title(f'{layer_name} 神经元数量')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('神经元数量')
        ax.grid(True, alpha=0.3)
        
        # 添加变化量标注
        if len(neuron_counts) > 1:
            change = neuron_counts[-1] - neuron_counts[0]
            ax.text(0.05, 0.95, f'变化: {change:+d}', transform=ax.transAxes,
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='lightblue', alpha=0.7),
                   verticalalignment='top')
    else:
        ax.text(0.5, 0.5, 'No Data', ha='center', va='center', transform=ax.transAxes)
        ax.set_title(f'{layer_name} 神经元数量')


def plot_life_mean_single(lnn_entries: List[Dict[str, Any]], layer_name: str, ax) -> None:
    """在指定轴上绘制单层生命值均值"""
    epochs, life_means = extract_life_data(lnn_entries, layer_name, 'life_mean')
    
    if life_means:
        ax.plot(epochs, life_means, linewidth=2, marker='o', markersize=4, color='green')
        ax.set_title(f'{layer_name} 平均生命值')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('平均生命值')
        ax.grid(True, alpha=0.3)
    else:
        ax.text(0.5, 0.5, 'No Data', ha='center', va='center', transform=ax.transAxes)
        ax.set_title(f'{layer_name} 平均生命值')


def plot_life_std_single(lnn_entries: List[Dict[str, Any]], layer_name: str, ax) -> None:
    """在指定轴上绘制单层生命值标准差"""
    epochs, life_stds = extract_life_data(lnn_entries, layer_name, 'life_std')
    
    if life_stds:
        ax.plot(epochs, life_stds, linewidth=2, marker='s', markersize=4, color='orange')
        ax.set_title(f'{layer_name} 生命值标准差')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('生命值标准差')
        ax.grid(True, alpha=0.3)
    else:
        ax.text(0.5, 0.5, 'No Data', ha='center', va='center', transform=ax.transAxes)
        ax.set_title(f'{layer_name} 生命值标准差')
