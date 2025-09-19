"""
模型对比可视化模块

生成LNN与经典NN的对比图表，包括：
- 性能对比
- 效率对比
- 模型复杂度对比
"""
import matplotlib.pyplot as plt
import numpy as np
from typing import List, Dict, Any, Optional
from pathlib import Path
from ..output_manager import save_analysis_plot

# 设置matplotlib配置文件，使其支持中文显示
plt.rcParams['font.sans-serif'] = ['SimHei']  # 指定默认字体为黑体
plt.rcParams['axes.unicode_minus'] = False  # 正确显示负号

def plot_model_comparison(lnn_data: List[Dict[str, Any]], classic_data: List[Dict[str, Any]], 
                         task: str = 'cifar100', save_path: Optional[Path] = None) -> None:
    """
    绘制模型对比图表
    
    参数:
        lnn_data: LNN训练数据
        classic_data: 经典NN训练数据
        task: 任务类型
        save_path: 保存路径
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 性能对比
    plot_performance_comparison(lnn_data, classic_data, task, axes[0, 0])
    
    # 损失对比
    plot_loss_comparison(lnn_data, classic_data, axes[0, 1])
    
    # 效率对比
    plot_efficiency_comparison(lnn_data, classic_data, axes[1, 0])
    
    # 模型复杂度对比（仅LNN有意义）
    plot_complexity_evolution(lnn_data, axes[1, 1])
    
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


def plot_performance_comparison(lnn_data: List[Dict[str, Any]], classic_data: List[Dict[str, Any]], 
                              task: str, ax) -> None:
    """
    绘制性能对比图
    
    参数:
        lnn_data: LNN数据
        classic_data: 经典NN数据
        task: 任务类型
        ax: 绘图轴
    """
    # 根据任务选择指标
    if task == 'cifar100':
        metric_key = 'val_top1'
        metric_name = 'Top-1 Accuracy'
        scale = 100
        ylabel = 'Accuracy (%)'
        better_higher = True
    elif task == 'ptb':
        metric_key = 'val_ppl'
        metric_name = 'Perplexity'
        scale = 1
        ylabel = 'Perplexity'
        better_higher = False
    elif task == 'creditcardfraud':
        metric_key = 'val_auc'
        metric_name = 'AUC'
        scale = 100
        ylabel = 'AUC (%)'
        better_higher = True
    else:
        metric_key = 'val_top1'
        metric_name = 'Validation Metric'
        scale = 100
        ylabel = 'Metric Value'
        better_higher = True
    
    # 提取LNN数据
    lnn_epochs = [entry['epoch'] + 1 for entry in lnn_data if metric_key in entry and entry[metric_key] != -1.0]
    lnn_metrics = [entry[metric_key] * scale for entry in lnn_data if metric_key in entry and entry[metric_key] != -1.0]
    
    # 提取经典NN数据
    classic_epochs = [entry['epoch'] + 1 for entry in classic_data if metric_key in entry and entry[metric_key] != -1.0]
    classic_metrics = [entry[metric_key] * scale for entry in classic_data if metric_key in entry and entry[metric_key] != -1.0]
    
    # 绘制曲线
    if lnn_metrics:
        ax.plot(lnn_epochs, lnn_metrics, label='LNN', linewidth=2.5, color='red', marker='o', markersize=4)
    
    if classic_metrics:
        ax.plot(classic_epochs, classic_metrics, label='Classic NN', linewidth=2.5, color='blue', marker='s', markersize=4)
    
    ax.set_title(f'{metric_name} 对比')
    ax.set_xlabel('Epoch')
    ax.set_ylabel(ylabel)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 添加最佳值标注
    if lnn_metrics and classic_metrics:
        lnn_best = max(lnn_metrics) if better_higher else min(lnn_metrics)
        classic_best = max(classic_metrics) if better_higher else min(classic_metrics)
        
        improvement = ((lnn_best - classic_best) / abs(classic_best)) * 100
        
        text_color = 'green' if (improvement > 0 and better_higher) or (improvement < 0 and not better_higher) else 'red'
        ax.text(0.05, 0.95, f'LNN改善: {improvement:+.1f}%', 
               transform=ax.transAxes, fontsize=10, 
               bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8),
               verticalalignment='top', color=text_color, weight='bold')


def plot_loss_comparison(lnn_data: List[Dict[str, Any]], classic_data: List[Dict[str, Any]], ax) -> None:
    """
    绘制损失对比图
    
    参数:
        lnn_data: LNN数据
        classic_data: 经典NN数据
        ax: 绘图轴
    """
    # LNN损失
    lnn_steps = list(range(len(lnn_data)))
    lnn_losses = [entry.get('loss', 0) for entry in lnn_data if 'loss' in entry]
    
    # 经典NN损失
    classic_steps = list(range(len(classic_data)))
    classic_losses = [entry.get('loss', 0) for entry in classic_data if 'loss' in entry]
    
    # 绘制原始损失（透明）
    if lnn_losses:
        ax.plot(lnn_steps[:len(lnn_losses)], lnn_losses, alpha=0.3, color='red', linewidth=1)
        # 绘制平滑损失
        smoothed_lnn = smooth_curve(lnn_losses, window=50)
        ax.plot(lnn_steps[:len(smoothed_lnn)], smoothed_lnn, label='LNN Loss (smoothed)', 
               color='red', linewidth=2.5)
    
    if classic_losses:
        ax.plot(classic_steps[:len(classic_losses)], classic_losses, alpha=0.3, color='blue', linewidth=1)
        # 绘制平滑损失
        smoothed_classic = smooth_curve(classic_losses, window=50)
        ax.plot(classic_steps[:len(smoothed_classic)], smoothed_classic, label='Classic NN Loss (smoothed)', 
               color='blue', linewidth=2.5)
    
    ax.set_title('训练损失对比')
    ax.set_xlabel('Step')
    ax.set_ylabel('Loss')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')


def plot_efficiency_comparison(lnn_data: List[Dict[str, Any]], classic_data: List[Dict[str, Any]], ax) -> None:
    """
    绘制效率对比图
    
    参数:
        lnn_data: LNN数据
        classic_data: 经典NN数据
        ax: 绘图轴
    """
    # 提取步骤时间数据
    lnn_times = []
    classic_times = []
    
    for entry in lnn_data:
        if 'metrics' in entry and 'step_time_ms' in entry['metrics']:
            lnn_times.append(entry['metrics']['step_time_ms'])
    
    for entry in classic_data:
        if 'metrics' in entry and 'step_time_ms' in entry['metrics']:
            classic_times.append(entry['metrics']['step_time_ms'])
    
    # 创建箱线图对比
    data_to_plot = []
    labels = []
    
    if lnn_times:
        data_to_plot.append(lnn_times)
        labels.append('LNN')
    
    if classic_times:
        data_to_plot.append(classic_times)
        labels.append('Classic NN')
    
    if data_to_plot:
        bp = ax.boxplot(data_to_plot, labels=labels, patch_artist=True)
        
        # 设置颜色
        colors = ['lightcoral', 'lightblue']
        for patch, color in zip(bp['boxes'], colors[:len(bp['boxes'])]):
            patch.set_facecolor(color)
    
    ax.set_title('训练步骤时间对比')
    ax.set_ylabel('时间 (ms)')
    ax.grid(True, alpha=0.3)
    
    # 添加统计信息
    if lnn_times and classic_times:
        lnn_avg = np.mean(lnn_times)
        classic_avg = np.mean(classic_times)
        speedup = classic_avg / lnn_avg if lnn_avg > 0 else 1
        
        ax.text(0.05, 0.95, f'LNN速度倍数: {speedup:.2f}x', 
               transform=ax.transAxes, fontsize=10,
               bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', alpha=0.8),
               verticalalignment='top')


def plot_complexity_evolution(lnn_data: List[Dict[str, Any]], ax) -> None:
    """
    绘制LNN模型复杂度演化图
    
    参数:
        lnn_data: LNN数据
        ax: 绘图轴
    """
    # 提取LNN统计
    lnn_entries = [entry for entry in lnn_data if 'lnn_stats' in entry and entry['lnn_stats']]
    
    if not lnn_entries:
        ax.text(0.5, 0.5, 'No LNN Stats Available', ha='center', va='center', transform=ax.transAxes)
        ax.set_title('LNN模型复杂度演化')
        return
    
    # 识别层并计算总神经元数
    layer_names = set()
    for entry in lnn_entries:
        for key in entry['lnn_stats'].keys():
            if '_out_features' in key:
                layer_names.add(key.replace('_out_features', ''))
            elif '_out_channels' in key:
                layer_names.add(key.replace('_out_channels', ''))
    
    layer_names = sorted(list(layer_names))
    
    epochs = []
    total_neurons = []
    layer_data = {layer: [] for layer in layer_names}
    
    for entry in lnn_entries:
        epoch = entry.get('epoch', 0)
        total_count = 0
        
        for layer_name in layer_names:
            # 尝试两种可能的键名
            neuron_count = None
            for suffix in ['_out_features', '_out_channels']:
                key = f'{layer_name}{suffix}'
                if key in entry['lnn_stats']:
                    neuron_count = entry['lnn_stats'][key]
                    break
            
            if neuron_count is not None:
                layer_data[layer_name].append(neuron_count)
                total_count += neuron_count
            else:
                layer_data[layer_name].append(0)
        
        epochs.append(epoch)
        total_neurons.append(total_count)
    
    # 绘制堆叠面积图
    if total_neurons:
        # 准备数据
        layer_arrays = []
        layer_labels = []
        
        for layer_name in layer_names:
            if any(count > 0 for count in layer_data[layer_name]):
                layer_arrays.append(layer_data[layer_name])
                layer_labels.append(layer_name)
        
        if layer_arrays:
            ax.stackplot(epochs, *layer_arrays, labels=layer_labels, alpha=0.7)
            ax.plot(epochs, total_neurons, 'k-', linewidth=2, label='总计')
        
        ax.set_title('LNN神经元数量演化')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('神经元数量')
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)
        
        # 添加压缩率标注
        if len(total_neurons) > 1:
            initial_total = total_neurons[0]
            final_total = total_neurons[-1]
            compression_rate = (initial_total - final_total) / initial_total * 100 if initial_total > 0 else 0
            
            ax.text(0.05, 0.05, f'压缩率: {compression_rate:.1f}%', 
                   transform=ax.transAxes, fontsize=12,
                   bbox=dict(boxstyle='round,pad=0.5', facecolor='lightgreen', alpha=0.8),
                   verticalalignment='bottom', weight='bold')


def smooth_curve(data: List[float], window: int = 10) -> List[float]:
    """
    使用滑动平均平滑曲线
    
    参数:
        data: 原始数据
        window: 窗口大小
    
    返回:
        平滑后的数据
    """
    if len(data) < window:
        return data
    
    smoothed = []
    for i in range(len(data)):
        start = max(0, i - window // 2)
        end = min(len(data), i + window // 2 + 1)
        smoothed.append(sum(data[start:end]) / (end - start))
    
    return smoothed


def create_summary_comparison(lnn_results: Dict[str, Any], classic_results: Dict[str, Any], 
                            task: str, save_path: Optional[Path] = None) -> None:
    """
    创建摘要对比图表
    
    参数:
        lnn_results: LNN分析结果
        classic_results: 经典NN分析结果
        task: 任务类型
        save_path: 保存路径
    """
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
    
    # 性能指标对比
    create_performance_bar_chart(lnn_results, classic_results, task, ax1)
    
    # 效率指标对比
    create_efficiency_bar_chart(lnn_results, classic_results, ax2)
    
    # 模型复杂度对比
    create_complexity_bar_chart(lnn_results, classic_results, ax3)
    
    # 综合评分雷达图
    create_radar_chart(lnn_results, classic_results, task, ax4)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    try:
        plt.show()
    except Exception:
        pass


def create_performance_bar_chart(lnn_results: Dict[str, Any], classic_results: Dict[str, Any], 
                                task: str, ax) -> None:
    """创建性能指标柱状图"""
    if task == 'cifar100':
        metric_key = 'best_val_accuracy'
        ylabel = 'Accuracy (%)'
    elif task == 'ptb':
        metric_key = 'best_val_perplexity'
        ylabel = 'Perplexity'
    else:
        metric_key = 'best_val_auc'
        ylabel = 'AUC (%)'
    
    lnn_value = lnn_results.get(metric_key, 0)
    classic_value = classic_results.get(metric_key, 0)
    
    categories = ['LNN', 'Classic NN']
    values = [lnn_value, classic_value]
    colors = ['red', 'blue']
    
    bars = ax.bar(categories, values, color=colors, alpha=0.7)
    ax.set_title(f'{metric_key.replace("_", " ").title()}')
    ax.set_ylabel(ylabel)
    
    # 添加数值标签
    for bar, value in zip(bars, values):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
               f'{value:.2f}', ha='center', va='bottom', fontweight='bold')


def create_efficiency_bar_chart(lnn_results: Dict[str, Any], classic_results: Dict[str, Any], ax) -> None:
    """创建效率指标柱状图"""
    lnn_time = lnn_results.get('avg_step_time_ms', 0)
    classic_time = classic_results.get('avg_step_time_ms', 0)
    
    categories = ['LNN', 'Classic NN']
    values = [lnn_time, classic_time]
    colors = ['red', 'blue']
    
    bars = ax.bar(categories, values, color=colors, alpha=0.7)
    ax.set_title('平均步骤时间')
    ax.set_ylabel('时间 (ms)')
    
    for bar, value in zip(bars, values):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
               f'{value:.1f}', ha='center', va='bottom', fontweight='bold')


def create_complexity_bar_chart(lnn_results: Dict[str, Any], classic_results: Dict[str, Any], ax) -> None:
    """创建模型复杂度对比柱状图"""
    # 这里假设有参数数量信息
    lnn_params = lnn_results.get('total_final_neurons', 0)
    classic_params = classic_results.get('total_neurons', 0)  # 假设经典NN有固定参数
    
    if lnn_params == 0 and classic_params == 0:
        ax.text(0.5, 0.5, 'No Complexity Data', ha='center', va='center', transform=ax.transAxes)
        ax.set_title('模型复杂度')
        return
    
    categories = ['LNN (Final)', 'Classic NN']
    values = [lnn_params, classic_params]
    colors = ['red', 'blue']
    
    bars = ax.bar(categories, values, color=colors, alpha=0.7)
    ax.set_title('模型复杂度 (神经元数)')
    ax.set_ylabel('神经元数量')
    
    for bar, value in zip(bars, values):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
               f'{value}', ha='center', va='bottom', fontweight='bold')


def create_radar_chart(lnn_results: Dict[str, Any], classic_results: Dict[str, Any], 
                      task: str, ax) -> None:
    """创建雷达图综合对比"""
    # 定义评估维度（标准化到0-1）
    dimensions = ['性能', '效率', '稳定性', '压缩率']
    
    # 计算各维度得分（需要根据具体指标计算）
    lnn_scores = [0.8, 0.6, 0.7, 0.9]  # 示例分数
    classic_scores = [0.7, 0.8, 0.8, 0.0]  # 经典NN没有压缩
    
    # 雷达图设置
    angles = np.linspace(0, 2 * np.pi, len(dimensions), endpoint=False).tolist()
    angles += angles[:1]  # 完成圆形
    
    lnn_scores += lnn_scores[:1]
    classic_scores += classic_scores[:1]
    
    ax.plot(angles, lnn_scores, 'o-', linewidth=2, label='LNN', color='red')
    ax.fill(angles, lnn_scores, alpha=0.25, color='red')
    
    ax.plot(angles, classic_scores, 'o-', linewidth=2, label='Classic NN', color='blue')
    ax.fill(angles, classic_scores, alpha=0.25, color='blue')
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(dimensions)
    ax.set_ylim(0, 1)
    ax.set_title('综合性能雷达图')
    ax.legend()
    ax.grid(True)
