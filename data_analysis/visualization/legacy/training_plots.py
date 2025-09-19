"""
训练曲线可视化模块

生成基础的训练可视化图表，包括：
- 训练损失曲线
- 验证指标曲线
- 效率指标图表
"""
import matplotlib.pyplot as plt
import numpy as np
from typing import List, Dict, Any, Optional
from pathlib import Path
from ..output_manager import save_analysis_plot


def plot_training_curves(lnn_data: List[Dict[str, Any]], classic_data: Optional[List[Dict[str, Any]]] = None, 
                        task: str = 'cifar100', save_path: Optional[Path] = None) -> None:
    """
    绘制训练曲线对比图
    
    参数:
        lnn_data: LNN训练日志数据
        classic_data: 经典NN训练日志数据（可选）
        task: 任务类型
        save_path: 保存路径（可选）
    """
    plt.figure(figsize=(15, 10))
    
    # 绘制验证指标
    plt.subplot(2, 2, 1)
    plot_validation_metrics(lnn_data, classic_data, task)
    
    # 绘制训练损失
    plt.subplot(2, 2, 2)
    plot_loss_curves(lnn_data, classic_data)
    
    # 绘制学习率（如果有）
    plt.subplot(2, 2, 3)
    plot_learning_rate(lnn_data, classic_data)
    
    # 绘制效率指标
    plt.subplot(2, 2, 4)
    plot_step_time(lnn_data, classic_data)
    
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
        pass  # 在无图形界面环境下不抛异常


def plot_validation_metrics(lnn_data: List[Dict[str, Any]], classic_data: Optional[List[Dict[str, Any]]] = None, 
                           task: str = 'cifar100') -> None:
    """
    绘制验证指标曲线
    
    参数:
        lnn_data: LNN数据
        classic_data: 经典NN数据
        task: 任务类型
    """
    # 根据任务类型选择指标
    if task == 'cifar100':
        metric_key = 'val_top1'
        metric_name = 'Top-1 Accuracy'
        scale = 100
        ylabel = 'Accuracy (%)'
    elif task == 'ptb':
        metric_key = 'val_ppl'
        metric_name = 'Perplexity'
        scale = 1
        ylabel = 'Perplexity'
    elif task == 'creditcardfraud':
        metric_key = 'val_auc'
        metric_name = 'AUC'
        scale = 100
        ylabel = 'AUC (%)'
    else:
        metric_key = 'val_top1'
        metric_name = 'Validation Metric'
        scale = 100
        ylabel = 'Metric Value'
    
    # 提取LNN数据
    lnn_epochs = [entry['epoch'] + 1 for entry in lnn_data if metric_key in entry and entry[metric_key] != -1.0]
    lnn_metrics = [entry[metric_key] * scale for entry in lnn_data if metric_key in entry and entry[metric_key] != -1.0]
    
    if lnn_metrics:
        plt.plot(lnn_epochs, lnn_metrics, label=f'LNN {metric_name}', linewidth=2, marker='o', markersize=3)
    
    # 提取经典NN数据
    if classic_data:
        classic_epochs = [entry['epoch'] + 1 for entry in classic_data if metric_key in entry and entry[metric_key] != -1.0]
        classic_metrics = [entry[metric_key] * scale for entry in classic_data if metric_key in entry and entry[metric_key] != -1.0]
        
        if classic_metrics:
            plt.plot(classic_epochs, classic_metrics, label=f'Classic NN {metric_name}', linewidth=2, marker='s', markersize=3)
    
    plt.title(f'{metric_name} over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel(ylabel)
    plt.legend()
    plt.grid(True, alpha=0.3)


def plot_loss_curves(lnn_data: List[Dict[str, Any]], classic_data: Optional[List[Dict[str, Any]]] = None) -> None:
    """
    绘制训练损失曲线
    
    参数:
        lnn_data: LNN数据
        classic_data: 经典NN数据
    """
    # LNN损失
    lnn_steps = list(range(len(lnn_data)))
    lnn_losses = [entry.get('loss', 0) for entry in lnn_data]
    
    if lnn_losses:
        plt.plot(lnn_steps, lnn_losses, label='LNN Training Loss', alpha=0.8, linewidth=1.5)
    
    # 经典NN损失
    if classic_data:
        classic_steps = list(range(len(classic_data)))
        classic_losses = [entry.get('loss', 0) for entry in classic_data]
        
        if classic_losses:
            plt.plot(classic_steps, classic_losses, label='Classic NN Training Loss', alpha=0.8, linewidth=1.5)
    
    plt.title('Training Loss over Steps')
    plt.xlabel('Step')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.yscale('log')  # 对数尺度更好地显示损失变化


def plot_learning_rate(lnn_data: List[Dict[str, Any]], classic_data: Optional[List[Dict[str, Any]]] = None) -> None:
    """
    绘制学习率变化曲线
    
    参数:
        lnn_data: LNN数据
        classic_data: 经典NN数据
    """
    # LNN学习率
    lnn_lrs = []
    lnn_steps = []
    for i, entry in enumerate(lnn_data):
        if 'metrics' in entry and 'learning_rate' in entry['metrics']:
            lnn_steps.append(i)
            lnn_lrs.append(entry['metrics']['learning_rate'])
    
    if lnn_lrs:
        plt.plot(lnn_steps, lnn_lrs, label='LNN Learning Rate', linewidth=2)
    
    # 经典NN学习率
    if classic_data:
        classic_lrs = []
        classic_steps = []
        for i, entry in enumerate(classic_data):
            if 'metrics' in entry and 'learning_rate' in entry['metrics']:
                classic_steps.append(i)
                classic_lrs.append(entry['metrics']['learning_rate'])
        
        if classic_lrs:
            plt.plot(classic_steps, classic_lrs, label='Classic NN Learning Rate', linewidth=2)
    
    if lnn_lrs or (classic_data and classic_lrs):
        plt.title('Learning Rate Schedule')
        plt.xlabel('Step')
        plt.ylabel('Learning Rate')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.yscale('log')
    else:
        plt.text(0.5, 0.5, 'No Learning Rate Data', ha='center', va='center', transform=plt.gca().transAxes)
        plt.title('Learning Rate Schedule')


def plot_step_time(lnn_data: List[Dict[str, Any]], classic_data: Optional[List[Dict[str, Any]]] = None) -> None:
    """
    绘制步骤时间曲线
    
    参数:
        lnn_data: LNN数据
        classic_data: 经典NN数据
    """
    # LNN步骤时间
    lnn_times = []
    lnn_steps = []
    for i, entry in enumerate(lnn_data):
        if 'metrics' in entry and 'step_time_ms' in entry['metrics']:
            lnn_steps.append(i)
            lnn_times.append(entry['metrics']['step_time_ms'])
    
    if lnn_times:
        # 使用滑动平均平滑曲线
        smoothed_times = smooth_curve(lnn_times, window=20)
        plt.plot(lnn_steps, smoothed_times, label='LNN Step Time (smoothed)', linewidth=2)
    
    # 经典NN步骤时间
    if classic_data:
        classic_times = []
        classic_steps = []
        for i, entry in enumerate(classic_data):
            if 'metrics' in entry and 'step_time_ms' in entry['metrics']:
                classic_steps.append(i)
                classic_times.append(entry['metrics']['step_time_ms'])
        
        if classic_times:
            smoothed_times = smooth_curve(classic_times, window=20)
            plt.plot(classic_steps, smoothed_times, label='Classic NN Step Time (smoothed)', linewidth=2)
    
    if lnn_times or (classic_data and classic_times):
        plt.title('Training Step Time')
        plt.xlabel('Step')
        plt.ylabel('Time (ms)')
        plt.legend()
        plt.grid(True, alpha=0.3)
    else:
        plt.text(0.5, 0.5, 'No Step Time Data', ha='center', va='center', transform=plt.gca().transAxes)
        plt.title('Training Step Time')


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


def plot_multiple_metrics(data: List[Dict[str, Any]], metrics: List[str], 
                         title: str = "Multiple Metrics", save_path: Optional[Path] = None) -> None:
    """
    在同一图表中绘制多个指标
    
    参数:
        data: 训练数据
        metrics: 要绘制的指标列表
        title: 图表标题
        save_path: 保存路径
    """
    plt.figure(figsize=(12, 8))
    
    colors = plt.cm.Set1(np.linspace(0, 1, len(metrics)))
    
    for i, metric in enumerate(metrics):
        steps = []
        values = []
        
        for j, entry in enumerate(data):
            if metric in entry and entry[metric] is not None:
                steps.append(j)
                values.append(entry[metric])
        
        if values:
            plt.plot(steps, values, label=metric, color=colors[i], linewidth=2)
    
    plt.title(title)
    plt.xlabel('Step')
    plt.ylabel('Value')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    try:
        plt.show()
    except Exception:
        pass
