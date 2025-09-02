"""
通用性能指标分析模块

分析训练日志中的性能指标，包括：
- 验证指标（准确率、困惑度、AUC等）
- 训练损失统计
- 效率指标（训练时间、吞吐量、内存使用）
- 根据任务类型自动选择合适的指标
"""
import numpy as np
from typing import Dict, List, Any


def analyze_training_results(log_data: List[Dict[str, Any]], metadata: Dict[str, Any], model_type: str) -> Dict[str, Any]:
    """
    分析训练结果，提取关键统计信息
    
    参数:
        log_data: 训练日志数据列表
        metadata: 实验元数据
        model_type: 模型类型
    
    返回:
        包含分析结果的字典
    """
    if not log_data:
        return {}
    
    # 根据任务类型分析性能指标
    task = metadata.get('task', 'unknown')
    performance_results = analyze_performance_metrics(log_data, task)
    
    # 分析效率指标
    efficiency_results = analyze_efficiency_metrics(log_data)
    
    # 分析训练统计
    training_results = analyze_training_statistics(log_data)
    
    # 合并所有结果
    results = {
        **performance_results,
        **efficiency_results,
        **training_results,
    }
    
    # LNN特有分析
    if model_type == "life_NN":
        from .lnn_analyzer import analyze_lnn_stats
        lnn_results = analyze_lnn_stats(log_data)
        results.update(lnn_results)
    
    return results


def analyze_performance_metrics(log_data: List[Dict[str, Any]], task: str) -> Dict[str, Any]:
    """
    分析性能指标（根据任务类型选择合适的验证指标）
    
    参数:
        log_data: 日志数据
        task: 任务类型
    
    返回:
        性能指标分析结果
    """
    results = {}
    
    if task == 'cifar100':
        # CIFAR-100使用Top-1准确率
        val_metrics = extract_validation_metrics(log_data, 'val_top1', scale=100)
        if val_metrics:
            results.update({
                'final_val_accuracy': val_metrics['final'],
                'best_val_accuracy': val_metrics['best'],
                'avg_val_accuracy': val_metrics['avg'],
                'total_epochs_with_validation': val_metrics['count'],
            })
            
        # 同时检查Top-5准确率
        val_top5 = extract_validation_metrics(log_data, 'val_top5', scale=100)
        if val_top5:
            results.update({
                'final_val_top5': val_top5['final'],
                'best_val_top5': val_top5['best'],
                'avg_val_top5': val_top5['avg'],
            })
            
    elif task == 'ptb':
        # PTB使用困惑度（越小越好）
        val_metrics = extract_validation_metrics(log_data, 'val_ppl', scale=1, minimize=True)
        if val_metrics:
            results.update({
                'final_val_perplexity': val_metrics['final'],
                'best_val_perplexity': val_metrics['best'],
                'avg_val_perplexity': val_metrics['avg'],
                'total_epochs_with_validation': val_metrics['count'],
            })
            
    elif task == 'creditcardfraud':
        # 信用卡欺诈检测使用AUC
        val_metrics = extract_validation_metrics(log_data, 'val_auc', scale=100)
        if val_metrics:
            results.update({
                'final_val_auc': val_metrics['final'],
                'best_val_auc': val_metrics['best'],
                'avg_val_auc': val_metrics['avg'],
                'total_epochs_with_validation': val_metrics['count'],
            })
            
        # 同时检查其他二分类指标
        for metric_name in ['val_precision', 'val_recall', 'val_f1', 'val_pr_auc']:
            metric_values = extract_validation_metrics(log_data, metric_name, scale=100)
            if metric_values:
                clean_name = metric_name.replace('val_', '')
                results.update({
                    f'final_val_{clean_name}': metric_values['final'],
                    f'best_val_{clean_name}': metric_values['best'],
                    f'avg_val_{clean_name}': metric_values['avg'],
                })
    else:
        # 默认尝试Top-1准确率
        val_metrics = extract_validation_metrics(log_data, 'val_top1', scale=100)
        if val_metrics:
            results.update({
                'final_val_accuracy': val_metrics['final'],
                'best_val_accuracy': val_metrics['best'],
                'avg_val_accuracy': val_metrics['avg'],
                'total_epochs_with_validation': val_metrics['count'],
            })
    
    return results


def extract_validation_metrics(log_data: List[Dict[str, Any]], metric_key: str, scale: float = 1, minimize: bool = False) -> Dict[str, Any]:
    """
    提取验证指标数据
    
    参数:
        log_data: 日志数据
        metric_key: 指标键名
        scale: 缩放因子（如转换为百分比）
        minimize: 是否为最小化指标（如困惑度）
    
    返回:
        包含指标统计的字典
    """
    # 提取有效的验证指标值
    val_metrics = [
        entry[metric_key] * scale 
        for entry in log_data 
        if metric_key in entry and entry[metric_key] != -1.0 and entry[metric_key] is not None
    ]
    
    if not val_metrics:
        return {}
    
    result = {
        'final': val_metrics[-1],
        'avg': float(np.mean(val_metrics)),
        'count': len(val_metrics),
        'std': float(np.std(val_metrics)),
    }
    
    # 根据指标类型确定最佳值
    if minimize:
        result['best'] = min(val_metrics)
    else:
        result['best'] = max(val_metrics)
    
    return result


def analyze_efficiency_metrics(log_data: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    分析效率指标
    
    参数:
        log_data: 日志数据
    
    返回:
        效率指标分析结果
    """
    results = {}
    
    # 提取效率指标
    step_times = extract_metric_values(log_data, 'metrics', 'step_time_ms')
    throughputs = extract_metric_values(log_data, 'metrics', 'throughput_per_s')
    memory_usage = extract_metric_values(log_data, 'metrics', 'max_cuda_mem_bytes')
    
    # 步骤时间统计
    if step_times:
        results.update({
            'avg_step_time_ms': float(np.mean(step_times)),
            'p95_step_time_ms': float(np.percentile(step_times, 95)),
            'min_step_time_ms': float(np.min(step_times)),
            'max_step_time_ms': float(np.max(step_times)),
        })
    
    # 吞吐量统计
    if throughputs:
        results.update({
            'avg_throughput_per_s': float(np.mean(throughputs)),
            'max_throughput_per_s': float(np.max(throughputs)),
            'min_throughput_per_s': float(np.min(throughputs)),
        })
    
    # 内存使用统计
    if memory_usage:
        results.update({
            'max_cuda_mem_bytes_peak': int(np.max(memory_usage)),
            'avg_cuda_mem_bytes': int(np.mean(memory_usage)),
        })
    
    return results


def analyze_training_statistics(log_data: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    分析训练统计信息
    
    参数:
        log_data: 日志数据
    
    返回:
        训练统计结果
    """
    results = {
        'total_training_steps': len(log_data),
    }
    
    # 损失统计
    losses = [entry.get('loss', 0) for entry in log_data if 'loss' in entry]
    if losses:
        results.update({
            'final_loss': losses[-1],
            'min_loss': min(losses),
            'avg_loss': float(np.mean(losses)),
            'loss_std': float(np.std(losses)),
            'initial_loss': losses[0],
        })
        
        # 损失改善情况
        if len(losses) > 1:
            loss_improvement = (losses[0] - losses[-1]) / losses[0] * 100
            results['loss_improvement_percent'] = loss_improvement
    
    # 学习率统计（如果记录了）
    learning_rates = extract_metric_values(log_data, 'metrics', 'learning_rate')
    if learning_rates:
        results.update({
            'initial_lr': learning_rates[0],
            'final_lr': learning_rates[-1],
            'min_lr': min(learning_rates),
            'max_lr': max(learning_rates),
        })
    
    return results


def extract_metric_values(log_data: List[Dict[str, Any]], parent_key: str, metric_key: str) -> List[float]:
    """
    从嵌套的metrics字典中提取指标值
    
    参数:
        log_data: 日志数据
        parent_key: 父级键名（如'metrics'）
        metric_key: 指标键名
    
    返回:
        指标值列表
    """
    values = []
    for entry in log_data:
        if parent_key in entry and isinstance(entry[parent_key], dict):
            metric_value = entry[parent_key].get(metric_key)
            if metric_value is not None:
                try:
                    values.append(float(metric_value))
                except (ValueError, TypeError):
                    continue
    return values


def compute_performance_summary(results: Dict[str, Any], task: str) -> Dict[str, str]:
    """
    生成性能摘要
    
    参数:
        results: 分析结果字典
        task: 任务类型
    
    返回:
        格式化的性能摘要
    """
    summary = {}
    
    if task == 'cifar100':
        if 'best_val_accuracy' in results:
            summary['主要指标'] = f"最佳准确率: {results['best_val_accuracy']:.2f}%"
        if 'final_val_accuracy' in results:
            summary['最终表现'] = f"最终准确率: {results['final_val_accuracy']:.2f}%"
            
    elif task == 'ptb':
        if 'best_val_perplexity' in results:
            summary['主要指标'] = f"最佳困惑度: {results['best_val_perplexity']:.2f}"
        if 'final_val_perplexity' in results:
            summary['最终表现'] = f"最终困惑度: {results['final_val_perplexity']:.2f}"
            
    elif task == 'creditcardfraud':
        if 'best_val_auc' in results:
            summary['主要指标'] = f"最佳AUC: {results['best_val_auc']:.2f}%"
        if 'final_val_auc' in results:
            summary['最终表现'] = f"最终AUC: {results['final_val_auc']:.2f}%"
    
    # 效率摘要
    if 'avg_step_time_ms' in results:
        summary['训练效率'] = f"平均步时: {results['avg_step_time_ms']:.1f}ms"
    
    if 'max_cuda_mem_bytes_peak' in results:
        mem_gb = results['max_cuda_mem_bytes_peak'] / (1024**3)
        summary['内存使用'] = f"峰值显存: {mem_gb:.1f}GB"
    
    return summary
