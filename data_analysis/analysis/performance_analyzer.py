"""
通用性能指标分析模块

分析训练日志中的性能指标，包括：
- 验证指标（准确率、困惑度、AUC等）
- 训练损失统计
- 效率指标（训练时间、吞吐量、内存使用）
- 根据任务类型自动选择合适的指标
- ✅ 新增：统计显著性检验和效应量分析
"""
import numpy as np
from typing import Dict, List, Any
from .enhanced_statistical_analyzer import EnhancedStatisticalAnalyzer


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
    
    # ✅ 新增：统计显著性分析（如果有多个种子的数据）
    statistical_results = analyze_statistical_significance(log_data, metadata, task)
    if statistical_results:
        results['statistical_analysis'] = statistical_results
    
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


def analyze_statistical_significance(log_data: List[Dict[str, Any]], 
                                   metadata: Dict[str, Any], 
                                   task: str) -> Dict[str, Any]:
    """
    ✅ 新增：分析统计显著性
    
    参数:
        log_data: 训练日志数据列表
        metadata: 实验元数据
        task: 任务类型
    
    返回:
        统计显著性分析结果
    """
    # 检查是否有多个种子的数据
    seeds = set()
    for entry in log_data:
        if 'seed' in entry:
            seeds.add(entry['seed'])
    
    if len(seeds) < 2:
        return {}  # 需要至少2个种子才能进行统计检验
    
    # 按种子分组数据
    seed_data = {}
    for seed in seeds:
        seed_entries = [entry for entry in log_data if entry.get('seed') == seed]
        if seed_entries:
            seed_data[f"seed_{seed}"] = seed_entries
    
    if len(seed_data) < 2:
        return {}
    
    # 创建统计分析器
    analyzer = EnhancedStatisticalAnalyzer(
        alpha=0.05,
        correction_method='holm',
        effect_size_methods=['cohens_d', 'hedges_g'],
        verbose=False  # 在批量分析时不输出详细信息
    )
    
    statistical_results = {}
    
    # 根据任务类型选择主要指标
    if task == 'language_modeling':
        primary_metrics = ['val_ppl', 'val_loss']
    elif task == 'classification':
        primary_metrics = ['val_acc', 'val_loss']
    elif task == 'binary_classification':
        primary_metrics = ['val_auc', 'val_f1', 'val_loss']
    else:
        primary_metrics = ['val_acc', 'val_loss']  # 默认
    
    # 分析每个主要指标
    for metric in primary_metrics:
        metric_values = {}
        
        # 提取每个种子的最终指标值
        for seed_name, entries in seed_data.items():
            values = []
            for entry in entries:
                if metric in entry:
                    values.append(entry[metric])
            
            if values:
                # 使用最后几个值的平均值作为最终性能
                final_values = values[-3:] if len(values) >= 3 else values
                metric_values[seed_name] = final_values
        
        # 如果有足够的数据，进行统计检验
        if len(metric_values) >= 2 and all(len(vals) > 0 for vals in metric_values.values()):
            try:
                # 比较不同种子的性能
                comparison_result = analyzer.compare_groups(
                    data=metric_values,
                    metric_name=metric,
                    paired=False
                )
                
                statistical_results[metric] = {
                    'comparison_result': comparison_result,
                    'summary': _summarize_statistical_result(comparison_result)
                }
                
            except Exception as e:
                statistical_results[metric] = {
                    'error': str(e),
                    'summary': f"统计分析失败: {str(e)}"
                }
    
    # 添加整体统计摘要
    if statistical_results:
        statistical_results['overall_summary'] = _generate_overall_statistical_summary(statistical_results)
    
    return statistical_results


def _summarize_statistical_result(comparison_result: Dict[str, Any]) -> Dict[str, str]:
    """
    总结统计检验结果
    
    参数:
        comparison_result: 比较结果
    
    返回:
        结果摘要
    """
    summary = {}
    
    # 基本信息
    stats_result = comparison_result.get('statistical_results', {})
    summary['test_method'] = stats_result.get('test_description', '未知检验')
    summary['p_value'] = f"{stats_result.get('p_value', 0):.6f}"
    summary['significant'] = "是" if stats_result.get('significant', False) else "否"
    summary['significance_level'] = stats_result.get('significance_level', '不显著')
    
    # 效应量信息
    effect_sizes = comparison_result.get('effect_sizes', {})
    if effect_sizes:
        effect_summaries = []
        for effect_name, effect_data in effect_sizes.items():
            if isinstance(effect_data, dict):
                value = effect_data.get('value', 0)
                magnitude = effect_data.get('magnitude', '未知')
                effect_summaries.append(f"{effect_name}={value:.3f}({magnitude})")
        
        if effect_summaries:
            summary['effect_sizes'] = "; ".join(effect_summaries)
    
    # 解释
    interpretation = comparison_result.get('interpretation', {})
    summary['interpretation'] = interpretation.get('practical_significance', '无解释')
    
    return summary


def _generate_overall_statistical_summary(statistical_results: Dict[str, Any]) -> Dict[str, Any]:
    """
    生成整体统计摘要
    
    参数:
        statistical_results: 所有指标的统计结果
    
    返回:
        整体摘要
    """
    summary = {
        'total_metrics_analyzed': 0,
        'significant_metrics': 0,
        'large_effect_metrics': 0,
        'recommendations': []
    }
    
    for metric, result in statistical_results.items():
        if metric == 'overall_summary':
            continue
            
        summary['total_metrics_analyzed'] += 1
        
        # 检查显著性
        comparison = result.get('comparison_result', {})
        stats_result = comparison.get('statistical_results', {})
        
        if stats_result.get('significant', False):
            summary['significant_metrics'] += 1
        
        # 检查效应量
        effect_sizes = comparison.get('effect_sizes', {})
        has_large_effect = any(
            isinstance(effect_data, dict) and 
            effect_data.get('magnitude') in ['大', '中等']
            for effect_data in effect_sizes.values()
        )
        
        if has_large_effect:
            summary['large_effect_metrics'] += 1
    
    # 生成建议
    if summary['significant_metrics'] == 0:
        summary['recommendations'].append("所有指标均无显著差异，模型性能稳定")
    elif summary['significant_metrics'] == summary['total_metrics_analyzed']:
        summary['recommendations'].append("所有指标均有显著差异，需要进一步分析原因")
    else:
        summary['recommendations'].append(
            f"{summary['significant_metrics']}/{summary['total_metrics_analyzed']} "
            f"个指标有显著差异，建议关注差异较大的指标"
        )
    
    if summary['large_effect_metrics'] > 0:
        summary['recommendations'].append(
            f"检测到{summary['large_effect_metrics']}个指标有大/中等效应量，"
            f"差异具有实际意义"
        )
    else:
        summary['recommendations'].append("所有差异的效应量较小，实际意义有限")
    
    return summary
