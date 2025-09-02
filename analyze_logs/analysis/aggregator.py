"""
多种子实验聚合分析模块

将多个种子（不同随机初始化）的实验结果聚合，
计算均值和标准差，生成统计摘要。
"""
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Any, Optional
from ..core.log_loader import load_log_data
from ..core.config_inference import load_config_from_path
from ..core.metadata_extractor import extract_experiment_metadata
from ..analysis.performance_analyzer import analyze_training_results


def aggregate_seeds(task: str, model_type: str, logs_root: str = ".") -> Optional[Path]:
    """
    聚合多个种子的实验结果
    
    参数:
        task: 任务名称（如'cifar100'）
        model_type: 模型类型（'life_NN'或'classic_NN'）
        logs_root: 日志根目录
    
    返回:
        聚合结果CSV文件路径，失败时返回None
    """
    print(f"开始聚合 {model_type} 在 {task} 任务上的多种子结果...")
    
    # 查找日志文件
    logs_dir = Path(logs_root) / f"{model_type}/experiments/{task}/logs"
    files = sorted(logs_dir.glob("training_data_*.json"))
    
    if not files:
        print(f"未找到聚合的日志文件: {logs_dir}")
        return None
    
    print(f"找到 {len(files)} 个种子文件")
    
    # 加载和分析每个种子的结果
    records = []
    for file_path in files:
        try:
            print(f"处理文件: {file_path}")
            
            # 加载数据
            data = load_log_data(str(file_path))
            if data is None:
                print(f"  跳过：无法加载日志数据")
                continue
            
            # 加载配置
            config, detected_model_type = load_config_from_path(str(file_path))
            if config is None:
                print(f"  跳过：无法加载配置文件")
                continue
            
            # 提取元数据和分析结果
            metadata = extract_experiment_metadata(str(file_path), config, model_type)
            results = analyze_training_results(data, metadata, model_type)
            
            # 合并记录
            record = {**metadata, **results}
            records.append(record)
            print(f"  ✅ 成功处理")
            
        except Exception as e:
            print(f"  ❌ 处理失败: {e}")
            continue
    
    if not records:
        print("没有有效的记录可供聚合")
        return None
    
    print(f"成功处理 {len(records)} 个种子的数据")
    
    # 创建DataFrame并计算统计
    df = pd.DataFrame.from_records(records)
    aggregated_stats = compute_aggregated_statistics(df)
    
    # 保存聚合结果
    output_file = save_aggregated_results(aggregated_stats, task, model_type)
    
    if output_file:
        print(f"聚合结果已保存到: {output_file}")
        print_aggregation_summary(aggregated_stats, task, model_type)
    
    return output_file


def compute_aggregated_statistics(df: pd.DataFrame) -> Dict[str, Any]:
    """
    计算聚合统计信息
    
    参数:
        df: 包含所有种子结果的DataFrame
    
    返回:
        聚合统计字典
    """
    # 识别数值列
    numeric_columns = [col for col in df.columns if pd.api.types.is_numeric_dtype(df[col])]
    
    # 计算统计量
    stats = df[numeric_columns].agg(['mean', 'std', 'min', 'max', 'count']).transpose()
    
    # 处理NaN值（标准差可能为NaN）
    stats['std'] = stats['std'].fillna(0.0)
    
    # 添加置信区间（假设正态分布）
    stats['ci_95_lower'] = stats['mean'] - 1.96 * stats['std'] / np.sqrt(stats['count'])
    stats['ci_95_upper'] = stats['mean'] + 1.96 * stats['std'] / np.sqrt(stats['count'])
    
    # 创建mean±std格式的字符串
    stats['mean_std'] = stats.apply(
        lambda row: f"{row['mean']:.4f}±{row['std']:.4f}", 
        axis=1
    )
    
    # 计算变异系数（CV）
    stats['cv'] = stats['std'] / stats['mean'].abs()
    stats['cv'] = stats['cv'].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    
    # 添加非数值列的统计（取众数）
    non_numeric_stats = {}
    for col in df.columns:
        if col not in numeric_columns and not df[col].empty:
            mode_value = df[col].mode()
            if not mode_value.empty:
                non_numeric_stats[col] = {
                    'mode': mode_value.iloc[0],
                    'unique_count': df[col].nunique(),
                    'total_count': len(df[col]),
                }
    
    return {
        'numeric_stats': stats,
        'non_numeric_stats': non_numeric_stats,
        'total_seeds': len(df),
        'experiment_summary': get_experiment_summary(df),
    }


def get_experiment_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """
    获取实验概况摘要
    
    参数:
        df: 实验数据DataFrame
    
    返回:
        实验摘要字典
    """
    summary = {
        'total_experiments': len(df),
        'experiment_names': df['experiment_name'].unique().tolist(),
        'model_types': df['model_type'].unique().tolist(),
        'tasks': df['task'].unique().tolist(),
    }
    
    # 添加种子范围
    if 'seed' in df.columns:
        seeds = df['seed'].dropna()
        if not seeds.empty:
            summary['seed_range'] = f"{seeds.min()}-{seeds.max()}"
            summary['seeds'] = sorted(seeds.unique())
    
    # 添加时间范围
    if 'timestamp' in df.columns:
        timestamps = pd.to_datetime(df['timestamp'], errors='coerce').dropna()
        if not timestamps.empty:
            summary['time_range'] = {
                'start': timestamps.min().strftime('%Y-%m-%d %H:%M:%S'),
                'end': timestamps.max().strftime('%Y-%m-%d %H:%M:%S'),
            }
    
    return summary


def save_aggregated_results(aggregated_stats: Dict[str, Any], task: str, model_type: str) -> Optional[Path]:
    """
    保存聚合结果到CSV文件
    
    参数:
        aggregated_stats: 聚合统计结果
        task: 任务名称
        model_type: 模型类型
    
    返回:
        输出文件路径
    """
    # 确定输出目录
    output_dir = Path("historical_data_analysis")
    if model_type == "life_NN":
        output_dir = output_dir / "life_NN_experiments"
    else:
        output_dir = output_dir / "classic_NN_experiments"
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 输出文件名
    output_file = output_dir / f"{task}_experiments_aggregated.csv"
    
    try:
        # 保存数值统计
        numeric_stats = aggregated_stats['numeric_stats']
        numeric_stats.to_csv(output_file, encoding="utf-8")
        
        # 保存详细摘要到单独文件
        summary_file = output_dir / f"{task}_aggregation_summary.json"
        import json
        with open(summary_file, 'w', encoding='utf-8') as f:
            # 处理不能JSON序列化的pandas对象
            summary_data = {
                'experiment_summary': aggregated_stats['experiment_summary'],
                'total_seeds': aggregated_stats['total_seeds'],
                'non_numeric_stats': aggregated_stats['non_numeric_stats'],
            }
            json.dump(summary_data, f, indent=2, ensure_ascii=False)
        
        print(f"详细摘要已保存到: {summary_file}")
        return output_file
        
    except Exception as e:
        print(f"保存聚合结果失败: {e}")
        return None


def print_aggregation_summary(aggregated_stats: Dict[str, Any], task: str, model_type: str) -> None:
    """
    打印聚合结果摘要
    
    参数:
        aggregated_stats: 聚合统计结果
        task: 任务名称
        model_type: 模型类型
    """
    print(f"\n{'='*60}")
    print(f"聚合摘要: {model_type} - {task}")
    print(f"{'='*60}")
    
    exp_summary = aggregated_stats['experiment_summary']
    print(f"实验数量: {exp_summary['total_experiments']}")
    
    if 'seeds' in exp_summary:
        print(f"种子范围: {exp_summary['seed_range']}")
    
    if 'time_range' in exp_summary:
        time_range = exp_summary['time_range']
        print(f"时间范围: {time_range['start']} - {time_range['end']}")
    
    # 显示关键性能指标
    stats = aggregated_stats['numeric_stats']
    
    key_metrics = []
    if task == 'cifar100':
        key_metrics = ['best_val_accuracy', 'final_val_accuracy', 'avg_step_time_ms']
    elif task == 'ptb':
        key_metrics = ['best_val_perplexity', 'final_val_perplexity', 'avg_step_time_ms']
    elif task == 'creditcardfraud':
        key_metrics = ['best_val_auc', 'final_val_auc', 'avg_step_time_ms']
    
    print(f"\n关键指标 (均值±标准差):")
    for metric in key_metrics:
        if metric in stats.index:
            mean_val = stats.loc[metric, 'mean']
            std_val = stats.loc[metric, 'std']
            print(f"  {metric}: {mean_val:.4f}±{std_val:.4f}")
    
    # LNN特有指标
    if model_type == "life_NN":
        lnn_metrics = ['overall_compression_rate', 'total_final_neurons']
        print(f"\nLNN特有指标:")
        for metric in lnn_metrics:
            if metric in stats.index:
                mean_val = stats.loc[metric, 'mean']
                std_val = stats.loc[metric, 'std']
                print(f"  {metric}: {mean_val:.4f}±{std_val:.4f}")


def compare_aggregated_results(life_nn_file: Path, classic_nn_file: Path, task: str) -> None:
    """
    比较LNN和经典NN的聚合结果
    
    参数:
        life_nn_file: LNN聚合结果文件
        classic_nn_file: 经典NN聚合结果文件
        task: 任务名称
    """
    try:
        lnn_stats = pd.read_csv(life_nn_file, index_col=0)
        classic_stats = pd.read_csv(classic_nn_file, index_col=0)
        
        print(f"\n{'='*60}")
        print(f"LNN vs 经典NN 对比 - {task}")
        print(f"{'='*60}")
        
        # 选择关键对比指标
        if task == 'cifar100':
            compare_metrics = ['best_val_accuracy', 'avg_step_time_ms', 'max_cuda_mem_bytes_peak']
        elif task == 'ptb':
            compare_metrics = ['best_val_perplexity', 'avg_step_time_ms', 'max_cuda_mem_bytes_peak']
        elif task == 'creditcardfraud':
            compare_metrics = ['best_val_auc', 'avg_step_time_ms', 'max_cuda_mem_bytes_peak']
        else:
            compare_metrics = ['avg_step_time_ms', 'max_cuda_mem_bytes_peak']
        
        for metric in compare_metrics:
            if metric in lnn_stats.index and metric in classic_stats.index:
                lnn_mean = lnn_stats.loc[metric, 'mean']
                lnn_std = lnn_stats.loc[metric, 'std']
                classic_mean = classic_stats.loc[metric, 'mean']
                classic_std = classic_stats.loc[metric, 'std']
                
                print(f"\n{metric}:")
                print(f"  LNN:     {lnn_mean:.4f}±{lnn_std:.4f}")
                print(f"  经典NN:  {classic_mean:.4f}±{classic_std:.4f}")
                
                # 计算相对改善
                if classic_mean != 0:
                    improvement = (lnn_mean - classic_mean) / abs(classic_mean) * 100
                    print(f"  改善:    {improvement:+.2f}%")
        
    except Exception as e:
        print(f"对比聚合结果失败: {e}")
