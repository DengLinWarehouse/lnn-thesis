"""
训练日志分析和可视化工具

这个脚本是项目的核心分析工具，用于处理和分析生命神经网络（LNN）和经典神经网络的训练日志。
提供了完整的实验数据管理、分析和可视化功能。

主要功能：
1. 日志数据加载和解析：支持JSON格式的训练日志
2. 配置文件自动推断：根据日志路径自动加载对应的YAML配置
3. 实验元数据提取：提取训练配置、模型参数、数据集信息等
4. 性能指标分析：计算准确率、损失、效率指标等统计信息
5. LNN特有分析：神经元数量变化、生命值统计、压缩率等
6. 历史数据管理：自动保存到CSV文件，支持增量更新
7. 可视化图表：生成训练曲线、LNN结构变化图等
8. 批量处理：支持多实验、多种子的批量分析

核心特性：
- 智能CSV表头管理：自动检测和升级表头，支持向后兼容
- 多种子聚合：计算多次运行的均值和标准差
- 容错处理：文件占用时自动回退，损坏文件自动备份
- 灵活的分析模式：单一实验、批量分析、种子聚合等

使用方式：
- 默认模式：python analyze_logs.py
- 批量分析：python analyze_logs.py --batch
- 单一实验：python analyze_logs.py --single
- 种子聚合：python analyze_logs.py --aggregate-seeds

这个工具是实验数据管理和分析的核心，确保所有实验结果都能被正确记录和分析。
"""

import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd  # 用于写入CSV
import csv
import yaml
from pathlib import Path
from datetime import datetime
import os

def load_log_data(filepath):
    """
    加载 JSON 格式的训练日志数据。
    """
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        print(f"成功加载日志文件: {filepath}")
        print(f"数据条目数: {len(data)}")
        return data
    except FileNotFoundError:
        print(f"错误：文件未找到 - {filepath}")
        return None
    except json.JSONDecodeError:
        print(f"错误：无法解析 JSON 文件 - {filepath}")
        return None

def load_config_from_path(log_path):
    """
    根据日志路径推断并加载对应的配置文件
    """
    log_path = Path(log_path)
    
    # 推断实验类型和任务
    if "life_NN" in str(log_path):
        model_type = "life_NN"
        config_base_dir = Path("life_NN/configs")
    elif "classic_NN" in str(log_path):
        model_type = "classic_NN"
        config_base_dir = Path("classic_NN/configs")
    else:
        print(f"无法从路径推断模型类型: {log_path}")
        return None, None
    
    # 推断任务类型
    if "cifar100" in str(log_path):
        task = "cifar100"
    elif "ptb" in str(log_path):
        task = "ptb"
    elif "credit" in str(log_path):
        task = "creditcardfraud"
    else:
        print(f"无法从路径推断任务类型: {log_path}")
        return None, None
    
    # 尝试加载配置文件
    config_file = config_base_dir / f"{task}.yaml"
    try:
        with open(config_file, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        print(f"成功加载配置文件: {config_file}")
        return config, model_type
    except FileNotFoundError:
        print(f"配置文件未找到: {config_file}")
        return None, model_type

def ensure_historical_data_dirs():
    """
    确保历史数据分析目录存在
    """
    base_dir = Path("historical_data_analysis")
    life_nn_dir = base_dir / "life_NN_experiments"
    classic_nn_dir = base_dir / "classic_NN_experiments"
    
    life_nn_dir.mkdir(parents=True, exist_ok=True)
    classic_nn_dir.mkdir(parents=True, exist_ok=True)
    
    return life_nn_dir, classic_nn_dir

def extract_experiment_metadata(log_path, config, model_type):
    """
    提取实验元数据信息
    """
    log_path = Path(log_path)
    
    # 基础信息
    metadata = {
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'experiment_name': config.get('experiment', 'unknown') if config else 'unknown',
        'model_type': model_type,
        'log_path': str(log_path),
    }
    
    # 从日志路径推断任务类型
    if "cifar100" in str(log_path):
        metadata['task'] = 'cifar100'
    elif "ptb" in str(log_path):
        metadata['task'] = 'ptb'
    elif "credit" in str(log_path):
        metadata['task'] = 'creditcardfraud'
    else:
        metadata['task'] = 'unknown'
    
    # 从文件名中尽力解析 seed（training_data_<seed>.json）
    try:
        name = log_path.name
        if 'training_data_' in name and name.endswith('.json'):
            seed_str = name.replace('training_data_', '').replace('.json', '')
            metadata['seed'] = int(seed_str)
    except Exception:
        pass

    if config:
        # 训练配置
        train_config = config.get('train', {})
        metadata.update({
            'epochs': train_config.get('epochs', 0),
            'batch_size': train_config.get('batch_size', 0),
            'learning_rate': train_config.get('optimizer', {}).get('lr', 0),
            'weight_decay': train_config.get('optimizer', {}).get('weight_decay', 0),
            'optimizer': train_config.get('optimizer', {}).get('name', 'unknown'),
            'scheduler': train_config.get('scheduler', {}).get('name', 'none'),
            'amp_enabled': train_config.get('amp', False),
        })
        
        # 模型配置
        model_config = config.get('model', {})
        metadata.update({
            'backbone': model_config.get('backbone', 'unknown'),
            'head_type': model_config.get('head', {}).get('type', 'unknown'),
            'model_layers': str(model_config.get('head', {}).get('layers', [])),
        })
        
        # LNN特有配置
        if model_type == "life_NN":
            lnn_config = config.get('lnn', {})
            metadata.update({
                'life_decay': lnn_config.get('life_decay', 0),
                'death_threshold': lnn_config.get('death_threshold', 0),
                'kill_fraction_max': lnn_config.get('kill_fraction_max', 0),
                'surgery_interval_steps': lnn_config.get('surgery_interval_steps', 0),
                'regrow_enabled': lnn_config.get('regrow', {}).get('enabled', False),
                'per_layer_fraction': lnn_config.get('regrow', {}).get('per_layer_fraction', 0),
                'max_new_total': lnn_config.get('regrow', {}).get('max_new_total', 0),
            })
        
        # 数据集配置
        dataset_config = config.get('dataset', {})
        metadata.update({
            'dataset_name': dataset_config.get('name', 'unknown'),
            'num_classes': dataset_config.get('num_classes', 0),
        })
    
    return metadata

def analyze_training_results(log_data, metadata, model_type):
    """
    分析训练结果，提取关键统计信息
    """
    if not log_data:
        return {}
    
    # 基本性能指标 - 根据任务类型选择合适的验证指标
    task = metadata.get('task', 'unknown')
    
    if task == 'cifar100':
        # CIFAR-100使用Top-1准确率
        val_metric_key = 'val_top1'
        epochs_with_val = [entry['epoch'] + 1 for entry in log_data if val_metric_key in entry and entry[val_metric_key] != -1.0]
        val_metrics = [entry[val_metric_key] * 100 for entry in log_data if val_metric_key in entry and entry[val_metric_key] != -1.0]
        metric_name = 'accuracy'
    elif task == 'ptb':
        # PTB使用困惑度（越小越好）
        val_metric_key = 'val_ppl'
        epochs_with_val = [entry['epoch'] + 1 for entry in log_data if val_metric_key in entry and entry[val_metric_key] != -1.0]
        val_metrics = [entry[val_metric_key] for entry in log_data if val_metric_key in entry and entry[val_metric_key] != -1.0]
        metric_name = 'perplexity'
    elif task == 'creditcardfraud':
        # CreditCardFraud使用AUC
        val_metric_key = 'val_auc'
        epochs_with_val = [entry['epoch'] + 1 for entry in log_data if val_metric_key in entry and entry[val_metric_key] != -1.0]
        val_metrics = [entry[val_metric_key] * 100 for entry in log_data if val_metric_key in entry and entry[val_metric_key] != -1.0]
        metric_name = 'auc'
    else:
        # 默认尝试val_top1
        val_metric_key = 'val_top1'
        epochs_with_val = [entry['epoch'] + 1 for entry in log_data if val_metric_key in entry and entry[val_metric_key] != -1.0]
        val_metrics = [entry[val_metric_key] * 100 for entry in log_data if val_metric_key in entry and entry[val_metric_key] != -1.0]
        metric_name = 'accuracy'
    
    losses = [entry['loss'] for entry in log_data]
    
    # 效率指标（若存在metrics）
    step_ms = [entry.get('metrics', {}).get('step_time_ms') for entry in log_data if 'metrics' in entry and entry['metrics'].get('step_time_ms') is not None]
    thr = [entry.get('metrics', {}).get('throughput_per_s') for entry in log_data if 'metrics' in entry and entry['metrics'].get('throughput_per_s') is not None]
    max_mem = [entry.get('metrics', {}).get('max_cuda_mem_bytes') for entry in log_data if 'metrics' in entry and entry['metrics'].get('max_cuda_mem_bytes') is not None]

    # 根据任务类型调整结果字段名称
    if task == 'ptb':
        # PTB任务：困惑度越小越好
        results = {
            'total_training_steps': len(log_data),
            'total_epochs_with_validation': len(epochs_with_val),
            'final_val_perplexity': val_metrics[-1] if val_metrics else 0,
            'best_val_perplexity': min(val_metrics) if val_metrics else 0,  # 困惑度越小越好
            'avg_val_perplexity': np.mean(val_metrics) if val_metrics else 0,
            'final_loss': losses[-1] if losses else 0,
            'min_loss': min(losses) if losses else 0,
            'avg_loss': np.mean(losses) if losses else 0,
            # 效率指标聚合
            'avg_step_time_ms': float(np.mean(step_ms)) if step_ms else '',
            'p95_step_time_ms': float(np.percentile(step_ms, 95)) if step_ms else '',
            'avg_throughput_per_s': float(np.mean(thr)) if thr else '',
            'max_cuda_mem_bytes_peak': int(np.max(max_mem)) if max_mem else '',
        }
    elif task == 'creditcardfraud':
        # CreditCardFraud任务：AUC越大越好
        results = {
            'total_training_steps': len(log_data),
            'total_epochs_with_validation': len(epochs_with_val),
            'final_val_auc': val_metrics[-1] if val_metrics else 0,
            'best_val_auc': max(val_metrics) if val_metrics else 0,
            'avg_val_auc': np.mean(val_metrics) if val_metrics else 0,
            'final_loss': losses[-1] if losses else 0,
            'min_loss': min(losses) if losses else 0,
            'avg_loss': np.mean(losses) if losses else 0,
            # 效率指标聚合
            'avg_step_time_ms': float(np.mean(step_ms)) if step_ms else '',
            'p95_step_time_ms': float(np.percentile(step_ms, 95)) if step_ms else '',
            'avg_throughput_per_s': float(np.mean(thr)) if thr else '',
            'max_cuda_mem_bytes_peak': int(np.max(max_mem)) if max_mem else '',
        }
    else:
        # CIFAR-100和其他任务：准确率越大越好
        results = {
            'total_training_steps': len(log_data),
            'total_epochs_with_validation': len(epochs_with_val),
            'final_val_accuracy': val_metrics[-1] if val_metrics else 0,
            'best_val_accuracy': max(val_metrics) if val_metrics else 0,
            'avg_val_accuracy': np.mean(val_metrics) if val_metrics else 0,
            'final_loss': losses[-1] if losses else 0,
            'min_loss': min(losses) if losses else 0,
            'avg_loss': np.mean(losses) if losses else 0,
            # 效率指标聚合
            'avg_step_time_ms': float(np.mean(step_ms)) if step_ms else '',
            'p95_step_time_ms': float(np.percentile(step_ms, 95)) if step_ms else '',
            'avg_throughput_per_s': float(np.mean(thr)) if thr else '',
            'max_cuda_mem_bytes_peak': int(np.max(max_mem)) if max_mem else '',
        }
    
    # LNN特有分析
    if model_type == "life_NN":
        # 获取LNN统计信息
        lnn_entries = [entry for entry in log_data if 'lnn_stats' in entry and entry['lnn_stats']]
        
        if lnn_entries:
            # 查找所有层
            fc_layers = []
            for entry in lnn_entries:
                for key in entry['lnn_stats'].keys():
                    if '_out_features' in key:
                        layer_name = key.split('_')[0]
                        if layer_name not in fc_layers:
                            fc_layers.append(layer_name)
            
            fc_layers.sort()
            
            # 分析每层的变化
            for fc_layer in fc_layers:
                out_features_key = f'{fc_layer}_out_features'
                life_mean_key = f'{fc_layer}_life_mean'
                life_std_key = f'{fc_layer}_life_std'
                
                out_features = [entry['lnn_stats'][out_features_key] 
                               for entry in lnn_entries 
                               if out_features_key in entry['lnn_stats']]
                
                life_means = [entry['lnn_stats'][life_mean_key] 
                             for entry in lnn_entries 
                             if life_mean_key in entry['lnn_stats']]
                
                life_stds = [entry['lnn_stats'][life_std_key] 
                            for entry in lnn_entries 
                            if life_std_key in entry['lnn_stats']]
                
                if out_features:
                    results.update({
                        f'{fc_layer}_initial_neurons': out_features[0],
                        f'{fc_layer}_final_neurons': out_features[-1],
                        f'{fc_layer}_min_neurons': min(out_features),
                        f'{fc_layer}_max_neurons': max(out_features),
                        f'{fc_layer}_neuron_reduction_rate': (out_features[0] - out_features[-1]) / out_features[0] * 100 if out_features[0] > 0 else 0,
                        f'{fc_layer}_avg_life_mean': np.mean(life_means) if life_means else 0,
                        f'{fc_layer}_final_life_mean': life_means[-1] if life_means else 0,
                        f'{fc_layer}_avg_life_std': np.mean(life_stds) if life_stds else 0,
                        f'{fc_layer}_final_life_std': life_stds[-1] if life_stds else 0,
                    })
            
            # 整体压缩统计
            initial_total = sum(results.get(f'{layer}_initial_neurons', 0) for layer in fc_layers)
            final_total = sum(results.get(f'{layer}_final_neurons', 0) for layer in fc_layers)
            
            results.update({
                'total_initial_neurons': initial_total,
                'total_final_neurons': final_total,
                'overall_compression_rate': (initial_total - final_total) / initial_total * 100 if initial_total > 0 else 0,
                'lnn_layers_analyzed': len(fc_layers),
            })
    
    return results

def save_to_historical_csv(metadata, results, model_type):
    """
    将实验结果追加保存到历史CSV文件中
    """
    # 确保目录存在
    life_nn_dir, classic_nn_dir = ensure_historical_data_dirs()
    
    # 选择目标目录和文件
    if model_type == "life_NN":
        target_dir = life_nn_dir
        csv_file = target_dir / f"{metadata['task']}_experiments.csv"
    else:
        target_dir = classic_nn_dir
        csv_file = target_dir / f"{metadata['task']}_experiments.csv"
    
    # 合并元数据和结果
    full_data = {**metadata, **results}
    
    # 检查CSV文件是否存在
    file_exists = csv_file.exists()

    # 若已存在，验证首行是否为有效表头；否则做自愈（备份并写入正确表头）
    if file_exists:
        try:
            with open(csv_file, 'r', encoding='utf-8') as fr:
                first_line = fr.readline().strip()
            # 简单判断：应包含逗号且至少包含一个基准字段名
            header_ok = (',' in first_line) and any(col in first_line for col in ['timestamp', 'experiment_name', 'model_type'])
            if not header_ok:
                bak = csv_file.with_suffix('.bak_' + datetime.now().strftime('%Y%m%d_%H%M%S') + '.csv')
                os.replace(csv_file, bak)
                print(f"检测到损坏/缺失表头的CSV，已备份为: {bak}；将重建文件并写入正确表头")
                file_exists = False
        except Exception:
            # 读失败则按无表头处理
            file_exists = False
    
    # 定义CSV列顺序 - 根据任务类型调整
    base_columns = [
        'timestamp', 'experiment_name', 'model_type', 'task', 'log_path',
        'seed',
        # 配置参数
        'epochs', 'batch_size', 'learning_rate', 'weight_decay', 'optimizer', 'scheduler', 'amp_enabled',
        'backbone', 'head_type', 'model_layers', 'dataset_name', 'num_classes',
        # 训练结果 - 基础指标
        'total_training_steps', 'total_epochs_with_validation', 'final_loss', 'min_loss', 'avg_loss',
        # 效率指标
        'avg_step_time_ms', 'p95_step_time_ms', 'avg_throughput_per_s', 'max_cuda_mem_bytes_peak',
    ]
    
    # 根据任务类型添加特定的验证指标列
    task = metadata.get('task', 'unknown')
    if task == 'ptb':
        # PTB任务的困惑度指标
        task_specific_columns = ['final_val_perplexity', 'best_val_perplexity', 'avg_val_perplexity']
    elif task == 'creditcardfraud':
        # CreditCardFraud任务的AUC指标
        task_specific_columns = ['final_val_auc', 'best_val_auc', 'avg_val_auc']
    else:
        # CIFAR-100和其他任务的准确率指标
        task_specific_columns = ['final_val_accuracy', 'best_val_accuracy', 'avg_val_accuracy']
    
    # 在基础列中插入任务特定列（在final_loss之前）
    insert_index = base_columns.index('final_loss')
    base_columns = base_columns[:insert_index] + task_specific_columns + base_columns[insert_index:]
    
    # LNN特有列
    lnn_columns = [
        'life_decay', 'death_threshold', 'kill_fraction_max', 'surgery_interval_steps', 
        'regrow_enabled', 'per_layer_fraction', 'max_new_total',
        'total_initial_neurons', 'total_final_neurons', 'overall_compression_rate', 'lnn_layers_analyzed',
    ]
    
    # 动态检测LNN层分析列
    layer_columns = []
    for key in full_data.keys():
        if any(suffix in key for suffix in ['_initial_neurons', '_final_neurons', '_neuron_reduction_rate', 
                                           '_avg_life_mean', '_final_life_mean', '_avg_life_std', '_final_life_std']):
            if key not in layer_columns:
                layer_columns.append(key)
    
    layer_columns.sort()
    
    # 组合所有列
    if model_type == "life_NN":
        all_columns = base_columns + lnn_columns + layer_columns
    else:
        all_columns = base_columns
    
    # 如果文件不存在，写入表头
    try:
        with open(csv_file, 'a', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=all_columns)
            if not file_exists:
                writer.writeheader()
                print(f"创建新的CSV文件: {csv_file}")
            row_data = {col: full_data.get(col, '') for col in all_columns}
            writer.writerow(row_data)
            print(f"实验数据已追加到: {csv_file}")
    except PermissionError:
        # 当文件被占用或权限不足时，回退写入到带时间戳的临时文件，避免中断流程
        ts = datetime.now().strftime('%Y%m%d_%H%M%S')
        fallback = csv_file.with_name(csv_file.stem + f"_{ts}.csv")
        with open(fallback, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=all_columns)
            writer.writeheader()
            row_data = {col: full_data.get(col, '') for col in all_columns}
            writer.writerow(row_data)
        print(f"CSV 文件被占用，已回退写入: {fallback}")
    else:
        # 若文件存在且表头有效，但缺少新列，执行无损升级：备份旧CSV并重建包含并集表头
        try:
            with open(csv_file, 'r', encoding='utf-8') as fr:
                reader = csv.reader(fr)
                existing_header = next(reader)
                existing_rows = list(csv.DictReader(open(csv_file, 'r', encoding='utf-8')))
        except Exception:
            existing_header = []
            existing_rows = []

        missing_cols = [c for c in all_columns if c not in existing_header]
        if existing_header and missing_cols:
            # 保持原列顺序，在末尾追加缺失列
            upgraded_header = existing_header + missing_cols
            bak = csv_file.with_suffix('.bak_' + datetime.now().strftime('%Y%m%d_%H%M%S') + '.csv')
            os.replace(csv_file, bak)
            with open(csv_file, 'w', newline='', encoding='utf-8') as fw:
                writer = csv.DictWriter(fw, fieldnames=upgraded_header)
                writer.writeheader()
                for row in existing_rows:
                    # 将旧行映射到新列，缺失列填空
                    writer.writerow({col: row.get(col, '') for col in upgraded_header})
                # 写入当前行（确保包含新列）
                writer.writerow({col: full_data.get(col, '') for col in upgraded_header})
            print(f"CSV 表头已升级，备份旧文件至: {bak}")
    
    return csv_file

def analyze_and_plot(lnn_log_path, classic_log_path=None, save_csv=True):
    """
    分析并绘制 LNN 模型和经典神经网络模型的训练日志，并可选择保存到CSV。
    
    Args:
        lnn_log_path: LNN训练日志路径
        classic_log_path: 经典NN训练日志路径（可选）
        save_csv: 是否保存结果到CSV文件
    """
    print("="*80)
    print("开始分析训练日志...")
    print("="*80)
    
    # 支持成组加载（同目录下的多 seeds，如 training_data_0..4.json）
    def _expand_group(path_str):
        p = Path(path_str)
        if p.exists() and p.is_file():
            # 同目录下所有 training_data_*.json
            return sorted(p.parent.glob('training_data_*.json'))
        # 若传入的是模式或目录，不存在也可作为模式处理
        return sorted(Path().glob(path_str))

    lnn_files = _expand_group(lnn_log_path)
    if not lnn_files:
        print(f"未找到 LNN 日志文件: {lnn_log_path}")
        return

    classic_files = []
    if classic_log_path:
        classic_files = _expand_group(classic_log_path)
    
    # 提取实验元数据和分析结果
    if save_csv:
        print("\n正在提取实验配置和结果...")
        # LNN 多文件
        for lf in lnn_files:
            lnn_data = load_log_data(str(lf))
            if lnn_data is None:
                continue
            lnn_config, lnn_model_type = load_config_from_path(str(lf))
            lnn_metadata = extract_experiment_metadata(str(lf), lnn_config, lnn_model_type)
            lnn_results = analyze_training_results(lnn_data, lnn_metadata, lnn_model_type)
            lnn_csv_file = save_to_historical_csv(lnn_metadata, lnn_results, lnn_model_type)
            print(f"LNN实验结果已保存: {lnn_csv_file}")
        # Classic 多文件
        for cf in classic_files:
            classic_data = load_log_data(str(cf))
            if classic_data is None:
                continue
            classic_config, classic_model_type = load_config_from_path(str(cf))
            classic_metadata = extract_experiment_metadata(str(cf), classic_config, classic_model_type)
            classic_results = analyze_training_results(classic_data, classic_metadata, classic_model_type)
            classic_csv_file = save_to_historical_csv(classic_metadata, classic_results, classic_model_type)
            print(f"经典NN实验结果已保存: {classic_csv_file}")
        
        print("\n历史数据保存完成！")
    
    print("\n开始生成可视化图表...")

    # 仅用第一个 LNN 文件绘图（保持输出简洁）；如需叠加所有曲线可迭代 lnn_files
    lnn_data_first = load_log_data(str(lnn_files[0]))
    epochs_lnn = [entry['epoch'] + 1 for entry in lnn_data_first if 'val_top1' in entry and entry['val_top1'] != -1.0]
    val_top1_lnn = [entry['val_top1'] * 100 for entry in lnn_data_first if 'val_top1' in entry and entry['val_top1'] != -1.0]
    loss_lnn = [entry['loss'] for entry in lnn_data_first]

    plt.figure(figsize=(15, 6))

    # Plot Validation Top-1 Accuracy
    plt.subplot(1, 2, 1)
    plt.plot(epochs_lnn, val_top1_lnn, label='LNN Val Top-1 Accuracy')
    if classic_files:
        classic_first = load_log_data(str(classic_files[0]))
        epochs_classic = [entry['epoch'] + 1 for entry in classic_first if 'val_top1' in entry and entry['val_top1'] != -1.0]
        val_top1_classic = [entry['val_top1'] * 100 for entry in classic_first if 'val_top1' in entry and entry['val_top1'] != -1.0]
        plt.plot(epochs_classic, val_top1_classic, label='Classic NN Val Top-1 Accuracy')
    plt.title('Validation Top-1 Accuracy over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Top-1 Accuracy (%)')
    plt.legend()
    plt.grid(True)

    # Plot Training Loss
    plt.subplot(1, 2, 2)
    plt.plot([i for i in range(len(loss_lnn))], loss_lnn, label='LNN Training Loss', alpha=0.8)
    if classic_files:
        loss_classic = [entry['loss'] for entry in classic_first]
        plt.plot([i for i in range(len(loss_classic))], loss_classic, label='Classic NN Training Loss', alpha=0.8)
    plt.title('Training Loss over Steps')
    plt.xlabel('Step')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    try:
        plt.show()
    except Exception:
        # 在无图形界面环境下不抛异常
        pass

    # Prepare for statistical summary
    summary_data = {
        "lnn_model": {},
        "classic_nn_model": {}
    }

    # Calculate LNN stats
    if lnn_data_first:
        summary_data["lnn_model"]["total_log_entries"] = len(lnn_data_first)
        if val_top1_lnn:
            summary_data["lnn_model"]["final_val_top1_accuracy"] = val_top1_lnn[-1]
            summary_data["lnn_model"]["best_val_top1_accuracy"] = max(val_top1_lnn)
            summary_data["lnn_model"]["avg_val_top1_accuracy"] = np.mean(val_top1_lnn).item()
        if loss_lnn:
            summary_data["lnn_model"]["final_loss"] = loss_lnn[-1]
            summary_data["lnn_model"]["min_loss"] = min(loss_lnn)
            summary_data["lnn_model"]["avg_loss"] = np.mean(loss_lnn).item()

        # LNN Specific Stats (if available)
        lnn_stats_epochs = [entry['epoch'] + 1 for entry in lnn_data if 'lnn_stats' in entry and entry['lnn_stats']]
        if lnn_stats_epochs:
            print("\n--- LNN Specific Stats ---")
            # Collect LNN stats for plotting
            fc_layers = sorted(list(set([k.split('_')[0] for entry in lnn_data if 'lnn_stats' in entry for k in entry['lnn_stats'].keys() if '_out_features' in k]))) # Dynamically find fc layers
            
            for i, fc_layer in enumerate(fc_layers):
                out_features = [entry['lnn_stats'][f'{fc_layer}_out_features'] for entry in lnn_data if 'lnn_stats' in entry and f'{fc_layer}_out_features' in entry['lnn_stats']]
                life_mean = [entry['lnn_stats'][f'{fc_layer}_life_mean'] for entry in lnn_data if 'lnn_stats' in entry and f'{fc_layer}_life_mean' in entry['lnn_stats']]
                life_std = [entry['lnn_stats'][f'{fc_layer}_life_std'] for entry in lnn_data if 'lnn_stats' in entry and f'{fc_layer}_life_std' in entry['lnn_stats']]
                
                if out_features:
                    summary_data["lnn_model"][f'{fc_layer}_initial_out_features'] = out_features[0]
                    summary_data["lnn_model"][f'{fc_layer}_final_out_features'] = out_features[-1]
                    summary_data["lnn_model"][f'{fc_layer}_min_out_features'] = min(out_features)
                    summary_data["lnn_model"][f'{fc_layer}_max_out_features'] = max(out_features)
                    summary_data["lnn_model"][f'{fc_layer}_avg_life_mean'] = np.mean(life_mean).item()
                    summary_data["lnn_model"][f'{fc_layer}_final_life_mean'] = life_mean[-1]
                    summary_data["lnn_model"][f'{fc_layer}_avg_life_std'] = np.mean(life_std).item()
                    summary_data["lnn_model"][f'{fc_layer}_final_life_std'] = life_std[-1]

                    # Plot Out Features
                    plt.subplot(len(fc_layers), 3, i*3 + 1)
                    plt.plot(lnn_stats_epochs[:len(out_features)], out_features, label=f'{fc_layer} Out Features')
                    plt.title(f'{fc_layer} Out Features')
                    plt.xlabel('Epoch')
                    plt.ylabel('Number of Neurons')
                    plt.grid(True)
                    plt.legend()

                    # Plot Life Mean
                    plt.subplot(len(fc_layers), 3, i*3 + 2)
                    plt.plot(lnn_stats_epochs[:len(life_mean)], life_mean, label=f'{fc_layer} Life Mean')
                    plt.title(f'{fc_layer} Life Mean')
                    plt.xlabel('Epoch')
                    plt.ylabel('Average Life Score')
                    plt.grid(True)
                    plt.legend()

                    # Plot Life Std
                    plt.subplot(len(fc_layers), 3, i*3 + 3)
                    plt.plot(lnn_stats_epochs[:len(life_std)], life_std, label=f'{fc_layer} Life Std')
                    plt.title(f'{fc_layer} Life Std')
                    plt.xlabel('Epoch')
                    plt.ylabel('Life Score Std Dev')
                    plt.grid(True)
                    plt.legend()

            plt.tight_layout(rect=[0, 0.03, 1, 0.95]) # Adjust layout to prevent title overlap
            plt.show()
        else:
            print("LNN specific stats not found in log data.")
    else:
        print("LNN log data not available for statistical analysis.")

    # Calculate Classic NN stats
    if classic_files:
        summary_data["classic_nn_model"]["total_log_entries"] = len(classic_first)
        epochs_classic = [entry['epoch'] + 1 for entry in classic_first if 'val_top1' in entry and entry['val_top1'] != -1.0]
        val_top1_classic = [entry['val_top1'] * 100 for entry in classic_first if 'val_top1' in entry and entry['val_top1'] != -1.0]
        loss_classic = [entry['loss'] for entry in classic_first]

        if val_top1_classic:
            summary_data["classic_nn_model"]["final_val_top1_accuracy"] = val_top1_classic[-1]
            summary_data["classic_nn_model"]["best_val_top1_accuracy"] = max(val_top1_classic)
            summary_data["classic_nn_model"]["avg_val_top1_accuracy"] = np.mean(val_top1_classic).item()
        if loss_classic:
            summary_data["classic_nn_model"]["final_loss"] = loss_classic[-1]
            summary_data["classic_nn_model"]["min_loss"] = min(loss_classic)
            summary_data["classic_nn_model"]["avg_loss"] = np.mean(loss_classic).item()
    else:
        print("Classic NN log data not available for statistical analysis.")

    # Save and print summary data
    summary_filepath = Path(lnn_log_path).parent / "analysis_summary.json"
    with open(summary_filepath, 'w', encoding='utf-8') as f:
        json.dump(summary_data, f, indent=4)
    print(f"\n统计摘要已保存至: {summary_filepath}")
    print("\n--- 统计分析摘要 ---")
    print(json.dumps(summary_data, indent=4))


def analyze_multiple_experiments(base_patterns, save_csv=True):
    """
    批量分析多个实验的日志文件
    
    Args:
        base_patterns: 基础路径模式列表，用于查找日志文件
        save_csv: 是否保存到CSV
    """
    print("="*80)
    print("批量分析多个实验...")
    print("="*80)
    
    analyzed_count = 0
    
    for pattern in base_patterns:
        log_files = list(Path().glob(pattern))
        
        print(f"\n在模式 '{pattern}' 下找到 {len(log_files)} 个日志文件")
        
        for log_file in log_files:
            try:
                print(f"\n处理文件: {log_file}")
                config, model_type = load_config_from_path(str(log_file))
                
                if config is None:
                    print(f"  跳过（无法加载配置）: {log_file}")
                    continue
                
                log_data = load_log_data(str(log_file))
                if log_data is None:
                    print(f"  跳过（无法加载日志）: {log_file}")
                    continue
                
                if save_csv:
                    metadata = extract_experiment_metadata(str(log_file), config, model_type)
                    results = analyze_training_results(log_data, metadata, model_type)
                    csv_file = save_to_historical_csv(metadata, results, model_type)
                    print(f"  ✅ 已保存到: {csv_file}")
                
                analyzed_count += 1
                
            except Exception as e:
                print(f"  ❌ 处理失败 {log_file}: {e}")
                continue


def aggregate_seeds(task: str, model_type: str, logs_root: str = "."):
    """Aggregate multiple seeds for the same task/model into mean±std summary.

    Scans logs under experiments/<task>/logs/training_data_*.json, computes
    aggregated accuracy/loss and efficiency metrics, and writes a CSV row
    named *_aggregated.csv next to the per-run CSV.
    """
    logs_dir = Path(logs_root) / f"{model_type}/experiments/{task}/logs"
    files = sorted(logs_dir.glob("training_data_*.json"))
    if not files:
        print(f"No logs found for aggregation in {logs_dir}")
        return None

    records = []
    for f in files:
        data = load_log_data(str(f))
        cfg, _mt = load_config_from_path(str(f))
        if data is None or cfg is None:
            continue
        md = extract_experiment_metadata(str(f), cfg, model_type)
        rs = analyze_training_results(data, md, model_type)
        records.append({**md, **rs})

    if not records:
        print("No valid records to aggregate.")
        return None

    df = pd.DataFrame.from_records(records)
    # Pick numeric columns for aggregation
    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    agg = df[num_cols].agg(["mean", "std"]).transpose()
    agg["mean_std"] = agg.apply(lambda r: f"{r['mean']:.4f}±{(r['std'] if pd.notna(r['std']) else 0.0):.4f}", axis=1)

    # Save aggregated CSV alongside per-run CSVs
    out_dir = Path("historical_data_analysis") / ("life_NN_experiments" if model_type == "life_NN" else "classic_NN_experiments")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{task}_experiments_aggregated.csv"
    agg.to_csv(out_file, encoding="utf-8")
    print(f"Aggregated seed summary saved to: {out_file}")
    return out_file

# 确保函数结束后顶格书写主程序，且中间可留空行
if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "--batch":
        # 批量模式：分析所有可能的实验日志
        print("运行批量分析模式...")
        
        batch_patterns = [
            "life_NN/experiments/*/logs/training_data_*.json",
            "classic_NN/experiments/*/logs/training_data_*.json",
        ]
        
        analyze_multiple_experiments(batch_patterns, save_csv=True)
        
    elif len(sys.argv) > 1 and sys.argv[1] == "--single":
        # 单一实验分析模式（原有功能）
        LNN_LOG_PATH = "life_NN/experiments/cifar100/logs/training_data_0.json"
        CLASSIC_NN_LOG_PATH = "classic_NN/experiments/cifar100/logs/training_data_0.json"

        print("运行单一实验分析模式...")
        analyze_and_plot(LNN_LOG_PATH, CLASSIC_NN_LOG_PATH, save_csv=True)
        
    elif len(sys.argv) > 1 and sys.argv[1] == "--aggregate-seeds":
        # 聚合多种子（示例：CIFAR-100）
        # 可多次调用以覆盖不同任务/模型
        print("运行多种子聚合模式...")
        aggregate_seeds(task="cifar100", model_type="life_NN")
        aggregate_seeds(task="cifar100", model_type="classic_NN")
    else:
        # 默认模式：单一实验分析，但包含CSV保存
        print("运行默认分析模式（单一实验 + CSV保存）...")
        print("使用 --batch 进行批量分析，--single 进行传统分析")
        
        LNN_LOG_PATH = "life_NN/experiments/cifar100/logs/training_data_0.json"
        CLASSIC_NN_LOG_PATH = "classic_NN/experiments/cifar100/logs/training_data_0.json"
        
        analyze_and_plot(LNN_LOG_PATH, CLASSIC_NN_LOG_PATH, save_csv=True)
