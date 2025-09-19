"""
CSV历史数据管理模块

负责实验结果的CSV存储，包括：
- 智能表头管理和升级
- 任务特定的列顺序
- 增量数据追加
- 文件占用时的回退处理
"""
import csv
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List
from .backup_utils import create_backup


def ensure_historical_data_dirs() -> tuple[Path, Path]:
    """
    确保历史数据分析目录存在
    
    返回:
        (life_NN目录, classic_NN目录) 的元组
    """
    base_dir = Path("historical_data_analysis")
    life_nn_dir = base_dir / "life_NN_experiments"
    classic_nn_dir = base_dir / "classic_NN_experiments"
    
    life_nn_dir.mkdir(parents=True, exist_ok=True)
    classic_nn_dir.mkdir(parents=True, exist_ok=True)
    
    return life_nn_dir, classic_nn_dir


def save_to_historical_csv(metadata: Dict[str, Any], results: Dict[str, Any], model_type: str) -> Path:
    """
    将实验结果追加保存到历史CSV文件中
    
    参数:
        metadata: 实验元数据
        results: 分析结果
        model_type: 模型类型
    
    返回:
        CSV文件路径
    """
    # 确保目录存在
    life_nn_dir, classic_nn_dir = ensure_historical_data_dirs()
    
    # 选择目标目录和文件
    if model_type == "life_NN":
        target_dir = life_nn_dir
    else:
        target_dir = classic_nn_dir
    
    task = metadata.get('task', 'unknown')
    csv_file = target_dir / f"{task}_experiments.csv"
    
    # 合并元数据和结果
    full_data = {**metadata, **results}
    
    # 检查CSV文件状态
    file_exists, header_valid = check_csv_file_status(csv_file)
    
    # 如果文件存在但表头无效，创建备份并重建
    if file_exists and not header_valid:
        backup_file = create_backup(csv_file)
        print(f"检测到损坏的CSV表头，已备份为: {backup_file}")
        file_exists = False
    
    # 获取列顺序
    all_columns = get_column_order(full_data, task, model_type)
    
    # 尝试写入文件
    try:
        write_csv_data(csv_file, full_data, all_columns, not file_exists)
        print(f"实验数据已追加到: {csv_file}")
        
        # 检查是否需要升级表头
        if file_exists:
            upgrade_csv_header_if_needed(csv_file, all_columns)
        
    except PermissionError:
        # 文件被占用时的回退处理
        fallback_file = handle_permission_error(csv_file, full_data, all_columns)
        print(f"CSV文件被占用，已回退写入: {fallback_file}")
        return fallback_file
    
    return csv_file


def check_csv_file_status(csv_file: Path) -> tuple[bool, bool]:
    """
    检查CSV文件的存在状态和表头有效性
    
    参数:
        csv_file: CSV文件路径
    
    返回:
        (文件是否存在, 表头是否有效) 的元组
    """
    if not csv_file.exists():
        return False, False
    
    try:
        with open(csv_file, 'r', encoding='utf-8') as f:
            first_line = f.readline().strip()
        
        # 简单验证表头：应包含逗号且包含基本字段
        header_valid = (
            ',' in first_line and 
            any(col in first_line for col in ['timestamp', 'experiment_name', 'model_type'])
        )
        return True, header_valid
        
    except Exception:
        return True, False


def get_column_order(full_data: Dict[str, Any], task: str, model_type: str) -> List[str]:
    """
    获取CSV列的顺序
    
    参数:
        full_data: 完整数据字典
        task: 任务类型
        model_type: 模型类型
    
    返回:
        有序的列名列表
    """
    # 基础列
    base_columns = [
        'timestamp', 'experiment_name', 'model_type', 'task', 'log_path', 'seed',
        # 配置参数
        'epochs', 'batch_size', 'learning_rate', 'weight_decay', 'optimizer', 'scheduler', 'amp_enabled',
        'backbone', 'head_type', 'model_layers', 'dataset_name', 'num_classes',
    ]
    
    # 根据任务类型添加特定的验证指标列
    task_specific_columns = get_task_specific_columns(task)
    
    # 训练结果列
    training_columns = [
        'total_training_steps', 'total_epochs_with_validation', 'final_loss', 'min_loss', 'avg_loss',
        # 效率指标
        'avg_step_time_ms', 'p95_step_time_ms', 'avg_throughput_per_s', 'max_cuda_mem_bytes_peak',
    ]
    
    # 在final_loss之前插入任务特定列
    insert_index = training_columns.index('final_loss')
    training_columns = training_columns[:insert_index] + task_specific_columns + training_columns[insert_index:]
    
    # 组合基础列
    all_columns = base_columns + training_columns
    
    # LNN特有列
    if model_type == "life_NN":
        lnn_columns = get_lnn_columns()
        layer_columns = get_layer_columns(full_data)
        all_columns.extend(lnn_columns + layer_columns)
    
    return all_columns


def get_task_specific_columns(task: str) -> List[str]:
    """
    获取任务特定的验证指标列
    
    参数:
        task: 任务类型
    
    返回:
        任务特定列名列表
    """
    if task == 'ptb':
        return ['final_val_perplexity', 'best_val_perplexity', 'avg_val_perplexity']
    elif task == 'creditcardfraud':
        return ['final_val_auc', 'best_val_auc', 'avg_val_auc', 'final_val_precision', 'best_val_precision', 'final_val_recall', 'best_val_recall', 'final_val_f1', 'best_val_f1']
    else:
        return ['final_val_accuracy', 'best_val_accuracy', 'avg_val_accuracy', 'final_val_top5', 'best_val_top5']


def get_lnn_columns() -> List[str]:
    """
    获取LNN特有的列名
    
    返回:
        LNN列名列表
    """
    return [
        'life_decay', 'death_threshold', 'kill_fraction_max', 'surgery_interval_steps', 
        'regrow_enabled', 'per_layer_fraction', 'max_new_total',
        'total_initial_neurons', 'total_final_neurons', 'overall_compression_rate', 'lnn_layers_analyzed',
    ]


def get_layer_columns(full_data: Dict[str, Any]) -> List[str]:
    """
    获取动态检测的层分析列
    
    参数:
        full_data: 完整数据字典
    
    返回:
        层分析列名列表
    """
    layer_columns = []
    layer_suffixes = [
        '_initial_neurons', '_final_neurons', '_neuron_reduction_rate', 
        '_avg_life_mean', '_final_life_mean', '_avg_life_std', '_final_life_std'
    ]
    
    for key in full_data.keys():
        if any(suffix in key for suffix in layer_suffixes):
            layer_columns.append(key)
    
    return sorted(layer_columns)


def write_csv_data(csv_file: Path, full_data: Dict[str, Any], all_columns: List[str], write_header: bool) -> None:
    """
    写入CSV数据
    
    参数:
        csv_file: CSV文件路径
        full_data: 完整数据字典
        all_columns: 列顺序
        write_header: 是否写入表头
    """
    with open(csv_file, 'a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=all_columns)
        
        if write_header:
            writer.writeheader()
            print(f"创建新的CSV文件: {csv_file}")
        
        row_data = {col: full_data.get(col, '') for col in all_columns}
        writer.writerow(row_data)


def handle_permission_error(csv_file: Path, full_data: Dict[str, Any], all_columns: List[str]) -> Path:
    """
    处理文件权限错误，写入回退文件
    
    参数:
        csv_file: 原CSV文件路径
        full_data: 完整数据
        all_columns: 列顺序
    
    返回:
        回退文件路径
    """
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    fallback_file = csv_file.with_name(csv_file.stem + f"_{timestamp}.csv")
    
    write_csv_data(fallback_file, full_data, all_columns, True)
    return fallback_file


def upgrade_csv_header_if_needed(csv_file: Path, new_columns: List[str]) -> None:
    """
    检查并升级CSV表头（如果需要）
    
    参数:
        csv_file: CSV文件路径
        new_columns: 新的列列表
    """
    try:
        # 读取现有数据
        with open(csv_file, 'r', encoding='utf-8') as f:
            reader = csv.reader(f)
            existing_header = next(reader)
            existing_rows = list(csv.DictReader(open(csv_file, 'r', encoding='utf-8')))
        
        # 检查是否有缺失的列
        missing_cols = [c for c in new_columns if c not in existing_header]
        
        if missing_cols:
            print(f"发现 {len(missing_cols)} 个新列，升级CSV表头...")
            
            # 创建备份
            backup_file = create_backup(csv_file)
            
            # 升级表头：保持原列顺序，在末尾追加缺失列
            upgraded_header = existing_header + missing_cols
            
            # 重写文件
            with open(csv_file, 'w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=upgraded_header)
                writer.writeheader()
                
                # 写入现有数据（缺失列填空）
                for row in existing_rows:
                    writer.writerow({col: row.get(col, '') for col in upgraded_header})
            
            print(f"CSV表头已升级，原文件备份为: {backup_file}")
            
    except Exception as e:
        print(f"表头升级失败: {e}")


def get_csv_info(csv_file: Path) -> Dict[str, Any]:
    """
    获取CSV文件信息
    
    参数:
        csv_file: CSV文件路径
    
    返回:
        文件信息字典
    """
    if not csv_file.exists():
        return {'exists': False}
    
    try:
        with open(csv_file, 'r', encoding='utf-8') as f:
            reader = csv.reader(f)
            header = next(reader)
            row_count = sum(1 for _ in reader)
        
        return {
            'exists': True,
            'columns': len(header),
            'rows': row_count,
            'size_mb': csv_file.stat().st_size / (1024 * 1024),
            'modified': datetime.fromtimestamp(csv_file.stat().st_mtime).strftime('%Y-%m-%d %H:%M:%S'),
        }
        
    except Exception as e:
        return {'exists': True, 'error': str(e)}
