"""
实验元数据提取模块

从日志路径和配置文件中提取实验的元数据信息，包括：
- 基础信息（时间戳、实验名称、任务类型）
- 训练配置（优化器、学习率、批次大小等）
- 模型配置（网络架构、层数等）
- LNN特有配置（生命机制参数等）
- 数据集配置（类别数、输入尺寸等）
"""
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional


def extract_experiment_metadata(log_path: str, config: Optional[Dict[str, Any]], model_type: str) -> Dict[str, Any]:
    """
    提取实验元数据信息
    
    参数:
        log_path: 日志文件路径
        config: 实验配置字典
        model_type: 模型类型
    
    返回:
        包含完整元数据的字典
    """
    log_path = Path(log_path)
    
    # 基础信息
    metadata = extract_basic_info(log_path, config, model_type)
    
    # 训练配置
    if config:
        metadata.update(extract_training_config(config))
        metadata.update(extract_model_config(config))
        metadata.update(extract_dataset_config(config))
        
        # LNN特有配置
        if model_type == "life_NN":
            metadata.update(extract_lnn_config(config))
    
    return metadata


def extract_basic_info(log_path: Path, config: Optional[Dict[str, Any]], model_type: str) -> Dict[str, Any]:
    """
    提取基础实验信息
    
    参数:
        log_path: 日志文件路径
        config: 实验配置
        model_type: 模型类型
    
    返回:
        基础信息字典
    """
    metadata = {
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'experiment_name': config.get('experiment', 'unknown') if config else 'unknown',
        'model_type': model_type,
        'log_path': str(log_path),
    }
    
    # 从日志路径推断任务类型
    task = infer_task_from_path(str(log_path))
    metadata['task'] = task
    
    # 从文件名中解析种子值
    seed = extract_seed_from_filename(log_path.name)
    if seed is not None:
        metadata['seed'] = seed
    
    return metadata


def extract_training_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """
    提取训练配置信息
    
    参数:
        config: 完整配置字典
    
    返回:
        训练配置字典
    """
    train_config = config.get('train', {})
    
    training_metadata = {
        'epochs': train_config.get('epochs', 0),
        'batch_size': train_config.get('batch_size', 0),
        'amp_enabled': train_config.get('amp', False),
    }
    
    # 优化器配置
    optimizer_config = train_config.get('optimizer', {})
    training_metadata.update({
        'optimizer': optimizer_config.get('name', 'unknown'),
        'learning_rate': optimizer_config.get('lr', 0),
        'weight_decay': optimizer_config.get('weight_decay', 0),
    })
    
    # 调度器配置
    scheduler_config = train_config.get('scheduler', {})
    training_metadata['scheduler'] = scheduler_config.get('name', 'none')
    
    return training_metadata


def extract_model_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """
    提取模型配置信息
    
    参数:
        config: 完整配置字典
    
    返回:
        模型配置字典
    """
    model_config = config.get('model', {})
    
    model_metadata = {
        'backbone': model_config.get('backbone', 'unknown'),
    }
    
    # 分类头配置
    head_config = model_config.get('head', {})
    if isinstance(head_config, dict):
        model_metadata['head_type'] = head_config.get('type', 'unknown')
        model_metadata['model_layers'] = str(head_config.get('layers', []))
    else:
        model_metadata['head_type'] = str(head_config) if head_config else 'unknown'
        model_metadata['model_layers'] = '[]'
    
    # life_cnn_config特殊处理
    if 'life_cnn_config' in model_config:
        life_cnn_config = model_config['life_cnn_config']
        model_metadata['life_cnn_channels'] = str(life_cnn_config.get('channels', []))
        model_metadata['life_cnn_output_dim'] = life_cnn_config.get('output_dim', 0)
    
    return model_metadata


def extract_dataset_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """
    提取数据集配置信息
    
    参数:
        config: 完整配置字典
    
    返回:
        数据集配置字典
    """
    dataset_config = config.get('dataset', {})
    
    dataset_metadata = {
        'dataset_name': dataset_config.get('name', 'unknown'),
        'num_classes': dataset_config.get('num_classes', 0),
    }
    
    # 输入尺寸
    input_size = dataset_config.get('input_size', [])
    if input_size:
        dataset_metadata['input_size'] = str(input_size)
    
    # 归一化方案
    normalization = dataset_config.get('normalization')
    if normalization:
        dataset_metadata['normalization'] = normalization
    
    return dataset_metadata


def extract_lnn_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """
    提取LNN特有配置信息
    
    参数:
        config: 完整配置字典
    
    返回:
        LNN配置字典
    """
    lnn_config = config.get('lnn', {})
    
    lnn_metadata = {
        'life_decay': lnn_config.get('life_decay', 0),
        'death_threshold': lnn_config.get('death_threshold', 0),
        'kill_fraction_max': lnn_config.get('kill_fraction_max', 0),
        'surgery_interval_steps': lnn_config.get('surgery_interval_steps', 0),
        'ema_alpha': lnn_config.get('ema_alpha', 0),
        'ema_input_alpha': lnn_config.get('ema_input_alpha', 0),
    }
    
    # 再生机制配置
    regrow_config = lnn_config.get('regrow', {})
    lnn_metadata.update({
        'regrow_enabled': regrow_config.get('enabled', False),
        'per_layer_fraction': regrow_config.get('per_layer_fraction', 0),
        'max_new_total': regrow_config.get('max_new_total', 0),
        'regrow_strategy': regrow_config.get('strategy', 'unknown'),
        'input_bias_gamma': regrow_config.get('input_bias_gamma', 0),
        'init_scale': regrow_config.get('init_scale', 0),
        'birth_life': regrow_config.get('birth_life', 0),
    })
    
    return lnn_metadata


def infer_task_from_path(log_path: str) -> str:
    """
    从日志路径推断任务类型
    
    参数:
        log_path: 日志文件路径
    
    返回:
        任务类型字符串
    """
    log_path_lower = log_path.lower()
    
    if "cifar100" in log_path_lower or "cifar-100" in log_path_lower:
        return 'cifar100'
    elif "ptb" in log_path_lower:
        return 'ptb'
    elif "credit" in log_path_lower:
        return 'creditcardfraud'
    else:
        return 'unknown'


def extract_seed_from_filename(filename: str) -> Optional[int]:
    """
    从文件名中提取种子值
    
    参数:
        filename: 文件名
    
    返回:
        种子值，如果无法提取则返回None
    """
    try:
        # 处理 training_data_<seed>.json 格式
        if 'training_data_' in filename and filename.endswith('.json'):
            seed_str = filename.replace('training_data_', '').replace('.json', '')
            return int(seed_str)
        
        # 处理其他可能的格式
        if '_seed_' in filename:
            parts = filename.split('_seed_')
            if len(parts) > 1:
                seed_part = parts[1].split('.')[0]  # 去掉扩展名
                return int(seed_part)
        
        return None
    except (ValueError, IndexError):
        return None


def get_metadata_summary(metadata: Dict[str, Any]) -> str:
    """
    生成元数据摘要字符串
    
    参数:
        metadata: 元数据字典
    
    返回:
        格式化的摘要字符串
    """
    summary_parts = [
        f"实验: {metadata.get('experiment_name', 'unknown')}",
        f"模型: {metadata.get('model_type', 'unknown')}",
        f"任务: {metadata.get('task', 'unknown')}",
        f"主干: {metadata.get('backbone', 'unknown')}",
    ]
    
    if metadata.get('seed') is not None:
        summary_parts.append(f"种子: {metadata['seed']}")
    
    if metadata.get('epochs'):
        summary_parts.append(f"轮数: {metadata['epochs']}")
    
    return " | ".join(summary_parts)
