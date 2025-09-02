"""
配置文件自动推断模块

根据日志文件路径自动推断对应的配置文件，并加载实验配置。
支持life_NN和classic_NN两种模型类型，以及多种任务类型。
"""
import yaml
from pathlib import Path
from typing import Optional, Tuple, Dict, Any


def load_config_from_path(log_path: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """
    根据日志路径推断并加载对应的配置文件
    
    参数:
        log_path: 训练日志文件路径
    
    返回:
        (配置字典, 模型类型) 的元组，失败时返回 (None, model_type)
    """
    log_path = Path(log_path)
    
    # 推断模型类型
    model_type = infer_model_type(str(log_path))
    if model_type is None:
        print(f"无法从路径推断模型类型: {log_path}")
        return None, None
    
    # 推断任务类型
    task = infer_task_type(str(log_path))
    if task is None:
        print(f"无法从路径推断任务类型: {log_path}")
        return None, model_type
    
    # 构建配置文件路径
    config_file = get_config_file_path(model_type, task)
    
    # 加载配置文件
    config = load_yaml_config(config_file)
    if config is not None:
        print(f"成功加载配置文件: {config_file}")
    else:
        print(f"配置文件未找到或加载失败: {config_file}")
    
    return config, model_type


def infer_model_type(log_path: str) -> Optional[str]:
    """
    从日志路径推断模型类型
    
    参数:
        log_path: 日志文件路径
    
    返回:
        模型类型：'life_NN' 或 'classic_NN'，失败时返回None
    """
    log_path_str = str(log_path).replace('\\', '/')  # 统一路径分隔符
    
    if "life_NN" in log_path_str:
        return "life_NN"
    elif "classic_NN" in log_path_str:
        return "classic_NN"
    else:
        # 尝试从其他线索推断
        if "lnn" in log_path_str.lower() or "life" in log_path_str.lower():
            return "life_NN"
        elif "classic" in log_path_str.lower() or "baseline" in log_path_str.lower():
            return "classic_NN"
        
        return None


def infer_task_type(log_path: str) -> Optional[str]:
    """
    从日志路径推断任务类型
    
    参数:
        log_path: 日志文件路径
    
    返回:
        任务类型：'cifar100', 'ptb', 'creditcardfraud' 等，失败时返回None
    """
    log_path_str = str(log_path).lower().replace('\\', '/')
    
    # 定义任务类型映射
    task_mappings = {
        'cifar100': ['cifar100', 'cifar-100', 'cifar_100'],
        'ptb': ['ptb', 'penn_treebank', 'penntreebank'],
        'creditcardfraud': ['credit', 'creditcard', 'fraud', 'creditcardfraud'],
    }
    
    for task, keywords in task_mappings.items():
        if any(keyword in log_path_str for keyword in keywords):
            return task
    
    return None


def get_config_file_path(model_type: str, task: str) -> Path:
    """
    构建配置文件路径
    
    参数:
        model_type: 模型类型
        task: 任务类型
    
    返回:
        配置文件路径
    """
    # 任务名称映射到配置文件名
    task_config_map = {
        'cifar100': 'cifar100.yaml',
        'ptb': 'ptb.yaml',
        'creditcardfraud': 'creditcardfraud.yaml',
    }
    
    config_filename = task_config_map.get(task, f'{task}.yaml')
    
    if model_type == "life_NN":
        # 优先使用新的分层配置系统
        new_config_path = Path("life_NN/configs/tasks") / f"{task}.yaml"
        if new_config_path.exists():
            return new_config_path
        # 回退到原有配置
        return Path("life_NN/configs") / config_filename
    else:
        return Path("classic_NN/configs") / config_filename


def load_yaml_config(config_file: Path) -> Optional[Dict[str, Any]]:
    """
    加载YAML配置文件
    
    参数:
        config_file: 配置文件路径
    
    返回:
        配置字典，失败时返回None
    """
    try:
        with open(config_file, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        return config
    except FileNotFoundError:
        return None
    except yaml.YAMLError as e:
        print(f"YAML解析错误 {config_file}: {e}")
        return None
    except Exception as e:
        print(f"配置文件加载错误 {config_file}: {e}")
        return None


def validate_config(config: Dict[str, Any], model_type: str) -> bool:
    """
    验证配置文件的完整性
    
    参数:
        config: 配置字典
        model_type: 模型类型
    
    返回:
        验证是否通过
    """
    if not config:
        return False
    
    # 检查基本必需字段
    required_fields = ['experiment', 'dataset', 'train', 'model']
    for field in required_fields:
        if field not in config:
            print(f"配置验证失败：缺少必需字段 '{field}'")
            return False
    
    # 检查LNN特有字段
    if model_type == "life_NN":
        if 'lnn' not in config:
            print("警告：LNN配置中缺少'lnn'字段")
    
    # 检查数据集配置
    dataset_config = config.get('dataset', {})
    if 'name' not in dataset_config:
        print("配置验证失败：dataset配置中缺少'name'字段")
        return False
    
    # 检查训练配置
    train_config = config.get('train', {})
    if 'epochs' not in train_config:
        print("配置验证失败：train配置中缺少'epochs'字段")
        return False
    
    return True


def get_config_summary(config: Dict[str, Any], model_type: str) -> Dict[str, Any]:
    """
    获取配置文件的摘要信息
    
    参数:
        config: 配置字典
        model_type: 模型类型
    
    返回:
        配置摘要字典
    """
    if not config:
        return {}
    
    summary = {
        'experiment_name': config.get('experiment', 'unknown'),
        'model_type': model_type,
        'task': config.get('dataset', {}).get('name', 'unknown'),
        'epochs': config.get('train', {}).get('epochs', 0),
        'batch_size': config.get('train', {}).get('batch_size', 0),
        'learning_rate': config.get('train', {}).get('optimizer', {}).get('lr', 0),
        'backbone': config.get('model', {}).get('backbone', 'unknown'),
    }
    
    # LNN特有信息
    if model_type == "life_NN" and 'lnn' in config:
        lnn_config = config['lnn']
        summary.update({
            'life_decay': lnn_config.get('life_decay', 0),
            'death_threshold': lnn_config.get('death_threshold', 0),
            'surgery_interval': lnn_config.get('surgery_interval_steps', 0),
            'regrow_enabled': lnn_config.get('regrow', {}).get('enabled', False),
        })
    
    return summary
