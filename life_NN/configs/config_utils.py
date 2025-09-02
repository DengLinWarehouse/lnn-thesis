"""
配置文件工具函数

提供配置文件的合并、加载和验证功能，支持分层配置架构。
"""
import yaml
import copy
from pathlib import Path
from typing import Dict, Any, Union


def deep_merge_dict(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """
    深度合并两个字典，override中的值会覆盖base中的对应值
    
    参数:
        base: 基础字典
        override: 覆盖字典
    
    返回:
        合并后的字典
    """
    result = copy.deepcopy(base)
    
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            # 如果两个值都是字典，递归合并
            result[key] = deep_merge_dict(result[key], value)
        else:
            # 否则直接覆盖
            result[key] = copy.deepcopy(value)
    
    return result


def load_base_config(config_dir: Union[str, Path] = None) -> Dict[str, Any]:
    """
    加载基础公共配置
    
    参数:
        config_dir: 配置文件目录，默认为当前目录的上级
    
    返回:
        基础配置字典
    """
    if config_dir is None:
        config_dir = Path(__file__).parent
    else:
        config_dir = Path(config_dir)
    
    base_config_path = config_dir / "common" / "base.yaml"
    
    with open(base_config_path, 'r', encoding='utf-8') as f:
        base_config = yaml.safe_load(f)
    
    return base_config


def load_model_config(model_type: str, config_dir: Union[str, Path] = None) -> Dict[str, Any]:
    """
    加载模型架构配置
    
    参数:
        model_type: 模型类型 ('cnn', 'mlp', 'lstm')
        config_dir: 配置文件目录
    
    返回:
        模型配置字典
    """
    if config_dir is None:
        config_dir = Path(__file__).parent
    else:
        config_dir = Path(config_dir)
    
    model_config_path = config_dir / "models" / f"{model_type}.yaml"
    
    with open(model_config_path, 'r', encoding='utf-8') as f:
        model_config = yaml.safe_load(f)
    
    return model_config


def load_task_config(task_name: str, config_dir: Union[str, Path] = None) -> Dict[str, Any]:
    """
    加载任务特定配置
    
    参数:
        task_name: 任务名称 ('cifar100', 'creditcard', 'ptb')
        config_dir: 配置文件目录
    
    返回:
        任务配置字典
    """
    if config_dir is None:
        config_dir = Path(__file__).parent
    else:
        config_dir = Path(config_dir)
    
    task_config_path = config_dir / "tasks" / f"{task_name}.yaml"
    
    with open(task_config_path, 'r', encoding='utf-8') as f:
        task_config = yaml.safe_load(f)
    
    return task_config


def build_full_config(task_name: str, model_type: str = None, config_dir: Union[str, Path] = None) -> Dict[str, Any]:
    """
    构建完整的配置，通过合并基础配置、模型配置和任务配置
    
    参数:
        task_name: 任务名称
        model_type: 模型类型，如果为None则从任务配置中推断
        config_dir: 配置文件目录
    
    返回:
        完整的配置字典
    """
    if config_dir is None:
        config_dir = Path(__file__).parent
    
    # 1. 加载基础配置
    base_config = load_base_config(config_dir)
    
    # 2. 加载任务配置
    task_config = load_task_config(task_name, config_dir)
    
    # 3. 推断模型类型（如果未指定）
    if model_type is None:
        if 'model' in task_config and 'backbone' in task_config['model']:
            backbone = task_config['model']['backbone']
            if 'cnn' in backbone.lower():
                model_type = 'cnn'
            elif 'mlp' in backbone.lower() or 'tab' in backbone.lower():
                model_type = 'mlp'
            elif 'lstm' in backbone.lower():
                model_type = 'lstm'
            else:
                # 基于任务名推断
                if 'cifar' in task_name.lower():
                    model_type = 'cnn'
                elif 'credit' in task_name.lower():
                    model_type = 'mlp'
                elif 'ptb' in task_name.lower():
                    model_type = 'lstm'
                else:
                    raise ValueError(f"无法推断任务 {task_name} 的模型类型，请明确指定")
    
    # 4. 加载模型配置
    model_config = load_model_config(model_type, config_dir)
    
    # 5. 分步合并配置
    # 首先合并基础配置的默认值
    full_config = {}
    
    # 提取并应用各种默认配置
    if 'train_defaults' in base_config:
        full_config['train'] = base_config['train_defaults']
    
    if 'lnn_defaults' in base_config:
        full_config['lnn'] = base_config['lnn_defaults']
        if 'regrow_defaults' in base_config['lnn_defaults']:
            full_config['lnn']['regrow'] = base_config['lnn_defaults']['regrow_defaults']
    
    if 'model_defaults' in base_config:
        full_config['model'] = base_config['model_defaults']
    
    if 'metrics_defaults' in base_config:
        full_config['metrics'] = base_config['metrics_defaults']
    
    if 'fairness_defaults' in base_config:
        full_config['fairness'] = base_config['fairness_defaults']
    
    # 合并模型特定配置
    full_config = deep_merge_dict(full_config, model_config)
    
    # 最后合并任务特定配置（最高优先级）
    full_config = deep_merge_dict(full_config, task_config)
    
    # 6. 后处理：确保配置一致性
    _ensure_config_consistency(full_config)
    
    return full_config


def _ensure_config_consistency(config: Dict[str, Any]) -> None:
    """
    确保配置的一致性，例如同步LNN参数到模型配置中
    
    参数:
        config: 配置字典，会就地修改
    """
    # 同步LNN配置到模型的life_config中
    if 'lnn' in config and 'model' in config:
        lnn_config = config['lnn']
        
        # 如果模型有life_cnn_config，同步LNN参数
        if 'life_cnn_config' in config['model'] and 'life_config' in config['model']['life_cnn_config']:
            life_config = config['model']['life_cnn_config']['life_config']
            for param in ['life_decay', 'death_threshold', 'kill_fraction_max', 'ema_alpha']:
                if param in lnn_config:
                    life_config[param] = lnn_config[param]
        
        # 如果分类头有life_config，同步LNN参数
        if 'head' in config['model'] and 'life_config' in config['model']['head']:
            life_config = config['model']['head']['life_config']
            for param in ['life_decay', 'death_threshold', 'kill_fraction_max', 'ema_alpha']:
                if param in lnn_config:
                    life_config[param] = lnn_config[param]


def validate_config(config: Dict[str, Any]) -> None:
    """
    验证配置的有效性
    
    参数:
        config: 要验证的配置字典
    
    异常:
        ValueError: 配置无效时抛出
    """
    # 检查必需的顶级键
    required_keys = ['experiment', 'output_dir', 'dataset', 'train', 'model']
    for key in required_keys:
        if key not in config:
            raise ValueError(f"缺少必需的配置键: {key}")
    
    # 检查数据集配置
    dataset = config['dataset']
    if 'name' not in dataset:
        raise ValueError("dataset配置中缺少'name'字段")
    
    # 检查模型配置
    model = config['model']
    if 'backbone' not in model:
        raise ValueError("model配置中缺少'backbone'字段")
    if 'head' not in model:
        raise ValueError("model配置中缺少'head'字段")
    
    # 检查训练配置
    train = config['train']
    if 'epochs' not in train:
        raise ValueError("train配置中缺少'epochs'字段")
    if 'batch_size' not in train:
        raise ValueError("train配置中缺少'batch_size'字段")
    
    # 检查LNN配置（如果存在）
    if 'lnn' in config:
        lnn = config['lnn']
        lnn_required = ['life_decay', 'death_threshold', 'surgery_interval_steps']
        for key in lnn_required:
            if key not in lnn:
                raise ValueError(f"lnn配置中缺少'{key}'字段")


# 便捷函数：用于快速加载任务配置
def load_cifar100_config(config_dir: Union[str, Path] = None) -> Dict[str, Any]:
    """加载CIFAR-100任务的完整配置"""
    return build_full_config('cifar100', 'cnn', config_dir)


def load_creditcard_config(config_dir: Union[str, Path] = None) -> Dict[str, Any]:
    """加载信用卡欺诈检测任务的完整配置"""
    return build_full_config('creditcard', 'mlp', config_dir)


def load_ptb_config(config_dir: Union[str, Path] = None) -> Dict[str, Any]:
    """加载PTB语言模型任务的完整配置"""
    return build_full_config('ptb', 'lstm', config_dir)


# 示例用法
if __name__ == "__main__":
    # 测试配置加载
    try:
        config = load_cifar100_config()
        print("CIFAR-100配置加载成功!")
        print(f"实验名称: {config['experiment']}")
        print(f"主干网络: {config['model']['backbone']}")
        print(f"训练轮数: {config['train']['epochs']}")
        
        validate_config(config)
        print("配置验证通过!")
        
    except Exception as e:
        print(f"配置加载或验证失败: {e}")
