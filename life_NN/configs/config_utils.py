"""
配置文件工具函数

提供配置文件的合并、加载和验证功能，支持分层配置架构。
"""
import yaml
import copy
import random
import numpy as np
import torch
import sys
from pathlib import Path
from typing import Dict, Any, Union


def load_config(config_path: str) -> Dict[str, Any]:
    """
    加载YAML配置文件，兼容接口
    
    Args:
        config_path: 配置文件路径
        
    Returns:
        Dict[str, Any]: 配置字典
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"配置文件不存在: {config_path}")
    
    # 尝试使用增强配置管理器
    try:
        # 从路径推断任务名称
        task_name = config_path.stem  # 获取文件名（不含扩展名）
        
        # 检查是否是tasks目录下的配置文件
        if 'tasks' in str(config_path):
            print(f"🔧 使用增强配置管理器加载任务: {task_name}")
            
            # 导入增强配置管理器
            from .enhanced_config_manager import EnhancedLNNConfigManager
            
            manager = EnhancedLNNConfigManager(config_path.parent.parent)
            config = manager.build_unified_config(task_name)
            print(f"✅ 增强配置管理器加载成功")
            return config
            
    except Exception as e:
        print(f"⚠️  增强配置管理器加载失败: {e}")
        print(f"🔄 回退到传统配置加载方式")
    
    # 传统方式：直接加载YAML文件
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
        
    return config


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


def build_full_config(task_name: str, model_type: str = None, config_dir: Union[str, Path] = None, 
                     use_enhanced_manager: bool = True) -> Dict[str, Any]:
    """
    构建完整的配置，支持传统方式和增强配置管理器两种模式
    
    参数:
        task_name: 任务名称
        model_type: 模型类型，如果为None则从任务配置中推断
        config_dir: 配置文件目录
        use_enhanced_manager: 是否使用增强配置管理器（推荐）
    
    返回:
        完整的配置字典
    """
    if use_enhanced_manager:
        # 使用增强配置管理器（推荐方式）
        try:
            from .enhanced_config_manager import EnhancedLNNConfigManager
            manager = EnhancedLNNConfigManager(config_dir)
            return manager.build_unified_config(task_name, None, model_type)
        except ImportError:
            print("⚠️  增强配置管理器不可用，使用传统方式")
            use_enhanced_manager = False
    
    if not use_enhanced_manager:
        # 传统配置构建方式（向后兼容）
        return _build_config_traditional(task_name, model_type, config_dir)


def _build_config_traditional(task_name: str, model_type: str = None, config_dir: Union[str, Path] = None) -> Dict[str, Any]:
    """
    传统的配置构建方式（向后兼容）
    """
    if config_dir is None:
        config_dir = Path(__file__).parent
    
    # 1. 加载基础配置
    base_config = load_base_config(config_dir)
    
    # 2. 加载任务配置
    task_config = load_task_config(task_name, config_dir)
    
    # 3. 推断模型类型（如果未指定）
    if model_type is None:
        model_type = _infer_model_type_traditional(task_name, task_config)
    
    # 4. 加载模型配置
    model_config = load_model_config(model_type, config_dir)
    
    # 5. 分步合并配置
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


def _infer_model_type_traditional(task_name: str, task_config: Dict[str, Any]) -> str:
    """传统的模型类型推断方式"""
    if 'model' in task_config and 'backbone' in task_config['model']:
        backbone = task_config['model']['backbone']
        if 'cnn' in backbone.lower():
            return 'cnn'
        elif 'mlp' in backbone.lower() or 'tab' in backbone.lower():
            return 'mlp'
        elif 'lstm' in backbone.lower():
            return 'lstm'
    
    # 基于任务名推断
    if 'cifar' in task_name.lower():
        return 'cnn'
    elif 'credit' in task_name.lower():
        return 'mlp'
    elif 'ptb' in task_name.lower():
        return 'lstm'
    else:
        raise ValueError(f"无法推断任务 {task_name} 的模型类型，请明确指定")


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
    验证配置的有效性 - 增强版，支持深度校验
    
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
    _validate_dataset_config(config['dataset'])
    
    # 检查模型配置
    _validate_model_config(config['model'], config['dataset'])
    
    # 检查训练配置
    _validate_train_config(config['train'])
    
    # 检查LNN配置（如果存在）
    if 'lnn' in config:
        _validate_lnn_config(config['lnn'])
    
    # 检查配置间的一致性
    _validate_cross_config_consistency(config)
    
    # 如果所有验证都通过，返回True
    return True


def _validate_dataset_config(dataset: Dict[str, Any]) -> None:
    """验证数据集配置的完整性"""
    required_fields = ['name', 'num_classes']
    for field in required_fields:
        if field not in dataset:
            raise ValueError(f"dataset配置中缺少'{field}'字段")
    
    # 验证数据集特定参数
    if dataset['name'] == 'CIFAR100':
        if dataset['num_classes'] != 100:
            raise ValueError("CIFAR100数据集的num_classes必须为100")
        if 'input_size' in dataset and dataset['input_size'] != [3, 32, 32]:
            raise ValueError("CIFAR100数据集的input_size必须为[3, 32, 32]")
    
    elif dataset['name'] == 'CreditCardFraud':
        if dataset['num_classes'] != 2:
            raise ValueError("CreditCardFraud数据集的num_classes必须为2")
    
    elif dataset['name'] == 'PTB':
        if 'vocab_size' not in dataset:
            raise ValueError("PTB数据集配置中缺少'vocab_size'字段")


def _validate_model_config(model: Dict[str, Any], dataset: Dict[str, Any]) -> None:
    """验证模型配置的完整性和一致性"""
    if 'backbone' not in model:
        raise ValueError("model配置中缺少'backbone'字段")
    if 'head' not in model:
        raise ValueError("model配置中缺少'head'字段")
    
    head = model['head']
    
    # 验证分类头配置
    if 'type' not in head:
        raise ValueError("model.head配置中缺少'type'字段")
    
    if 'layers' not in head:
        raise ValueError("model.head配置中缺少'layers'字段")
    
    layers = head['layers']
    if not isinstance(layers, list) or len(layers) == 0:
        raise ValueError("model.head.layers必须是非空列表")
    
    # 验证输出层与数据集类别数的一致性
    output_dim = layers[-1]
    expected_classes = dataset['num_classes']
    if output_dim != expected_classes:
        raise ValueError(
            f"模型输出维度({output_dim})与数据集类别数({expected_classes})不匹配"
        )
    
    # 验证层宽度的合理性
    for i, width in enumerate(layers[:-1]):  # 除了输出层
        if width <= 0:
            raise ValueError(f"第{i+1}层的宽度({width})必须大于0")
        if width > 10000:  # 防止配置错误导致的过大网络
            raise ValueError(f"第{i+1}层的宽度({width})过大，可能存在配置错误")
    
    # 验证LNN特定配置
    if head['type'] in ['LifeMLP', 'LifeSequential']:
        if 'life_config' not in head:
            raise ValueError(f"使用{head['type']}时必须提供life_config配置")


def _validate_train_config(train: Dict[str, Any]) -> None:
    """验证训练配置的合理性"""
    required_fields = ['epochs', 'batch_size']
    for field in required_fields:
        if field not in train:
            raise ValueError(f"train配置中缺少'{field}'字段")
    
    # 验证数值范围
    if train['epochs'] <= 0:
        raise ValueError("训练轮数(epochs)必须大于0")
    if train['epochs'] > 1000:
        raise ValueError("训练轮数(epochs)过大，可能存在配置错误")
    
    if train['batch_size'] <= 0:
        raise ValueError("批次大小(batch_size)必须大于0")
    if train['batch_size'] > 2048:
        raise ValueError("批次大小(batch_size)过大，可能导致内存不足")
    
    # 验证优化器配置
    if 'optimizer' in train:
        opt = train['optimizer']
        if 'lr' in opt and (opt['lr'] <= 0 or opt['lr'] > 1.0):
            raise ValueError(f"学习率({opt['lr']})超出合理范围(0, 1.0]")
        if 'weight_decay' in opt and opt['weight_decay'] < 0:
            raise ValueError("权重衰减(weight_decay)不能为负数")


def _validate_lnn_config(lnn: Dict[str, Any]) -> None:
    """验证LNN配置的完整性和合理性"""
    required_fields = ['life_decay', 'death_threshold', 'surgery_interval_steps']
    for field in required_fields:
        if field not in lnn:
            raise ValueError(f"lnn配置中缺少'{field}'字段")
    
    # 验证生命机制参数范围
    if lnn['life_decay'] <= 0 or lnn['life_decay'] > 1.0:
        raise ValueError(f"life_decay({lnn['life_decay']})必须在(0, 1.0]范围内")
    
    if lnn['death_threshold'] <= 0:
        raise ValueError(f"death_threshold({lnn['death_threshold']})必须大于0")
    
    if lnn['surgery_interval_steps'] <= 0:
        raise ValueError(f"surgery_interval_steps({lnn['surgery_interval_steps']})必须大于0")
    
    # 验证可选参数
    if 'kill_fraction_max' in lnn:
        if lnn['kill_fraction_max'] <= 0 or lnn['kill_fraction_max'] >= 1.0:
            raise ValueError(f"kill_fraction_max({lnn['kill_fraction_max']})必须在(0, 1.0)范围内")
    
    if 'ema_alpha' in lnn:
        if lnn['ema_alpha'] <= 0 or lnn['ema_alpha'] > 1.0:
            raise ValueError(f"ema_alpha({lnn['ema_alpha']})必须在(0, 1.0]范围内")
    
    # 验证再生配置
    if 'regrow' in lnn and lnn['regrow'].get('enabled', False):
        regrow = lnn['regrow']
        if 'per_layer_fraction' in regrow:
            if regrow['per_layer_fraction'] <= 0 or regrow['per_layer_fraction'] > 1.0:
                raise ValueError(f"regrow.per_layer_fraction({regrow['per_layer_fraction']})必须在(0, 1.0]范围内")


def _validate_cross_config_consistency(config: Dict[str, Any]) -> None:
    """验证配置间的交叉一致性"""
    # 验证实验名称与任务的一致性
    experiment = config['experiment']
    dataset_name = config['dataset']['name'].lower()
    
    if 'cifar' in dataset_name and 'cifar' not in experiment.lower():
        raise ValueError(f"实验名称'{experiment}'与数据集'{dataset_name}'不匹配")
    elif 'credit' in dataset_name and 'credit' not in experiment.lower():
        raise ValueError(f"实验名称'{experiment}'与数据集'{dataset_name}'不匹配")
    elif 'ptb' in dataset_name and 'ptb' not in experiment.lower():
        raise ValueError(f"实验名称'{experiment}'与数据集'{dataset_name}'不匹配")
    
    # 验证backbone与任务的匹配性
    backbone = config['model']['backbone']
    if 'cifar' in dataset_name and 'cnn' not in backbone.lower():
        raise ValueError(f"CIFAR任务应使用CNN backbone，当前为: {backbone}")
    elif 'credit' in dataset_name and ('mlp' not in backbone.lower() and 'tab' not in backbone.lower()):
        raise ValueError(f"Credit任务应使用MLP/TabMLP backbone，当前为: {backbone}")
    elif 'ptb' in dataset_name and 'lstm' not in backbone.lower():
        raise ValueError(f"PTB任务应使用LSTM backbone，当前为: {backbone}")
    
    # 验证LNN参数与模型配置的同步性
    if 'lnn' in config and 'model' in config:
        lnn_config = config['lnn']
        model_config = config['model']
        
        # 检查head中的life_config是否与lnn配置同步
        # 注意：允许death_threshold独立设定，以支持不同层级的精细化剪枝策略
        if 'head' in model_config and 'life_config' in model_config['head']:
            head_life_config = model_config['head']['life_config']
            # 移除death_threshold，允许独立设定
            sync_params = ['life_decay', 'kill_fraction_max', 'ema_alpha']
            
            for param in sync_params:
                if param in lnn_config and param in head_life_config:
                    if lnn_config[param] != head_life_config[param]:
                        raise ValueError(
                            f"LNN配置中的{param}({lnn_config[param]})与"
                            f"模型head配置中的{param}({head_life_config[param]})不一致"
                        )
            
            # 为death_threshold提供友好的提示信息（如果不同）
            if ('death_threshold' in lnn_config and 'death_threshold' in head_life_config 
                and lnn_config['death_threshold'] != head_life_config['death_threshold']):
                print(f"💡 检测到独立的death_threshold设置:")
                print(f"   - LNN全局: {lnn_config['death_threshold']}")
                print(f"   - Head层: {head_life_config['death_threshold']}")
                print(f"   这允许对不同层级使用不同的剪枝策略")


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


def set_global_seed(seed: int) -> None:
    """
    设置全局随机种子
    
    Args:
        seed: 随机种子
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # 确保CUDA操作的确定性
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def ensure_dir(dir_path: str) -> Path:
    """
    确保目录存在，如果不存在则创建
    
    Args:
        dir_path: 目录路径
        
    Returns:
        Path: 目录路径对象
    """
    path = Path(dir_path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_device() -> str:
    """
    获取可用的计算设备
    
    Returns:
        str: 设备名称 ('cuda' 或 'cpu')
    """
    return 'cuda' if torch.cuda.is_available() else 'cpu'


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
