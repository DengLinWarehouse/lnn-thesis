# -*- coding: utf-8 -*-
"""
配置工具函数
============

提供配置相关的辅助函数：
1. 配置打印
2. 配置diff
3. 配置转换
4. 配置合并

创建日期: 2026-01-27
"""

import yaml
import copy
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime


def print_config(config: Dict[str, Any], title: str = "配置信息"):
    """
    格式化打印配置
    
    Args:
        config: 配置字典
        title: 标题
    """
    print("\n" + "=" * 60)
    print(f"  {title}")
    print("=" * 60)
    
    # 排除 _meta 字段
    config_to_print = {k: v for k, v in config.items() if not k.startswith('_')}
    
    yaml_str = yaml.dump(config_to_print, allow_unicode=True, 
                         default_flow_style=False, sort_keys=False)
    print(yaml_str)
    print("=" * 60)


def config_diff(config1: Dict, config2: Dict, 
                name1: str = "config1", name2: str = "config2") -> List[str]:
    """
    对比两个配置的差异
    
    Args:
        config1: 配置1
        config2: 配置2
        name1: 配置1名称
        name2: 配置2名称
        
    Returns:
        差异描述列表
    """
    diffs = []
    
    def compare(d1: Any, d2: Any, path: str = ""):
        if isinstance(d1, dict) and isinstance(d2, dict):
            all_keys = set(d1.keys()) | set(d2.keys())
            for key in sorted(all_keys):
                new_path = f"{path}.{key}" if path else key
                if key not in d1:
                    diffs.append(f"+ {new_path}: {d2[key]} (仅在 {name2} 中)")
                elif key not in d2:
                    diffs.append(f"- {new_path}: {d1[key]} (仅在 {name1} 中)")
                else:
                    compare(d1[key], d2[key], new_path)
        elif d1 != d2:
            diffs.append(f"~ {path}: {d1} -> {d2}")
    
    compare(config1, config2)
    return diffs


def print_config_diff(config1: Dict, config2: Dict,
                      name1: str = "config1", name2: str = "config2"):
    """
    打印配置差异
    
    Args:
        config1: 配置1
        config2: 配置2
        name1: 配置1名称
        name2: 配置2名称
    """
    diffs = config_diff(config1, config2, name1, name2)
    
    print(f"\n配置对比: {name1} vs {name2}")
    print("-" * 50)
    
    if not diffs:
        print("  (无差异)")
    else:
        for diff in diffs:
            print(f"  {diff}")
    
    print("-" * 50)


def flatten_config(config: Dict, sep: str = ".") -> Dict[str, Any]:
    """
    将嵌套配置展平
    
    Args:
        config: 嵌套配置字典
        sep: 分隔符
        
    Returns:
        展平后的字典
        
    示例:
        {'a': {'b': 1}} -> {'a.b': 1}
    """
    flat = {}
    
    def flatten(d: Dict, prefix: str = ""):
        for key, value in d.items():
            new_key = f"{prefix}{sep}{key}" if prefix else key
            if isinstance(value, dict):
                flatten(value, new_key)
            else:
                flat[new_key] = value
    
    flatten(config)
    return flat


def unflatten_config(flat_config: Dict[str, Any], sep: str = ".") -> Dict:
    """
    将展平的配置还原为嵌套
    
    Args:
        flat_config: 展平的配置
        sep: 分隔符
        
    Returns:
        嵌套配置字典
        
    示例:
        {'a.b': 1} -> {'a': {'b': 1}}
    """
    result = {}
    
    for key, value in flat_config.items():
        keys = key.split(sep)
        current = result
        for k in keys[:-1]:
            if k not in current:
                current[k] = {}
            current = current[k]
        current[keys[-1]] = value
    
    return result


def config_to_args_namespace(config: Dict) -> 'argparse.Namespace':
    """
    将配置转换为 argparse.Namespace 对象
    
    用于兼容现有基于 argparse 的训练脚本
    
    Args:
        config: 配置字典
        
    Returns:
        Namespace 对象
    """
    import argparse
    
    # 展平配置
    flat = flatten_config(config, sep='_')
    
    # 转换键名（用下划线替换点）
    args_dict = {}
    for key, value in flat.items():
        # 将 a_b_c 转换为 a_b_c（argparse 风格）
        args_key = key.replace('.', '_')
        args_dict[args_key] = value
    
    return argparse.Namespace(**args_dict)


def merge_args_to_config(config: Dict, args: 'argparse.Namespace', 
                         mapping: Optional[Dict[str, str]] = None) -> Dict:
    """
    将 argparse 参数合并到配置中
    
    Args:
        config: 基础配置
        args: argparse 参数
        mapping: 参数名到配置路径的映射，如 {'lr': 'training.optimizer.lr'}
        
    Returns:
        合并后的配置
    """
    result = copy.deepcopy(config)
    
    # 默认映射
    default_mapping = {
        'epochs': 'training.epochs',
        'lr': 'training.optimizer.lr',
        'batch_size': 'data.batch_size',
        'name': 'experiment.name',
        'use_filter_aware': 'evolution.filter_aware.enabled',
        'filter_importance_weight': 'evolution.filter_aware.importance_weight',
        'connection_prune_ratio': 'evolution.pruning.connection_ratio',
        'filter_prune_ratio': 'evolution.pruning.filter_ratio',
        'connection_grow_ratio': 'evolution.growth.connection_ratio',
        'filter_grow_ratio': 'evolution.growth.filter_ratio',
    }
    
    if mapping:
        default_mapping.update(mapping)
    
    # 遍历 args 属性
    for arg_name, config_path in default_mapping.items():
        if hasattr(args, arg_name):
            value = getattr(args, arg_name)
            if value is not None:
                # 设置嵌套值
                keys = config_path.split('.')
                current = result
                for key in keys[:-1]:
                    if key not in current:
                        current[key] = {}
                    current = current[key]
                current[keys[-1]] = value
    
    return result


def get_experiment_name(config: Dict) -> str:
    """
    生成实验名称
    
    如果配置中指定了名称则使用，否则自动生成
    
    Args:
        config: 配置字典
        
    Returns:
        实验名称
    """
    name = config.get('experiment', {}).get('name')
    
    if name:
        return name
    
    # 自动生成名称
    model_type = config.get('model', {}).get('type', 'unknown')
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    # 添加关键特征
    features = []
    if config.get('evolution', {}).get('filter_aware', {}).get('enabled'):
        alpha = config.get('evolution', {}).get('filter_aware', {}).get('importance_weight', 0.5)
        features.append(f"fa{alpha}")
    
    feature_str = "_".join(features) if features else ""
    
    if feature_str:
        return f"{model_type}_{feature_str}_{timestamp}"
    else:
        return f"{model_type}_{timestamp}"


def save_config_snapshot(config: Dict, save_dir: str, filename: str = "config.yaml"):
    """
    保存配置快照
    
    Args:
        config: 配置字典
        save_dir: 保存目录
        filename: 文件名
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    save_path = save_dir / filename
    
    # 添加保存时间戳
    config_with_meta = copy.deepcopy(config)
    if '_meta' not in config_with_meta:
        config_with_meta['_meta'] = {}
    config_with_meta['_meta']['saved_at'] = datetime.now().isoformat()
    
    with open(save_path, 'w', encoding='utf-8') as f:
        yaml.dump(config_with_meta, f, allow_unicode=True,
                 default_flow_style=False, sort_keys=False)
    
    return save_path


def get_key_hyperparameters(config: Dict) -> Dict[str, Any]:
    """
    提取关键超参数
    
    用于实验摘要和对比
    
    Args:
        config: 配置字典
        
    Returns:
        关键超参数字典
    """
    return {
        'model_type': config.get('model', {}).get('type'),
        'epochs': config.get('training', {}).get('epochs'),
        'lr': config.get('training', {}).get('optimizer', {}).get('lr'),
        'batch_size': config.get('data', {}).get('batch_size'),
        'filter_aware_enabled': config.get('evolution', {}).get('filter_aware', {}).get('enabled', False),
        'filter_importance_weight': config.get('evolution', {}).get('filter_aware', {}).get('importance_weight'),
        'connection_prune_ratio': config.get('evolution', {}).get('pruning', {}).get('connection_ratio'),
        'filter_prune_ratio': config.get('evolution', {}).get('pruning', {}).get('filter_ratio'),
    }


if __name__ == '__main__':
    # 测试代码
    config1 = {
        'training': {
            'epochs': 100,
            'optimizer': {'lr': 0.001}
        },
        'evolution': {
            'filter_aware': {'enabled': True, 'importance_weight': 0.5}
        }
    }
    
    config2 = {
        'training': {
            'epochs': 50,  # 不同
            'optimizer': {'lr': 0.001}
        },
        'evolution': {
            'filter_aware': {'enabled': True, 'importance_weight': 0.7}  # 不同
        }
    }
    
    print("配置展平测试:")
    flat = flatten_config(config1)
    print(f"  {flat}")
    
    print("\n配置还原测试:")
    restored = unflatten_config(flat)
    print(f"  {restored}")
    
    print("\n配置diff测试:")
    print_config_diff(config1, config2, "baseline", "experiment")
    
    print("\n关键超参数提取:")
    print(f"  {get_key_hyperparameters(config1)}")

