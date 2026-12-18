# -*- coding: utf-8 -*-
"""
YAML配置加载器
==============

功能：
1. 加载YAML配置文件
2. 支持配置继承（_base_）
3. 支持命令行覆盖
4. 配置合并与深度更新

创建日期: 2026-01-27
"""

import yaml
import copy
from pathlib import Path
from typing import Dict, Any, List, Optional, Union


class ConfigLoader:
    """
    YAML配置加载器
    
    支持：
    - 配置文件继承 (_base_)
    - 深度合并
    - 命令行覆盖
    
    示例:
        loader = ConfigLoader()
        config = loader.load('configs/experiments/unified_budget_targeted.yaml')
        
        # 带命令行覆盖
        config = loader.load('config.yaml', overrides={'training.epochs': 50})
    """
    
    def __init__(self, config_dir: str = None):
        """
        初始化配置加载器
        
        Args:
            config_dir: 配置文件根目录，默认为当前目录
        """
        if config_dir is None:
            # 默认使用 src/configs 目录
            self.config_dir = Path(__file__).parent
        else:
            self.config_dir = Path(config_dir)
    
    def load(self, config_path: str, overrides: Optional[Dict] = None) -> Dict[str, Any]:
        """
        加载配置文件
        
        Args:
            config_path: 配置文件路径（相对于config_dir或绝对路径）
            overrides: 覆盖参数字典，支持嵌套键（如 {'training.epochs': 50}）
            
        Returns:
            合并后的配置字典
        """
        config_path = self._resolve_path(config_path)
        
        if not config_path.exists():
            raise FileNotFoundError(f"配置文件不存在: {config_path}")
        
        # 加载配置（处理继承）
        config = self._load_with_base(config_path)
        
        # 应用覆盖
        if overrides:
            config = self._apply_overrides(config, overrides)
        
        # 添加元信息
        config['_meta'] = {
            'config_source': str(config_path),
            'overrides': overrides or {}
        }
        
        return config
    
    def _load_with_base(self, config_path: Path) -> Dict[str, Any]:
        """
        递归加载配置文件，处理 _base_ 继承
        
        Args:
            config_path: 配置文件路径
            
        Returns:
            合并后的配置字典
        """
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f) or {}
        
        # 处理继承
        if '_base_' in config:
            base_paths = config.pop('_base_')
            if isinstance(base_paths, str):
                base_paths = [base_paths]
            
            # 从第一个基类开始，逐个合并
            merged = {}
            for base_path in base_paths:
                base_full_path = self._resolve_path(base_path, config_path.parent)
                if not base_full_path.exists():
                    raise FileNotFoundError(f"基础配置文件不存在: {base_full_path}")
                base_config = self._load_with_base(base_full_path)
                merged = self._deep_merge(merged, base_config)
            
            # 当前配置覆盖基类
            config = self._deep_merge(merged, config)
        
        return config
    
    def _deep_merge(self, base: Dict, override: Dict) -> Dict:
        """
        深度合并两个字典
        
        Args:
            base: 基础字典
            override: 覆盖字典
            
        Returns:
            合并后的字典
        """
        result = copy.deepcopy(base)
        
        for key, value in override.items():
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                result[key] = self._deep_merge(result[key], value)
            else:
                result[key] = copy.deepcopy(value)
        
        return result
    
    def _apply_overrides(self, config: Dict, overrides: Dict) -> Dict:
        """
        应用覆盖参数
        
        支持嵌套键，如 {'training.epochs': 50} 或 {'training': {'epochs': 50}}
        
        Args:
            config: 原始配置
            overrides: 覆盖参数
            
        Returns:
            覆盖后的配置
        """
        result = copy.deepcopy(config)
        
        for key, value in overrides.items():
            if '.' in key:
                # 嵌套键，如 'training.epochs'
                keys = key.split('.')
                current = result
                for k in keys[:-1]:
                    if k not in current:
                        current[k] = {}
                    current = current[k]
                current[keys[-1]] = value
            elif isinstance(value, dict) and key in result and isinstance(result[key], dict):
                # 字典类型，深度合并
                result[key] = self._deep_merge(result[key], value)
            else:
                result[key] = value
        
        return result
    
    def _resolve_path(self, path: str, base_dir: Path = None) -> Path:
        """
        解析配置文件路径
        
        Args:
            path: 路径字符串
            base_dir: 基础目录（用于相对路径解析）
            
        Returns:
            解析后的绝对路径
        """
        path = Path(path)
        
        # 绝对路径直接返回
        if path.is_absolute():
            return path
        
        # 如果指定了基础目录，相对于基础目录解析
        if base_dir:
            resolved = (base_dir / path).resolve()
            if resolved.exists():
                return resolved
        
        # 相对于配置目录解析
        resolved = (self.config_dir / path).resolve()
        if resolved.exists():
            return resolved
        
        # 相对于当前工作目录解析
        resolved = Path.cwd() / path
        if resolved.exists():
            return resolved.resolve()
        
        # 返回配置目录下的路径（即使不存在）
        return (self.config_dir / path).resolve()
    
    def save(self, config: Dict, save_path: str, exclude_meta: bool = True):
        """
        保存配置到YAML文件
        
        Args:
            config: 配置字典
            save_path: 保存路径
            exclude_meta: 是否排除 _meta 字段
        """
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        config_to_save = copy.deepcopy(config)
        if exclude_meta and '_meta' in config_to_save:
            del config_to_save['_meta']
        
        with open(save_path, 'w', encoding='utf-8') as f:
            yaml.dump(config_to_save, f, allow_unicode=True, 
                     default_flow_style=False, sort_keys=False)


def parse_overrides(override_list: List[str]) -> Dict[str, Any]:
    """
    解析命令行覆盖参数列表
    
    格式：key1.key2=value
    示例：['training.epochs=50', 'evolution.budget_targeted.target_filter_ratio=0.05']
    
    Args:
        override_list: 覆盖参数列表
        
    Returns:
        解析后的字典
    """
    overrides = {}
    
    for item in override_list:
        if '=' not in item:
            raise ValueError(f"无效的覆盖参数格式: {item}，应为 key=value")
        
        key, value = item.split('=', 1)
        key = key.strip()
        value = value.strip()
        
        # 类型推断
        parsed_value = _infer_type(value)
        overrides[key] = parsed_value
    
    return overrides


def _infer_type(value: str) -> Any:
    """
    推断字符串值的类型
    
    Args:
        value: 字符串值
        
    Returns:
        转换后的值
    """
    # None
    if value.lower() in ('none', 'null', '~'):
        return None
    
    # Boolean
    if value.lower() in ('true', 'yes', 'on'):
        return True
    if value.lower() in ('false', 'no', 'off'):
        return False
    
    # Integer
    try:
        return int(value)
    except ValueError:
        pass
    
    # Float
    try:
        return float(value)
    except ValueError:
        pass
    
    # List (简单格式: [1,2,3])
    if value.startswith('[') and value.endswith(']'):
        try:
            items = value[1:-1].split(',')
            return [_infer_type(item.strip()) for item in items if item.strip()]
        except:
            pass
    
    # String
    return value


def get_default_config() -> Dict[str, Any]:
    """
    获取默认配置
    
    Returns:
        默认配置字典
    """
    return {
        'experiment': {
            'name': None,
            'description': '',
            'tags': [],
            'seed': 42,
        },
        'device': {
            'type': 'auto',
            'gpu_id': 0,
            'amp': False,
            'num_workers': -1,  # -1 = 自动推断
        },
        'data': {
            'dataset': 'covid_ct',
            'data_root': './data/input_data',
            'num_classes': 3,
            'batch_size': 32,
            'train_ratio': 0.9,
            'input_size': 224,
        },
        'model': {
            'type': 'UnifiedLifeResNet50',
            'in_channels': 3,
            'pretrained': False,
        },
        'training': {
            'epochs': 100,
            'optimizer': {
                'type': 'Adam',
                'lr': 0.001,
                'weight_decay': 0.0001,
            },
            'scheduler': {
                'type': 'cosine',
                'eta_min': 0.00001,
            },
        },
        'evolution': {
            'enabled': True,
            'pruning': {
                'connection_ratio': 0.1,
                'filter_ratio': 0.0,
            },
            'growth': {
                'connection_ratio': 0.05,
                'filter_ratio': 0.05,
            },
            'budget_targeted': {
                'target_filter_ratio': 0.05,
                'target_prune_intensity': 0.9,
                'max_deaths': -1,
            },
        },
        'output': {
            'save_dir': './experiments',
            'save_best': True,
            'save_last': True,
        },
        'recording': {
            'enabled': True,
            'save_config': True,
            'save_environment': True,
        },
    }


if __name__ == '__main__':
    # 测试代码
    loader = ConfigLoader()
    
    # 测试类型推断
    print("类型推断测试:")
    test_values = ['100', '3.14', 'true', 'false', 'none', 'hello', '[1,2,3]']
    for v in test_values:
        print(f"  '{v}' -> {_infer_type(v)} ({type(_infer_type(v)).__name__})")
    
    # 测试覆盖解析
    print("\n覆盖参数解析测试:")
    overrides = parse_overrides(['training.epochs=50', 'evolution.budget_targeted.target_filter_ratio=0.05'])
    print(f"  {overrides}")

