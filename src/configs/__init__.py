# -*- coding: utf-8 -*-
"""
配置模块
========

提供基础配置和LNN配置的统一访问接口。

模块组成：
- config_loader: YAML配置加载器，支持继承和覆盖
- config_validator: 配置验证器
- config_utils: 配置工具函数
- lnn_config: LNN训练配置（旧版，向后兼容）

使用示例:
    from configs import ConfigLoader, ConfigValidator
    
    loader = ConfigLoader()
    config = loader.load('configs/experiments/my_exp.yaml')
    
    validator = ConfigValidator()
    validator.validate(config)
"""

from .base_config import *
from . import lnn_config

# 新的YAML配置系统
from .config_loader import ConfigLoader, parse_overrides, get_default_config
from .config_validator import ConfigValidator, ValidationResult, ValidationLevel
from .config_utils import (
    print_config,
    config_diff,
    print_config_diff,
    flatten_config,
    unflatten_config,
    config_to_args_namespace,
    merge_args_to_config,
    get_experiment_name,
    save_config_snapshot,
    get_key_hyperparameters,
)

__all__ = [
    # 旧版配置（向后兼容）
    'lnn_config',
    
    # 新版YAML配置系统
    'ConfigLoader',
    'ConfigValidator',
    'ValidationResult',
    'ValidationLevel',
    'parse_overrides',
    'get_default_config',
    'print_config',
    'config_diff',
    'print_config_diff',
    'flatten_config',
    'unflatten_config',
    'config_to_args_namespace',
    'merge_args_to_config',
    'get_experiment_name',
    'save_config_snapshot',
    'get_key_hyperparameters',
]

