# -*- coding: utf-8 -*-
"""
配置模块
========

YAML 配置系统，提供配置加载、验证、工具函数。

模块组成：
- config_loader: YAML配置加载器，支持继承和覆盖
- config_validator: 配置验证器
- config_utils: 配置工具函数

使用示例:
    from configs import ConfigLoader, ConfigValidator

    loader = ConfigLoader()
    config = loader.load('configs/experiments/my_exp.yaml')

    validator = ConfigValidator()
    validator.validate(config)
"""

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
