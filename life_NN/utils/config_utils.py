"""
配置工具模块

提供配置文件加载、验证和环境设置功能，替代原common.config模块。
"""

import os
import sys
import yaml
import random
import numpy as np
import torch
from pathlib import Path
from typing import Dict, Any, Optional


def load_config(config_path: str) -> Dict[str, Any]:
    """
    加载YAML配置文件，支持增强配置管理器
    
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
            sys.path.append(str(config_path.parent.parent))  # 添加configs目录到路径
            from configs.enhanced_config_manager import EnhancedLNNConfigManager
            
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


def validate_config(config: Dict[str, Any]) -> bool:
    """
    验证配置完整性
    
    Args:
        config: 配置字典
        
    Returns:
        bool: 配置是否有效
    """
    # 核心必需配置节
    core_required_sections = ['model']
    
    # 数据配置节（data 或 dataset 二选一）
    has_data_config = 'data' in config or 'dataset' in config
    if not has_data_config:
        print("❌ 缺少必需配置节: data 或 dataset")
        return False
    
    # 检查核心配置节
    for section in core_required_sections:
        if section not in config:
            print(f"❌ 缺少必需配置节: {section}")
            return False
            
    # 检查训练配置
    train_config = config.get('training') or config.get('train')
    if not train_config:
        print("❌ 缺少训练配置节 (training 或 train)")
        return False
        
    # 检查基本训练参数（更灵活的检查）
    if 'epochs' not in train_config:
        print("❌ 缺少必需训练参数: epochs")
        return False
        
    # batch_size 检查
    if 'batch_size' not in train_config:
        print("❌ 缺少必需训练参数: batch_size")
        return False
        
    # 学习率检查 (lr 可能在多个位置)
    has_lr = (
        'lr' in train_config or  # train.lr
        ('optimizer' in train_config and 'lr' in train_config['optimizer']) or  # train.optimizer.lr
        ('optimizer' in config and 'lr' in config['optimizer'])  # 顶级 optimizer.lr
    )
    if not has_lr:
        print("❌ 缺少必需训练参数: lr (应在 train.lr, train.optimizer.lr 或 optimizer.lr)")
        return False
            
    return True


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
    return "cuda" if torch.cuda.is_available() else "cpu"


def merge_configs(base_config: Dict[str, Any], override_config: Dict[str, Any]) -> Dict[str, Any]:
    """
    合并配置字典
    
    Args:
        base_config: 基础配置
        override_config: 覆盖配置
        
    Returns:
        Dict[str, Any]: 合并后的配置
    """
    merged = base_config.copy()
    
    for key, value in override_config.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = merge_configs(merged[key], value)
        else:
            merged[key] = value
            
    return merged


def save_config(config: Dict[str, Any], save_path: str) -> None:
    """
    保存配置到YAML文件
    
    Args:
        config: 配置字典
        save_path: 保存路径
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(save_path, 'w', encoding='utf-8') as f:
        yaml.dump(config, f, default_flow_style=False, allow_unicode=True, indent=2)
