# -*- coding: utf-8 -*-
"""
增强配置管理器

为生命神经网络项目提供统一的配置加载、验证和管理功能。
兼容run_unified_experiment.py的导入需求。

功能包括：
1. 配置文件加载和解析
2. 配置验证和完整性检查
3. 随机种子设置
4. 目录创建工具
5. 增强配置管理器类

作者：Aether Code
创建日期：2025年9月30日
"""

import os
import yaml
import random
import numpy as np
import torch
from pathlib import Path
from typing import Dict, Any, Optional, Union, List


def set_global_seed(seed: int) -> None:
    """
    设置全局随机种子，确保结果可重现
    
    参数:
        seed: 随机种子值
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    # 设置确定性训练模式
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    print(f"Global random seed set to: {seed}")


def ensure_dir(path: Union[str, Path]) -> Path:
    """
    确保目录存在，如不存在则创建
    
    参数:
        path: 目录路径
    
    返回:
        Path: 路径对象
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_config(config_path: Union[str, Path]) -> Dict[str, Any]:
    """
    加载YAML配置文件
    
    参数:
        config_path: 配置文件路径
    
    返回:
        Dict[str, Any]: 配置字典
    
    异常:
        FileNotFoundError: 配置文件不存在
        yaml.YAMLError: YAML格式错误
    """
    config_path = Path(config_path)
    
    if not config_path.exists():
        raise FileNotFoundError(f"配置文件不存在: {config_path}")
    
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        
        print(f"Config file loaded successfully: {config_path.name}")
        return config
        
    except yaml.YAMLError as e:
        raise yaml.YAMLError(f"YAML格式错误: {e}")
    except Exception as e:
        raise RuntimeError(f"Config file loading failed: {e}")


def validate_config(config: Dict[str, Any]) -> bool:
    """
    验证配置文件的完整性和正确性
    
    参数:
        config: 配置字典
    
    返回:
        bool: 验证结果
    """
    try:
        # 检查必需的顶级键
        required_keys = ['dataset', 'model', 'train']
        for key in required_keys:
            if key not in config:
                print(f"X Config validation failed: missing required key '{key}'")
                return False
        
        # 验证数据集配置
        dataset = config.get('dataset', {})
        if not dataset.get('name'):
            print("X Config validation failed: dataset name not specified")
            return False
        
        # 验证模型配置
        model = config.get('model', {})
        if not model.get('backbone'):
            print("X Config validation failed: model backbone not specified")
            return False
        
        # 验证训练配置
        train = config.get('train', {})
        if not train.get('epochs') or train['epochs'] <= 0:
            print("X Config validation failed: training epochs must be greater than 0")
            return False
        
        # 验证LNN配置（如果存在）
        if 'lnn' in config:
            lnn = config['lnn']
            if 'death_threshold' in lnn and lnn['death_threshold'] <= 0:
                print("X Config validation failed: LNN death threshold must be greater than 0")
                return False
            
            if 'life_decay' in lnn and lnn['life_decay'] < 0:
                print("X Config validation failed: LNN life decay rate cannot be negative")
                return False
        
        print("Configuration validation passed")
        return True
        
    except Exception as e:
        print(f"X Error during config validation: {e}")
        return False


class EnhancedLNNConfigManager:
    """
    增强的生命神经网络配置管理器
    
    提供统一的配置加载、验证、合并和管理功能
    """
    
    def __init__(self, config_root: Optional[Path] = None):
        """
        初始化配置管理器
        
        参数:
            config_root: 配置文件根目录
        """
        if config_root is None:
            # 默认配置根目录
            current_dir = Path(__file__).parent
            config_root = current_dir
        
        self.config_root = Path(config_root)
        self.cache = {}  # 配置缓存
        
        print(f"🎛️ 增强配置管理器初始化完成")
        print(f"   📁 配置根目录: {self.config_root}")
    
    def load_config(self, config_path: Union[str, Path]) -> Dict[str, Any]:
        """
        加载配置文件，支持缓存
        
        参数:
            config_path: 配置文件路径
        
        返回:
            Dict[str, Any]: 配置字典
        """
        config_path = Path(config_path)
        
        # 如果是相对路径，转换为绝对路径
        if not config_path.is_absolute():
            config_path = self.config_root / config_path
        
        # 检查缓存
        cache_key = str(config_path)
        if cache_key in self.cache:
            print(f"Config loaded from cache: {config_path.name}")
            return self.cache[cache_key].copy()
        
        # 加载配置
        config = load_config(config_path)
        
        # 缓存配置
        self.cache[cache_key] = config.copy()
        
        return config
    
    def build_unified_config(self, task_name: str, mode: str = "auto") -> Dict[str, Any]:
        """
        构建统一配置，支持配置合并和继承
        
        参数:
            task_name: 任务名称（如 'cifar100', 'credit', 'ptb'）
            mode: 配置模式
        
        返回:
            Dict[str, Any]: 统一配置字典
        """
        # 构建配置文件路径
        if task_name.endswith('_aggressive'):
            # 激进模式配置
            config_file = f"tasks/{task_name}.yaml"
        elif task_name.endswith('_depth_optimized'):
            # 深度优化配置
            config_file = f"tasks/{task_name}.yaml"
        else:
            # 标准任务配置
            config_file = f"tasks/{task_name}.yaml"
        
        # 尝试加载配置
        try:
            config = self.load_config(config_file)
        except FileNotFoundError:
            # 如果文件不存在，尝试加载基础配置
            base_task = task_name.replace('_aggressive', '').replace('_depth_optimized', '')
            config = self.load_config(f"tasks/{base_task}.yaml")
            
            # 根据后缀应用相应的增强
            if '_aggressive' in task_name:
                config = enable_aggressive_evolution_for_config(config)
            elif '_depth_optimized' in task_name:
                config = enable_depth_optimization_for_config(config)
        
        return config
    
    def validate_config(self, config: Dict[str, Any]) -> bool:
        """
        验证配置
        
        参数:
            config: 配置字典
        
        返回:
            bool: 验证结果
        """
        return validate_config(config)
    
    def get_config_summary(self, config: Dict[str, Any]) -> str:
        """
        获取配置摘要信息
        
        参数:
            config: 配置字典
        
        返回:
            str: 配置摘要
        """
        summary = []
        
        # 数据集信息
        dataset = config.get('dataset', {})
        summary.append(f"📊 数据集: {dataset.get('name', 'Unknown')}")
        
        # 模型信息
        model = config.get('model', {})
        summary.append(f"🧠 主干网络: {model.get('backbone', 'Unknown')}")
        
        # 训练信息
        train = config.get('train', {})
        summary.append(f"🚀 训练轮数: {train.get('epochs', 'Unknown')}")
        summary.append(f"📦 批次大小: {train.get('batch_size', 'Unknown')}")
        
        # LNN功能信息
        lnn_features = config.get('lnn_features', {})
        enabled_features = [k for k, v in lnn_features.items() if v is True]
        if enabled_features:
            summary.append(f"🧬 启用的LNN功能: {', '.join(enabled_features)}")
        
        # LNN配置信息
        lnn = config.get('lnn', {})
        if lnn:
            summary.append(f"⚙️ 手术间隔: {lnn.get('surgery_interval_steps', 'Unknown')} 步")
            layer_dynamics = lnn.get('layer_dynamics', {})
            if layer_dynamics.get('enabled'):
                summary.append(f"🏗️ 层级动态调整: {layer_dynamics.get('strategy_type', 'Unknown')} 模式")
        
        return '\n'.join(summary)
    
    def save_unified_config(self, config: Dict[str, Any], output_path: Union[str, Path]) -> None:
        """
        保存统一配置到文件
        
        参数:
            config: 配置字典
            output_path: 输出文件路径
        """
        output_path = Path(output_path)
        ensure_dir(output_path.parent)
        
        try:
            with open(output_path, 'w', encoding='utf-8') as f:
                yaml.dump(config, f, default_flow_style=False, allow_unicode=True, indent=2)
            
            print(f"💾 配置已保存到: {output_path}")
            
        except Exception as e:
            print(f"X Config save failed: {e}")
            raise


def enable_aggressive_evolution_for_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """
    为配置启用激进式进化功能
    
    参数:
        config: 原始配置字典
    
    返回:
        Dict[str, Any]: 启用激进进化的配置
    """
    config = config.copy()
    
    # 启用激进式进化功能
    if 'lnn_features' not in config:
        config['lnn_features'] = {}
    
    config['lnn_features']['aggressive_evolution'] = True
    
    # 调整LNN配置以支持激进进化
    if 'lnn' not in config:
        config['lnn'] = {}
    
    lnn = config['lnn']
    
    # 启用层级动态变化
    if 'layer_dynamics' not in lnn:
        lnn['layer_dynamics'] = {}
    
    layer_dynamics = lnn['layer_dynamics']
    layer_dynamics['enabled'] = True
    layer_dynamics['strategy_type'] = 'enhanced'
    layer_dynamics['safety_mode'] = 'aggressive'
    
    # 激进式进化配置
    if 'aggressive_evolution' not in layer_dynamics:
        layer_dynamics['aggressive_evolution'] = {}
    
    aggressive_evolution = layer_dynamics['aggressive_evolution']
    aggressive_evolution['enabled'] = True
    aggressive_evolution['auto_activation'] = True
    
    print("🚀 已启用激进式进化功能")
    return config


def enable_depth_optimization_for_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """
    为配置启用深度优化功能
    
    参数:
        config: 原始配置字典
    
    返回:
        Dict[str, Any]: 启用深度优化的配置
    """
    config = config.copy()
    
    # 启用深度优化相关功能
    if 'lnn_features' not in config:
        config['lnn_features'] = {}
    
    lnn_features = config['lnn_features']
    lnn_features['enhanced_depth_adjustment'] = True
    lnn_features['balanced_growth'] = True
    lnn_features['accuracy_guidance'] = True
    
    # 调整安全模式为激进
    if 'lnn' not in config:
        config['lnn'] = {}
    
    lnn = config['lnn']
    if 'layer_dynamics' not in lnn:
        lnn['layer_dynamics'] = {}
    
    layer_dynamics = lnn['layer_dynamics']
    layer_dynamics['enabled'] = True
    layer_dynamics['strategy_type'] = 'enhanced'
    layer_dynamics['safety_mode'] = 'aggressive'
    layer_dynamics['layer_change_interval'] = 400  # 增加检查频率
    
    print("🎯 已启用深度优化功能")
    return config


def create_aggressive_evolution_config(base_config: Dict[str, Any]) -> Dict[str, Any]:
    """
    创建激进式进化配置
    
    参数:
        base_config: 基础配置
    
    返回:
        Dict[str, Any]: 激进进化配置
    """
    return enable_aggressive_evolution_for_config(base_config)


def create_task_config(
    task_name: str,
    output_dir: str = "experiments",
    custom_overrides: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    便捷函数：创建任务配置
    
    参数:
        task_name: 任务名称
        output_dir: 输出目录
        custom_overrides: 自定义覆盖配置
    
    返回:
        Dict[str, Any]: 任务配置
    """
    manager = EnhancedLNNConfigManager()
    config = manager.build_unified_config(task_name)
    
    # 设置输出目录
    config['output_dir'] = output_dir
    
    # 应用自定义覆盖
    if custom_overrides:
        config.update(custom_overrides)
    
    return config


# 命令行接口
def main():
    """命令行接口"""
    import argparse
    
    parser = argparse.ArgumentParser(description="增强配置管理器")
    parser.add_argument("task", help="任务名称")
    parser.add_argument("--output", default="experiments", help="输出目录")
    parser.add_argument("--summary", action="store_true", help="显示配置摘要")
    parser.add_argument("--validate", action="store_true", help="验证配置")
    parser.add_argument("--save", help="保存配置到指定文件")
    
    args = parser.parse_args()
    
    try:
        manager = EnhancedLNNConfigManager()
        config = manager.build_unified_config(args.task)
        
        if args.summary:
            print("\n📊 配置摘要:")
            print(manager.get_config_summary(config))
        
        if args.validate:
            is_valid = manager.validate_config(config)
            if is_valid:
                print("Configuration validation passed")
            else:
                print("X Configuration validation failed")
                return 1
        
        if args.save:
            manager.save_unified_config(config, args.save)
        
        return 0
        
    except Exception as e:
        print(f"X Operation failed: {e}")
        return 1


def enable_hierarchical_evolution_for_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """
    为配置启用层级进化策略功能
    
    参数:
        config: 原始配置字典
    
    返回:
        Dict[str, Any]: 启用层级进化策略的配置
    """
    config = config.copy()
    
    # 启用层级进化策略功能
    if 'lnn_features' not in config:
        config['lnn_features'] = {}
    
    lnn_features = config['lnn_features']
    lnn_features['hierarchical_evolution_strategy'] = True
    lnn_features['enhanced_depth_adjustment'] = True
    
    # 调整LNN配置以支持层级进化
    if 'lnn' not in config:
        config['lnn'] = {}
    
    lnn = config['lnn']
    
    # 配置层级进化策略
    if 'hierarchical_evolution' not in lnn:
        lnn['hierarchical_evolution'] = {}
    
    hierarchical_evolution = lnn['hierarchical_evolution']
    hierarchical_evolution['enabled'] = True
    hierarchical_evolution['algorithm_version'] = 'improved_v2.0'
    hierarchical_evolution['safe_mode'] = True
    hierarchical_evolution['max_network_depth'] = 20
    
    # 启用层级动态变化
    if 'layer_dynamics' not in lnn:
        lnn['layer_dynamics'] = {}
    
    layer_dynamics = lnn['layer_dynamics']
    layer_dynamics['enabled'] = True
    layer_dynamics['strategy_type'] = 'enhanced'
    layer_dynamics['safety_mode'] = 'aggressive'
    layer_dynamics['layer_change_interval'] = 200  # 更频繁的检查
    
    return config


def validate_hierarchical_evolution_config(config: Dict[str, Any]) -> List[str]:
    """
    验证层级进化策略配置的有效性
    
    参数:
        config: 配置字典
    
    返回:
        List[str]: 验证错误列表，空列表表示验证通过
    """
    errors = []
    
    # 检查基本结构
    if 'lnn' not in config:
        errors.append("缺少 'lnn' 配置节")
        return errors
    
    lnn = config['lnn']
    
    # 检查层级进化配置
    if 'hierarchical_evolution' in lnn:
        hierarchical_evolution = lnn['hierarchical_evolution']
        
        # 检查必需的参数
        required_params = ['enabled', 'algorithm_version', 'max_network_depth']
        for param in required_params:
            if param not in hierarchical_evolution:
                errors.append(f"层级进化配置缺少必需参数: {param}")
        
        # 检查网络深度限制
        max_depth = hierarchical_evolution.get('max_network_depth', 0)
        if not isinstance(max_depth, int) or max_depth <= 0:
            errors.append("max_network_depth 必须为正整数")
        elif max_depth > 50:
            errors.append("max_network_depth 不应超过50（建议20以内）")
    
    # 检查layer_dynamics配置
    if 'layer_dynamics' in lnn:
        layer_dynamics = lnn['layer_dynamics']
        
        if layer_dynamics.get('enabled', False):
            # 检查策略类型
            strategy_type = layer_dynamics.get('strategy_type', '')
            valid_strategies = ['basic', 'enhanced', 'adaptive']
            if strategy_type not in valid_strategies:
                errors.append(f"无效的层级动态策略类型: {strategy_type}")
            
            # 检查安全模式
            safety_mode = layer_dynamics.get('safety_mode', '')
            valid_safety_modes = ['conservative', 'balanced', 'aggressive']
            if safety_mode not in valid_safety_modes:
                errors.append(f"无效的安全模式: {safety_mode}")
    
    # 检查功能开关一致性
    lnn_features = config.get('lnn_features', {})
    if lnn_features.get('hierarchical_evolution_strategy', False):
        if not lnn.get('hierarchical_evolution', {}).get('enabled', False):
            errors.append("层级进化策略功能开关已启用，但配置中未启用")
    
    return errors


def get_hierarchical_evolution_summary(config: Dict[str, Any]) -> str:
    """
    获取层级进化策略配置摘要
    
    参数:
        config: 配置字典
    
    返回:
        str: 配置摘要
    """
    summary_parts = []
    
    # 检查是否启用层级进化策略
    lnn_features = config.get('lnn_features', {})
    if not lnn_features.get('hierarchical_evolution_strategy', False):
        return "🚫 层级进化策略: 未启用"
    
    summary_parts.append("🧬 层级进化策略: 已启用")
    
    # 获取具体配置信息
    lnn = config.get('lnn', {})
    hierarchical_evolution = lnn.get('hierarchical_evolution', {})
    
    if hierarchical_evolution:
        # 算法版本
        algorithm_version = hierarchical_evolution.get('algorithm_version', 'Unknown')
        summary_parts.append(f"   📊 算法版本: {algorithm_version}")
        
        # 安全模式
        safe_mode = hierarchical_evolution.get('safe_mode', False)
        summary_parts.append(f"   🛡️ 安全模式: {'启用' if safe_mode else '禁用'}")
        
        # 最大深度限制
        max_depth = hierarchical_evolution.get('max_network_depth', 'Unknown')
        summary_parts.append(f"   📏 最大深度限制: {max_depth}层")
    
    # 层级动态配置
    layer_dynamics = lnn.get('layer_dynamics', {})
    if layer_dynamics.get('enabled', False):
        strategy_type = layer_dynamics.get('strategy_type', 'Unknown')
        safety_mode = layer_dynamics.get('safety_mode', 'Unknown')
        summary_parts.append(f"   🎯 动态策略: {strategy_type} ({safety_mode})")
    
    return '\n'.join(summary_parts)


if __name__ == "__main__":
    exit(main())
