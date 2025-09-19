#!/usr/bin/env python3
"""
增强的LNN配置管理器 v2.0

实现科学的配置文件管理：
1. 精简 - 消除参数重复，模块化组织
2. 科学 - 公共参数与特定参数分离
3. 高效 - 智能配置合并和验证
"""

import yaml
import copy
import random
import numpy as np
import torch
from pathlib import Path
from typing import Dict, Any, Optional, Union, List
import warnings


class EnhancedLNNConfigManager:
    """增强的LNN配置管理器 - 支持模块化配置架构"""
    
    def __init__(self, config_root: Union[str, Path] = None):
        """
        初始化配置管理器
        
        Args:
            config_root: 配置文件根目录，默认为当前脚本所在目录
        """
        if config_root is None:
            config_root = Path(__file__).parent
        self.config_root = Path(config_root)
        self.common_dir = self.config_root / "common"
        self.models_dir = self.config_root / "models" 
        self.modes_dir = self.config_root / "modes"
        self.tasks_dir = self.config_root / "tasks"
        self.features_dir = self.config_root / "features"
        
        # 配置缓存
        self._config_cache = {}
        
        # 验证目录结构
        self._validate_directory_structure()
    
    def _validate_directory_structure(self):
        """验证配置目录结构完整性"""
        required_dirs = [self.common_dir, self.models_dir, self.modes_dir, self.tasks_dir]
        for dir_path in required_dirs:
            if not dir_path.exists():
                raise FileNotFoundError(f"必需的配置目录不存在: {dir_path}")
        
        # features目录是可选的，如果不存在则创建
        if not self.features_dir.exists():
            print(f"⚠️ features目录不存在，将创建: {self.features_dir}")
            self.features_dir.mkdir(exist_ok=True)
        
        # 验证关键公共配置文件
        required_common_files = [
            "base.yaml",
            "lnn_defaults.yaml", 
            "training_defaults.yaml",
            "model_life_defaults.yaml"
        ]
        
        for file_name in required_common_files:
            file_path = self.common_dir / file_name
            if not file_path.exists():
                warnings.warn(f"公共配置文件缺失: {file_path}")
    
    def load_common_config(self, config_name: str) -> Dict[str, Any]:
        """
        加载公共配置文件
        
        Args:
            config_name: 配置文件名（不含.yaml后缀）
            
        Returns:
            配置字典
        """
        cache_key = f"common_{config_name}"
        if cache_key not in self._config_cache:
            config_path = self.common_dir / f"{config_name}.yaml"
            with open(config_path, 'r', encoding='utf-8') as f:
                self._config_cache[cache_key] = yaml.safe_load(f)
        
        return copy.deepcopy(self._config_cache[cache_key])
    
    def load_model_config(self, model_type: str) -> Dict[str, Any]:
        """
        加载模型特定配置
        
        Args:
            model_type: 模型类型 (cnn/mlp/lstm)
            
        Returns:
            模型配置字典
        """
        cache_key = f"model_{model_type}"
        if cache_key not in self._config_cache:
            config_path = self.models_dir / f"{model_type}.yaml"
            with open(config_path, 'r', encoding='utf-8') as f:
                self._config_cache[cache_key] = yaml.safe_load(f)
        
        return copy.deepcopy(self._config_cache[cache_key])
    
    def load_task_config(self, task_name: str) -> Dict[str, Any]:
        """
        加载任务特定配置
        
        Args:
            task_name: 任务名称 (cifar100/ptb/creditcardfraud)
            
        Returns:
            任务配置字典
        """
        cache_key = f"task_{task_name}"
        if cache_key not in self._config_cache:
            config_path = self.tasks_dir / f"{task_name}.yaml"
            with open(config_path, 'r', encoding='utf-8') as f:
                self._config_cache[cache_key] = yaml.safe_load(f)
        
        return copy.deepcopy(self._config_cache[cache_key])
    
    def load_mode_config(self, mode_name: str) -> Dict[str, Any]:
        """
        加载训练模式配置
        
        Args:
            mode_name: 模式名称 (beginner/balanced/advanced/aggressive/traditional)
            
        Returns:
            模式配置字典
        """
        cache_key = f"mode_{mode_name}"
        if cache_key not in self._config_cache:
            config_path = self.modes_dir / f"{mode_name}.yaml"
            if config_path.exists():
                with open(config_path, 'r', encoding='utf-8') as f:
                    self._config_cache[cache_key] = yaml.safe_load(f)
            else:
                print(f"⚠️ 模式配置文件不存在: {config_path}")
                return {}
        
        return copy.deepcopy(self._config_cache[cache_key])
    
    def load_feature_config(self, feature_name: str) -> Dict[str, Any]:
        """
        加载功能特性配置
        
        Args:
            feature_name: 功能名称 (enhanced_depth_adjustment/aggressive_evolution/balanced_growth等)
            
        Returns:
            功能配置字典
        """
        cache_key = f"feature_{feature_name}"
        if cache_key not in self._config_cache:
            config_path = self.features_dir / f"{feature_name}.yaml"
            if config_path.exists():
                with open(config_path, 'r', encoding='utf-8') as f:
                    self._config_cache[cache_key] = yaml.safe_load(f)
            else:
                print(f"⚠️ 功能配置文件不存在: {config_path}")
                return {}
        
        return copy.deepcopy(self._config_cache[cache_key])
    
    def load_features_by_switches(self, feature_switches: Dict[str, bool]) -> Dict[str, Any]:
        """
        根据功能开关加载相应的功能配置
        
        Args:
            feature_switches: 功能开关字典，例如 {"enhanced_depth_adjustment": True, "multi_dimensional_importance": True}
            
        Returns:
            合并后的功能配置字典
        """
        combined_features = {}
        
        # 支持的功能配置映射
        feature_config_mapping = {
            # 原有功能
            "enhanced_depth_adjustment": "enhanced_depth_adjustment",
            "aggressive_evolution": "aggressive_evolution", 
            "balanced_growth": "balanced_growth",
            "accuracy_guidance": "accuracy_guidance",
            "enhanced_regeneration": "enhanced_regeneration",
            # 新增功能
            "multi_dimensional_importance": "multi_dimensional_importance",
            "enhanced_life_layers": "enhanced_life_layers",
            "enhanced_training_pipeline": "enhanced_training_pipeline"
        }
        
        for feature_name, enabled in feature_switches.items():
            if feature_name in feature_config_mapping:
                config_file_name = feature_config_mapping[feature_name]
                print(f"  🔧 加载功能配置: {feature_name} -> {config_file_name}")
                feature_config = self.load_feature_config(config_file_name)
                if feature_config:
                    # 根据开关设置功能的enabled状态
                    for config_key in feature_config:
                        if isinstance(feature_config[config_key], dict) and 'enabled' in feature_config[config_key]:
                            feature_config[config_key]['enabled'] = enabled
                    combined_features = self._deep_merge_config(combined_features, feature_config)
            else:
                print(f"  ⚠️ 未知功能配置: {feature_name}")
        
        return combined_features
    
    def build_unified_config(self, task_name: str, 
                           mode_name: Optional[str] = None,
                           custom_overrides: Optional[Dict[str, Any]] = None,
                           model_type: Optional[str] = None) -> Dict[str, Any]:
        """
        构建统一的配置文件
        
        优先级（从低到高）：
        1. 公共基础配置 (base.yaml)
        2. 专门公共配置 (lnn_defaults.yaml, training_defaults.yaml, model_life_defaults.yaml)
        3. 模型特定配置 (cnn.yaml, mlp.yaml, lstm.yaml)
        4. 训练模式配置 (beginner.yaml, balanced.yaml, advanced.yaml, aggressive.yaml, traditional.yaml)
        5. 任务特定配置 (cifar100.yaml, ptb.yaml, creditcardfraud.yaml)
        6. 自定义覆盖配置 (custom_overrides)
        
        Args:
            task_name: 任务名称
            mode_name: 训练模式名称 (beginner/balanced/advanced/aggressive/traditional)
            custom_overrides: 自定义覆盖配置
            model_type: 模型类型，如果为None则自动推断
            
        Returns:
            统一的完整配置字典
        """
        print(f"🔧 构建 {task_name} 任务的统一配置...")
        
        # 1. 加载基础配置
        print("  📋 加载基础配置...")
        unified_config = self.load_common_config("base")
        
        # 2. 加载专门公共配置并合并
        common_configs = [
            ("lnn_defaults", "🧬 LNN核心配置", "lnn"),
            ("training_defaults", "🚀 训练配置", "train"), 
            ("model_life_defaults", "🏗️ 模型生命机制配置", None)
        ]
        
        for config_name, description, target_key in common_configs:
            try:
                print(f"  {description}...")
                common_config = self.load_common_config(config_name)
                
                # 如果指定了目标键，将配置放在该键下
                if target_key:
                    wrapped_config = {target_key: common_config}
                    unified_config = self._deep_merge_config(unified_config, wrapped_config)
                else:
                    unified_config = self._deep_merge_config(unified_config, common_config)
            except FileNotFoundError:
                print(f"  ⚠️  {config_name}.yaml 不存在，跳过")
        
        # 3. 推断并加载模型配置
        if model_type is None:
            model_type = self._infer_model_type(task_name)
        
        if model_type:
            try:
                print(f"  🏗️ 加载 {model_type.upper()} 模型配置...")
                model_config = self.load_model_config(model_type)
                unified_config = self._deep_merge_config(unified_config, model_config)
            except FileNotFoundError:
                print(f"  ⚠️  {model_type}.yaml 不存在，跳过")
        
        # 4. 加载训练模式配置
        if mode_name:
            print(f"  🎯 加载 {mode_name} 模式配置...")
            mode_config = self.load_mode_config(mode_name)
            if mode_config:
                unified_config = self._deep_merge_config(unified_config, mode_config)
        
        # 5. 加载任务特定配置
        print(f"  🎯 加载 {task_name} 任务配置...")
        task_config = self.load_task_config(task_name)
        unified_config = self._deep_merge_config(unified_config, task_config)
        
        # 5.5. 处理LNN功能配置
        if 'lnn_features' in unified_config:
            print("  🔧 处理LNN功能配置...")
            feature_switches = unified_config.get('lnn_features', {})
            feature_configs = self.load_features_by_switches(feature_switches)
            
            # 合并功能配置
            if feature_configs:
                unified_config = self._deep_merge_config(unified_config, feature_configs)
            
            # 应用功能特定的覆盖配置
            if 'feature_overrides' in unified_config:
                print("  🔧 应用功能特定覆盖配置...")
                feature_overrides = unified_config.pop('feature_overrides')
                for feature_name, overrides in feature_overrides.items():
                    if feature_switches.get(feature_name, False):
                        # 将覆盖配置应用到对应的功能配置上
                        if feature_name in unified_config:
                            unified_config[feature_name] = self._deep_merge_config(
                                unified_config.get(feature_name, {}), 
                                overrides
                            )
        
        # 6. 应用自定义覆盖
        if custom_overrides:
            print("  ⚙️ 应用自定义覆盖配置...")
            unified_config = self._deep_merge_config(unified_config, custom_overrides)
        
        # 7. 后处理：确保配置一致性
        print("  🔍 验证配置一致性...")
        self._ensure_config_consistency(unified_config)
        
        # 8. 添加元数据
        unified_config['_meta'] = {
            'task_name': task_name,
            'mode_name': mode_name,
            'model_type': model_type,
            'generated_by': 'EnhancedLNNConfigManager v2.0',
            'config_structure': 'modular'
        }
        
        print(f"✅ {task_name} 统一配置构建完成")
        return unified_config
    
    def _infer_model_type(self, task_name: str) -> Optional[str]:
        """根据任务名称推断模型类型"""
        task_lower = task_name.lower()
        
        if 'cifar' in task_lower:
            return 'cnn'
        elif 'credit' in task_lower or 'fraud' in task_lower:
            return 'mlp'
        elif 'ptb' in task_lower or 'language' in task_lower:
            return 'lstm'
        else:
            print(f"  ⚠️  无法推断任务 {task_name} 的模型类型")
            return None
    
    def _deep_merge_config(self, base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
        """
        深度合并配置字典
        
        Args:
            base: 基础配置
            override: 覆盖配置
            
        Returns:
            合并后的配置
        """
        result = copy.deepcopy(base)
        
        for key, value in override.items():
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                # 递归合并字典
                result[key] = self._deep_merge_config(result[key], value)
            else:
                # 直接覆盖
                result[key] = copy.deepcopy(value)
        
        return result
    
    def _ensure_config_consistency(self, config: Dict[str, Any]) -> None:
        """
        确保配置一致性
        
        Args:
            config: 配置字典，会就地修改
        """
        # 同步LNN参数到模型生命配置
        if 'lnn' in config and 'model_defaults' in config:
            lnn_config = config['lnn']
            model_config = config['model_defaults']
            
            if 'life_config' in model_config:
                life_config = model_config['life_config']
                
                # 同步关键参数
                sync_params = ['life_decay', 'death_threshold', 'kill_fraction_max', 'ema_alpha']
                for param in sync_params:
                    if param in lnn_config:
                        life_config[param] = lnn_config[param]
        
        # 处理训练配置的合并
        if 'train_defaults' in config and 'train' in config:
            # 合并训练默认配置到主训练配置
            train_defaults = config.pop('train_defaults')
            config['train'] = self._deep_merge_config(train_defaults, config.get('train', {}))
        
        # 处理LNN配置的合并
        # 处理遗留的配置键名映射（现在LNN配置已经正确放在lnn键下，无需额外处理）
        pass
        
        # 处理模型配置的合并
        if 'model_defaults' in config and 'model' in config:
            # 合并模型默认配置到主模型配置
            model_defaults = config.pop('model_defaults')
            config['model'] = self._deep_merge_config(model_defaults, config.get('model', {}))
    
    def validate_config(self, config: Dict[str, Any]) -> bool:
        """
        验证配置完整性
        
        Args:
            config: 配置字典
            
        Returns:
            配置是否有效
        """
        required_sections = ['dataset', 'model', 'train']
        
        for section in required_sections:
            if section not in config:
                print(f"❌ 缺少必需的配置段: {section}")
                return False
        
        # 验证数据集配置
        dataset = config['dataset']
        if 'name' not in dataset or 'num_classes' not in dataset:
            print("❌ 数据集配置不完整")
            return False
        
        # 验证模型配置  
        model = config['model']
        if 'backbone' not in model or 'head' not in model:
            print("❌ 模型配置不完整")
            return False
        
        # 验证训练配置
        train = config['train']
        if 'epochs' not in train or 'batch_size' not in train:
            print("❌ 训练配置不完整")
            return False
        
        print("✅ 配置验证通过")
        return True
    
    def save_unified_config(self, config: Dict[str, Any], 
                          output_path: Union[str, Path],
                          add_header: bool = True) -> None:
        """
        保存统一配置到文件
        
        Args:
            config: 配置字典
            output_path: 输出文件路径
            add_header: 是否添加配置头部说明
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            if add_header:
                f.write("# 🚀 生命神经网络统一配置文件\n")
                f.write("# 通过 EnhancedLNNConfigManager v2.0 自动生成\n")
                f.write("#\n")
                
                if '_meta' in config:
                    meta = config['_meta']
                    f.write(f"# 📋 配置信息:\n")
                    f.write(f"#   任务: {meta.get('task_name', 'unknown')}\n")
                    f.write(f"#   模型: {meta.get('model_type', 'unknown')}\n")
                    f.write(f"#   架构: {meta.get('config_structure', 'unknown')}\n")
                
                f.write("#\n")
                f.write("# 💡 配置结构说明:\n")
                f.write("#   这个文件通过公共配置 + 特定配置的方式生成\n")
                f.write("#   公共参数统一管理，特定参数按需覆盖\n")
                f.write("#   实现精简-科学-高效的配置管理\n")
                f.write("\n")
            
            yaml.dump(config, f, default_flow_style=False, allow_unicode=True, indent=2)
        
        print(f"✅ 统一配置已保存到: {output_path}")
    
    def create_optimized_task_config(self, task_name: str,
                                   save_to_file: bool = True,
                                   output_dir: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
        """
        创建优化的任务配置
        
        Args:
            task_name: 任务名称
            save_to_file: 是否保存到文件
            output_dir: 输出目录
            
        Returns:
            优化的配置字典
        """
        print(f"🎯 创建 {task_name} 的优化配置...")
        
        # 构建统一配置
        config = self.build_unified_config(task_name)
        
        # 验证配置
        if not self.validate_config(config):
            raise ValueError(f"任务 {task_name} 的配置验证失败")
        
        # 保存到文件
        if save_to_file:
            if output_dir is None:
                output_dir = self.tasks_dir
            else:
                output_dir = Path(output_dir)
            
            output_path = output_dir / f"{task_name}_unified.yaml"
            self.save_unified_config(config, output_path)
        
        return config
    
    def get_config_summary(self, config: Dict[str, Any]) -> str:
        """
        获取配置摘要信息
        
        Args:
            config: 配置字典
            
        Returns:
            配置摘要字符串
        """
        summary_lines = ["📊 配置摘要:"]
        
        # 基本信息
        if 'experiment' in config:
            summary_lines.append(f"  🔬 实验: {config['experiment']}")
        
        if 'dataset' in config:
            dataset = config['dataset']
            summary_lines.append(f"  📊 数据集: {dataset.get('name', 'unknown')} ({dataset.get('num_classes', '?')} 类)")
        
        if 'model' in config:
            model = config['model']
            summary_lines.append(f"  🏗️ 模型: {model.get('backbone', 'unknown')}")
            if 'head' in model and 'layers' in model['head']:
                layers = model['head']['layers']
                summary_lines.append(f"  🧠 网络结构: {' -> '.join(map(str, layers))}")
        
        if 'train' in config:
            train = config['train']
            summary_lines.append(f"  🚀 训练: {train.get('epochs', '?')} 轮, 批次 {train.get('batch_size', '?')}")
            
            if 'optimizer' in train:
                opt = train['optimizer']
                summary_lines.append(f"  ⚙️ 优化器: {opt.get('name', '?')} (lr={opt.get('lr', '?')})")
        
        if 'lnn' in config:
            lnn = config['lnn']
            summary_lines.append(f"  🧬 LNN: 死亡阈值={lnn.get('death_threshold', '?')}, 手术间隔={lnn.get('surgery_interval_steps', '?')}")
            
            # 添加层级动态变化信息
            if 'layer_dynamics' in lnn:
                layer_dynamics = lnn['layer_dynamics']
                strategy_type = layer_dynamics.get('strategy_type', 'traditional')
                summary_lines.append(f"  🔬 层级策略: {strategy_type}")
                
                # 激进式进化策略信息
                if strategy_type == 'aggressive' and 'aggressive_evolution' in layer_dynamics:
                    aggressive = layer_dynamics['aggressive_evolution']
                    if aggressive.get('enabled', False):
                        summary_lines.append(f"  🚨 激进式进化: 已启用")
                        if aggressive.get('auto_activation', False):
                            summary_lines.append(f"  🤖 自动激活: 准确率<{aggressive.get('activation_conditions', {}).get('accuracy_threshold', '?')}")
                    else:
                        summary_lines.append(f"  🚨 激进式进化: 已配置但未启用")
        
        return "\n".join(summary_lines)


# 便捷函数
def create_task_config(task_name: str, 
                      output_dir: Optional[str] = None,
                      custom_overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    快速创建任务配置的便捷函数
    
    Args:
        task_name: 任务名称
        output_dir: 输出目录
        custom_overrides: 自定义覆盖配置
        
    Returns:
        配置字典
    """
    manager = EnhancedLNNConfigManager()
    
    config = manager.build_unified_config(
        task_name=task_name,
        custom_overrides=custom_overrides
    )
    
    if output_dir:
        output_path = Path(output_dir) / f"{task_name}_enhanced.yaml"
        manager.save_unified_config(config, output_path)
    
    return config


# ============================================================================
# 兼容性函数 - 为了向后兼容 config_utils.py 的接口
# ============================================================================

def load_config(config_path: str) -> Dict[str, Any]:
    """
    加载YAML配置文件，兼容接口（从config_utils.py迁移）
    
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


def build_full_config(task_name: str, model_type: str = None, config_dir: Union[str, Path] = None, 
                     use_enhanced_manager: bool = True) -> Dict[str, Any]:
    """
    构建完整的配置，支持传统方式和增强配置管理器两种模式（从config_utils.py迁移）
    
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
            manager = EnhancedLNNConfigManager(config_dir)
            return manager.build_unified_config(task_name, None, None, model_type)
        except Exception as e:
            print(f"⚠️  增强配置管理器不可用: {e}")
            print("🔄 回退到传统配置加载方式")
    
    # 如果增强管理器失败，直接加载任务配置文件
    if config_dir is None:
        config_dir = Path(__file__).parent
    else:
        config_dir = Path(config_dir)
    
    task_config_path = config_dir / "tasks" / f"{task_name}.yaml"
    with open(task_config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    return config


def validate_config(config: Dict[str, Any]) -> bool:
    """
    验证配置的有效性（从config_utils.py迁移，简化版）
    
    参数:
        config: 要验证的配置字典
    
    返回:
        bool: 配置是否有效
    """
    try:
        # 检查必需的顶级键
        required_keys = ['experiment', 'output_dir', 'dataset', 'train', 'model']
        for key in required_keys:
            if key not in config:
                print(f"⚠️ 缺少必需的配置键: {key}")
                return False
        
        # 检查数据集配置
        if 'name' not in config['dataset']:
            print("⚠️ 数据集配置缺少 'name' 字段")
            return False
        
        # 检查模型配置
        if 'backbone' not in config['model']:
            print("⚠️ 模型配置缺少 'backbone' 字段")
            return False
        
        # 检查训练配置
        train_config = config['train']
        if 'epochs' not in train_config:
            print("⚠️ 训练配置缺少 'epochs' 字段")
            return False
        if 'batch_size' not in train_config:
            print("⚠️ 训练配置缺少 'batch_size' 字段")
            return False
        
        return True
        
    except Exception as e:
        print(f"⚠️ 配置验证出错: {e}")
        return False


def set_global_seed(seed: int) -> None:
    """
    设置全局随机种子（从config_utils.py迁移）
    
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
    确保目录存在，如果不存在则创建（从config_utils.py迁移）
    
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
    获取可用的计算设备（从config_utils.py迁移）
    
    Returns:
        str: 设备名称 ('cuda' 或 'cpu')
    """
    return 'cuda' if torch.cuda.is_available() else 'cpu'


# 便捷函数：用于快速加载任务配置（从config_utils.py迁移）
def load_cifar100_config(config_dir: Union[str, Path] = None) -> Dict[str, Any]:
    """加载CIFAR-100任务的完整配置"""
    return build_full_config('cifar100', 'cnn', config_dir)


def load_creditcard_config(config_dir: Union[str, Path] = None) -> Dict[str, Any]:
    """加载信用卡欺诈检测任务的完整配置"""
    return build_full_config('creditcardfraud', 'mlp', config_dir)


def load_ptb_config(config_dir: Union[str, Path] = None) -> Dict[str, Any]:
    """加载PTB语言模型任务的完整配置"""
    return build_full_config('ptb', 'lstm', config_dir)


if __name__ == "__main__":
    import argparse
    import sys
    
    parser = argparse.ArgumentParser(description="增强的LNN配置管理工具")
    parser.add_argument("task", nargs='?', help="任务名称 (cifar100/ptb/creditcardfraud)")
    parser.add_argument("--mode", "-m", help="训练模式 (beginner/balanced/advanced/aggressive/traditional)")
    parser.add_argument("--output", "-o", help="输出目录") 
    parser.add_argument("--summary", "-s", action="store_true", help="显示配置摘要")
    parser.add_argument("--validate", "-v", action="store_true", help="验证配置")
    parser.add_argument("--list", "-l", action="store_true", help="列出可用的任务和模式")
    
    args = parser.parse_args()
    
    # 创建管理器
    manager = EnhancedLNNConfigManager()
    
    # 处理列表请求
    if args.list:
        print("📋 可用任务:")
        available_tasks = {
            "cifar100": "CIFAR-100图像分类 - 100类自然图像分类任务（推荐新手）",
            "ptb": "Penn Treebank语言模型 - 英语语言建模任务",
            "creditcardfraud": "信用卡欺诈检测 - 二分类欺诈检测任务"
        }
        for task, description in available_tasks.items():
            print(f"  • {task:<15} - {description}")
        
        print("\n🎯 可用模式:")
        available_modes = {
            "beginner": "新手模式 - 简化配置，快速上手，训练稳定（推荐新用户）",
            "balanced": "平衡模式 - 性能与易用性平衡，日常训练推荐设置",
            "advanced": "高级模式 - 全功能开启，更多轮数，追求最佳性能",
            "aggressive": "激进进化模式 - 激进式进化策略，包含救援模式，适合研究实验",
            "traditional": "传统模式 - 原始LNN，无准确率指导，用于对比实验"
        }
        for mode, description in available_modes.items():
            print(f"  • {mode:<12} - {description}")
        
        print(f"\n💡 使用示例:")
        print(f"  # 新手快速开始")
        print(f"  python {Path(__file__).name} cifar100 --mode beginner --summary")
        print(f"  ")
        print(f"  # 研究实验配置")
        print(f"  python {Path(__file__).name} cifar100 --mode aggressive --output ./configs --validate")
        print(f"  ")
        print(f"  # 批量生成配置")
        print(f"  python {Path(__file__).name} ptb --mode balanced --summary --output ./my_configs")
        
        print(f"\n🎯 模式选择建议:")
        print(f"  👶 初次使用: beginner")
        print(f"  📊 日常训练: balanced") 
        print(f"  🚀 追求性能: advanced")
        print(f"  🔬 科研实验: aggressive")
        print(f"  📈 对比基线: traditional")
        
        print(f"\n📚 更多帮助:")
        print(f"  📖 详细文档: life_NN/configs/CLI_USAGE_GUIDE.md")
        print(f"  🔧 配置结构: life_NN/configs/CONFIG_STRUCTURE.md")
        
        sys.exit(0)
    
    # 检查是否提供了task参数
    if not args.task:
        parser.error("请提供任务名称，或使用 --list 查看可用选项")
    
    try:
        # 构建配置
        config = manager.build_unified_config(
            task_name=args.task,
            mode_name=args.mode
        )
        
        # 保存到文件
        if args.output:
            output_dir = Path(args.output)
            output_dir.mkdir(parents=True, exist_ok=True)
            mode_suffix = f"_{args.mode}" if args.mode else ""
            config_file = output_dir / f"{args.task}{mode_suffix}_config.yaml"
            
            with open(config_file, 'w', encoding='utf-8') as f:
                yaml.dump(config, f, default_flow_style=False, allow_unicode=True, indent=2)
            print(f"✅ 配置已保存到: {config_file}")
        
        # 显示摘要
        if args.summary:
            print(f"\n📊 {args.task} 配置摘要:")
            if args.mode:
                print(f"🎯 模式: {args.mode}")
            print(f"🏗️ 模型类型: {config.get('_meta', {}).get('model_type', 'auto')}")
            print(f"🧬 LNN功能: {'启用' if config.get('lnn', {}).get('enabled', True) else '禁用'}")
            if 'accuracy_guidance' in config:
                print(f"🎯 准确率指导: {'启用' if config['accuracy_guidance'].get('enabled', False) else '禁用'}")
            if 'training' in config:
                print(f"🚀 训练轮数: {config['training'].get('epochs', 'N/A')}")
                print(f"📦 批次大小: {config['training'].get('batch_size', 'N/A')}")
        
        # 验证配置
        if args.validate:
            print(f"\n🔍 验证 {args.task} 配置...")
            try:
                # 基本验证
                if 'dataset' in config and 'model' in config:
                    print("✅ 基本配置结构验证通过")
                else:
                    print("⚠️ 配置缺少必要的dataset或model配置")
                
                if args.mode and 'modes' in str(manager.modes_dir):
                    mode_file = manager.modes_dir / f"{args.mode}.yaml"
                    if mode_file.exists():
                        print(f"✅ 模式配置 {args.mode} 验证通过")
                    else:
                        print(f"⚠️ 模式配置文件不存在: {mode_file}")
                
            except Exception as e:
                print(f"❌ 配置验证失败: {e}")
        
        if not args.summary and not args.validate and not args.output:
            print("✅ 配置构建成功!")
            print("💡 使用 --summary 查看配置摘要")
            print("💡 使用 --output <目录> 保存配置文件")
                
    except Exception as e:
        print(f"❌ 配置处理失败: {e}")
        sys.exit(1)


def create_aggressive_evolution_config(task_name: str,
                                     force_poor_network: bool = False,
                                     custom_overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    创建激进式进化策略配置的便捷函数
    
    Args:
        task_name: 任务名称
        force_poor_network: 是否强制创建差网络用于测试进化能力
        custom_overrides: 自定义覆盖配置
        
    Returns:
        激进式进化配置字典
    """
    manager = EnhancedLNNConfigManager()
    
    # 基础激进式进化配置
    aggressive_overrides = {

        'lnn': {
            'layer_dynamics': {
                'strategy_type': 'aggressive',
                'aggressive_evolution': {
                    'enabled': True,
                    'auto_activation': True
                }
            }
        }
    }
    
    # 如果需要强制差网络模式
    if force_poor_network:
        aggressive_overrides.update({
            'model': {
                'head': {
                    'layers': [32, 16]  # 故意设计得很小的网络
                }
            },
            'train': {
                'epochs': 30  # 较少的epoch用于快速测试
            }
        })
    
    # 合并自定义覆盖配置
    if custom_overrides:
        aggressive_overrides = manager._deep_merge_configs(aggressive_overrides, custom_overrides)
    
    config = manager.build_unified_config(
        task_name=task_name,
        custom_overrides=aggressive_overrides
    )
    
    return config


def enable_aggressive_evolution_for_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """
    为现有配置启用激进式进化策略
    
    Args:
        config: 现有配置字典
        
    Returns:
        启用激进式进化的配置字典
    """
    config = copy.deepcopy(config)
    
    # 确保lnn配置存在
    if 'lnn' not in config:
        config['lnn'] = {}
    
    # 确保layer_dynamics配置存在
    if 'layer_dynamics' not in config['lnn']:
        config['lnn']['layer_dynamics'] = {}
    
    # 启用激进式进化策略
    config['lnn']['layer_dynamics']['strategy_type'] = 'aggressive'
    config['lnn']['layer_dynamics']['aggressive_evolution'] = {
        'enabled': True,
        'auto_activation': True
    }
    
    return config
