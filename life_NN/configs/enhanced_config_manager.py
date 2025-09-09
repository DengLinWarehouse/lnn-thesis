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
        self.tasks_dir = self.config_root / "tasks"
        
        # 配置缓存
        self._config_cache = {}
        
        # 验证目录结构
        self._validate_directory_structure()
    
    def _validate_directory_structure(self):
        """验证配置目录结构完整性"""
        required_dirs = [self.common_dir, self.models_dir, self.tasks_dir]
        for dir_path in required_dirs:
            if not dir_path.exists():
                raise FileNotFoundError(f"必需的配置目录不存在: {dir_path}")
        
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
    
    def build_unified_config(self, task_name: str, 
                           custom_overrides: Optional[Dict[str, Any]] = None,
                           model_type: Optional[str] = None) -> Dict[str, Any]:
        """
        构建统一的配置文件
        
        优先级（从低到高）：
        1. 公共基础配置 (base.yaml)
        2. 专门公共配置 (lnn_defaults.yaml, training_defaults.yaml, model_life_defaults.yaml)
        3. 模型特定配置 (cnn.yaml, mlp.yaml, lstm.yaml)
        4. 任务特定配置 (cifar100.yaml, ptb.yaml, creditcardfraud.yaml)
        5. 自定义覆盖配置 (custom_overrides)
        
        Args:
            task_name: 任务名称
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
        
        # 4. 加载任务特定配置
        print(f"  🎯 加载 {task_name} 任务配置...")
        task_config = self.load_task_config(task_name)
        unified_config = self._deep_merge_config(unified_config, task_config)
        
        # 5. 应用自定义覆盖
        if custom_overrides:
            print("  ⚙️ 应用自定义覆盖配置...")
            unified_config = self._deep_merge_config(unified_config, custom_overrides)
        
        # 6. 后处理：确保配置一致性
        print("  🔍 验证配置一致性...")
        self._ensure_config_consistency(unified_config)
        
        # 7. 添加元数据
        unified_config['_meta'] = {
            'task_name': task_name,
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


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="增强的LNN配置管理工具")
    parser.add_argument("task", help="任务名称 (cifar100/ptb/creditcardfraud)")
    parser.add_argument("--output", "-o", help="输出目录") 
    parser.add_argument("--summary", "-s", action="store_true", help="显示配置摘要")
    parser.add_argument("--validate", "-v", action="store_true", help="验证配置")
    
    args = parser.parse_args()
    
    # 创建管理器
    manager = EnhancedLNNConfigManager()
    
    try:
        # 构建配置
        config = manager.create_optimized_task_config(
            task_name=args.task,
            save_to_file=bool(args.output),
            output_dir=args.output
        )
        
        # 显示摘要
        if args.summary:
            print("\n" + manager.get_config_summary(config))
        
        # 验证配置
        if args.validate:
            print(f"\n🔍 验证 {args.task} 配置...")
            is_valid = manager.validate_config(config)
            if is_valid:
                print("✅ 配置验证通过")
            else:
                print("❌ 配置验证失败")
                
    except Exception as e:
        print(f"❌ 配置处理失败: {e}")
