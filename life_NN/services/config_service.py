"""
统一配置服务

这个服务解决了配置管理冗余的问题，将原来的两个配置管理器
（enhanced_config_manager.py 和 simplified_config_manager.py）
统一为一个服务，通过策略模式支持不同的配置复杂度。

主要功能：
1. 统一的配置加载接口
2. 支持简单和高级两种配置策略
3. 自动选择最适合的配置策略
4. 配置验证和缓存管理

作者: DengLinWarehouse
版本: 1.0
日期: 2025年9月22日
"""

from typing import Dict, Any, List, Optional
from pathlib import Path
import copy

# 导入核心接口和基础类
from ..core.interfaces.config_interface import IConfigService, IConfigStrategy
from ..core.base_classes.base_service import BaseService
from ..core.base_classes.base_config_strategy import BaseConfigStrategy


class SimpleConfigStrategy(BaseConfigStrategy):
    """
    简单配置策略
    
    这个策略实现3层配置架构：
    1. base.yaml - 基础配置
    2. models/ - 模型配置
    3. tasks/ - 任务配置
    
    适合新手用户，配置简单易懂。
    """
    
    def __init__(self):
        """初始化简单配置策略"""
        super().__init__("simple")
        print("🎯 初始化简单配置策略（3层架构）")
    
    def load_config(self, task_name: str, config_root: Path) -> Dict[str, Any]:
        """
        加载简单配置
        
        参数说明：
            task_name (str): 任务名称，如 "cifar100"
            config_root (Path): 配置文件根目录
            
        返回值：
            Dict[str, Any]: 合并后的完整配置
            
        加载顺序：
            1. 先加载 simplified/base.yaml（基础配置）
            2. 再加载 simplified/models/xxx.yaml（模型配置）
            3. 最后加载 simplified/tasks/xxx.yaml（任务配置）
            4. 按顺序合并，后加载的会覆盖先加载的相同键
        """
        print(f"📋 开始加载简单配置: {task_name}")
        
        # 定义配置文件路径
        simplified_dir = config_root / "simplified"
        base_file = simplified_dir / "base.yaml"
        
        # 1. 加载基础配置
        print("1️⃣ 加载基础配置...")
        base_config = self._load_yaml_file(base_file)
        
        # 2. 加载模型配置（根据任务推断模型类型）
        print("2️⃣ 加载模型配置...")
        model_type = self._infer_model_type(task_name)
        model_file = simplified_dir / "models" / f"{model_type}.yaml"
        model_config = self._load_yaml_file(model_file)
        
        # 3. 加载任务配置
        print("3️⃣ 加载任务配置...")
        task_file = simplified_dir / "tasks" / f"{task_name}.yaml"
        task_config = self._load_yaml_file(task_file)
        
        # 4. 按顺序合并配置
        print("4️⃣ 合并配置...")
        result = base_config
        result = self._merge_configs(result, model_config)
        result = self._merge_configs(result, task_config)
        
        print(f"✅ 简单配置加载完成: {task_name}")
        return result
    
    def validate_config(self, config: Dict[str, Any]) -> bool:
        """
        验证简单配置
        
        参数说明：
            config (Dict[str, Any]): 要验证的配置
            
        返回值：
            bool: 验证结果
        """
        # 定义简单配置必须包含的键
        required_keys = [
            'model',           # 模型配置
            'training',        # 训练配置
            'data'            # 数据配置
        ]
        
        return self._validate_required_keys(config, required_keys)
    
    def _infer_model_type(self, task_name: str) -> str:
        """
        根据任务名称推断模型类型
        
        参数说明：
            task_name (str): 任务名称
            
        返回值：
            str: 模型类型名称
        """
        # 任务到模型的映射关系
        task_to_model = {
            'cifar100': 'cnn',      # 图像分类用CNN
            'credit': 'mlp',        # 表格数据用MLP
            'ptb': 'lstm'           # 文本数据用LSTM
        }
        
        model_type = task_to_model.get(task_name, 'mlp')
        print(f"🔍 推断模型类型: {task_name} -> {model_type}")
        return model_type


class AdvancedConfigStrategy(BaseConfigStrategy):
    """
    高级配置策略
    
    这个策略实现5层配置架构：
    1. common/ - 公共配置
    2. features/ - 功能配置
    3. models/ - 模型配置
    4. modes/ - 模式配置
    5. tasks/ - 任务配置
    
    适合高级用户，功能完整，配置灵活。
    """
    
    def __init__(self):
        """初始化高级配置策略"""
        super().__init__("advanced")
        print("🚀 初始化高级配置策略（5层架构）")
    
    def load_config(self, task_name: str, config_root: Path) -> Dict[str, Any]:
        """
        加载高级配置
        
        参数说明：
            task_name (str): 任务名称
            config_root (Path): 配置文件根目录
            
        返回值：
            Dict[str, Any]: 合并后的完整配置
        """
        print(f"📋 开始加载高级配置: {task_name}")
        
        # 1. 加载公共配置
        print("1️⃣ 加载公共配置...")
        common_config = self._load_common_configs(config_root)
        
        # 2. 加载功能配置
        print("2️⃣ 加载功能配置...")
        features_config = self._load_features_configs(config_root)
        
        # 3. 加载模型配置
        print("3️⃣ 加载模型配置...")
        model_type = self._infer_model_type(task_name)
        model_file = config_root / "models" / f"{model_type}.yaml"
        model_config = self._load_yaml_file(model_file)
        
        # 4. 加载模式配置（默认使用balanced模式）
        print("4️⃣ 加载模式配置...")
        mode_file = config_root / "modes" / "balanced.yaml"
        mode_config = self._load_yaml_file(mode_file)
        
        # 5. 加载任务配置
        print("5️⃣ 加载任务配置...")
        task_file = config_root / "tasks" / f"{task_name}.yaml"
        task_config = self._load_yaml_file(task_file)
        
        # 6. 按顺序合并所有配置
        print("6️⃣ 合并所有配置...")
        result = common_config
        result = self._merge_configs(result, features_config)
        result = self._merge_configs(result, model_config)
        result = self._merge_configs(result, mode_config)
        result = self._merge_configs(result, task_config)
        
        print(f"✅ 高级配置加载完成: {task_name}")
        return result
    
    def validate_config(self, config: Dict[str, Any]) -> bool:
        """
        验证高级配置
        
        参数说明：
            config (Dict[str, Any]): 要验证的配置
            
        返回值：
            bool: 验证结果
        """
        # 定义高级配置必须包含的键
        required_keys = [
            'model',           # 模型配置
            'training',        # 训练配置
            'data',           # 数据配置
            'lnn_features',   # LNN功能配置
            'life_config'     # 生命机制配置
        ]
        
        return self._validate_required_keys(config, required_keys)
    
    def _load_common_configs(self, config_root: Path) -> Dict[str, Any]:
        """
        加载所有公共配置文件
        
        参数说明：
            config_root (Path): 配置根目录
            
        返回值：
            Dict[str, Any]: 合并后的公共配置
        """
        common_dir = config_root / "common"
        result = {}
        
        # 按顺序加载公共配置文件
        common_files = [
            "lnn_defaults.yaml",        # LNN默认参数
            "training_defaults.yaml",   # 训练默认参数
            "model_life_defaults.yaml"  # 模型生命参数
        ]
        
        for file_name in common_files:
            file_path = common_dir / file_name
            config = self._load_yaml_file(file_path)
            result = self._merge_configs(result, config)
        
        return result
    
    def _load_features_configs(self, config_root: Path) -> Dict[str, Any]:
        """
        加载功能配置文件
        
        参数说明：
            config_root (Path): 配置根目录
            
        返回值：
            Dict[str, Any]: 合并后的功能配置
        """
        features_dir = config_root / "features"
        result = {}
        
        # 加载所有功能配置文件
        if features_dir.exists():
            for yaml_file in features_dir.glob("*.yaml"):
                config = self._load_yaml_file(yaml_file)
                result = self._merge_configs(result, config)
        
        return result
    
    def _infer_model_type(self, task_name: str) -> str:
        """根据任务名称推断模型类型"""
        task_to_model = {
            'cifar100': 'cnn',
            'creditcardfraud': 'mlp',
            'ptb': 'lstm'
        }
        
        model_type = task_to_model.get(task_name, 'mlp')
        print(f"🔍 推断模型类型: {task_name} -> {model_type}")
        return model_type


class UnifiedConfigService(BaseService, IConfigService):
    """
    统一配置服务
    
    这个服务解决了配置管理冗余的问题，统一了原来的两个配置管理器。
    通过策略模式支持不同复杂度的配置管理。
    """
    
    def __init__(self, config_root: Optional[Path] = None):
        """
        初始化统一配置服务
        
        参数说明：
            config_root (Optional[Path]): 配置文件根目录，如果不指定则自动推断
        """
        super().__init__("UnifiedConfig")
        
        # 设置配置文件根目录
        if config_root is None:
            # 自动推断配置目录（假设在life_NN/configs/）
            current_file = Path(__file__)
            self.config_root = current_file.parent.parent / "configs"
        else:
            self.config_root = Path(config_root)
        
        # 初始化配置策略
        self.strategies: Dict[str, IConfigStrategy] = {
            'simple': SimpleConfigStrategy(),      # 简单策略
            'advanced': AdvancedConfigStrategy()   # 高级策略
        }
        
        # 默认使用自动模式
        self.default_mode = "auto"
        
        print(f"🎛️ 统一配置服务初始化完成，配置根目录: {self.config_root}")
    
    def load_config(self, task_name: str, mode: str = "auto") -> Dict[str, Any]:
        """
        加载配置文件
        
        参数说明：
            task_name (str): 任务名称
            mode (str): 配置模式 ("simple", "advanced", "auto")
            
        返回值：
            Dict[str, Any]: 加载的配置字典
        """
        self.log_operation("load_config", {"task_name": task_name, "mode": mode})
        
        try:
            # 选择配置策略
            if mode == "auto":
                strategy = self._auto_select_strategy(task_name)
            else:
                strategy = self.strategies.get(mode)
                if strategy is None:
                    raise ValueError(f"不支持的配置模式: {mode}")
            
            # 使用选定的策略加载配置
            config = strategy.load_config(task_name, self.config_root)
            
            # 验证配置
            if not strategy.validate_config(config):
                raise ValueError(f"配置验证失败: {task_name}")
            
            self.logger.info(f"✅ 配置加载成功: {task_name} (策略: {strategy.get_strategy_name()})")
            return config
            
        except Exception as e:
            self.handle_error(e, f"加载配置 {task_name}")
            raise
    
    def validate_config(self, config: Dict[str, Any]) -> bool:
        """
        验证配置完整性
        
        参数说明：
            config (Dict[str, Any]): 要验证的配置
            
        返回值：
            bool: 验证结果
        """
        try:
            # 基本验证：检查配置是否为空
            if not config:
                self.logger.error("❌ 配置为空")
                return False
            
            # 检查必需的顶级键
            required_top_keys = ['model', 'training', 'data']
            for key in required_top_keys:
                if key not in config:
                    self.logger.error(f"❌ 缺少必需的配置键: {key}")
                    return False
            
            self.logger.info("✅ 配置验证通过")
            return True
            
        except Exception as e:
            self.handle_error(e, "配置验证")
            return False
    
    def get_supported_tasks(self) -> List[str]:
        """
        获取支持的任务列表
        
        返回值：
            List[str]: 支持的任务名称列表
        """
        supported_tasks = []
        
        # 从tasks目录扫描支持的任务
        tasks_dir = self.config_root / "tasks"
        if tasks_dir.exists():
            for yaml_file in tasks_dir.glob("*.yaml"):
                task_name = yaml_file.stem  # 文件名（不含扩展名）
                supported_tasks.append(task_name)
        
        # 也检查simplified/tasks目录
        simplified_tasks_dir = self.config_root / "simplified" / "tasks"
        if simplified_tasks_dir.exists():
            for yaml_file in simplified_tasks_dir.glob("*.yaml"):
                task_name = yaml_file.stem
                if task_name not in supported_tasks:
                    supported_tasks.append(task_name)
        
        supported_tasks.sort()  # 按字母顺序排序
        self.logger.info(f"📋 支持的任务: {supported_tasks}")
        return supported_tasks
    
    def get_config_summary(self, task_name: str) -> Dict[str, Any]:
        """
        获取配置摘要信息
        
        参数说明：
            task_name (str): 任务名称
            
        返回值：
            Dict[str, Any]: 配置摘要
        """
        try:
            # 加载配置
            config = self.load_config(task_name, "auto")
            
            # 生成摘要
            summary = {
                'task_name': task_name,
                'model_type': config.get('model', {}).get('backbone', 'unknown'),
                'training_epochs': config.get('training', {}).get('epochs', 'unknown'),
                'batch_size': config.get('training', {}).get('batch_size', 'unknown'),
                'learning_rate': config.get('training', {}).get('learning_rate', 'unknown'),
                'has_lnn_features': 'lnn_features' in config,
                'config_keys': list(config.keys())
            }
            
            return summary
            
        except Exception as e:
            self.handle_error(e, f"获取配置摘要 {task_name}")
            return {'error': str(e)}
    
    def save_config(self, config: Dict[str, Any], file_path: Path) -> bool:
        """
        保存配置到文件
        
        参数说明：
            config (Dict[str, Any]): 要保存的配置
            file_path (Path): 保存路径
            
        返回值：
            bool: 保存结果
        """
        try:
            import yaml
            
            # 确保目录存在
            file_path.parent.mkdir(parents=True, exist_ok=True)
            
            # 保存配置到YAML文件
            with open(file_path, 'w', encoding='utf-8') as f:
                yaml.dump(config, f, default_flow_style=False, 
                         allow_unicode=True, indent=2)
            
            self.logger.info(f"✅ 配置保存成功: {file_path}")
            return True
            
        except Exception as e:
            self.handle_error(e, f"保存配置到 {file_path}")
            return False
    
    def _auto_select_strategy(self, task_name: str) -> IConfigStrategy:
        """
        自动选择配置策略
        
        参数说明：
            task_name (str): 任务名称
            
        返回值：
            IConfigStrategy: 选择的策略
            
        选择逻辑：
            1. 如果存在高级配置文件，优先使用高级策略
            2. 否则使用简单策略
        """
        # 检查是否存在高级配置文件
        advanced_task_file = self.config_root / "tasks" / f"{task_name}.yaml"
        
        if advanced_task_file.exists():
            self.logger.info(f"🚀 自动选择高级策略: {task_name}")
            return self.strategies['advanced']
        else:
            self.logger.info(f"🎯 自动选择简单策略: {task_name}")
            return self.strategies['simple']
    
    def get_strategy_info(self) -> Dict[str, Any]:
        """
        获取策略信息
        
        返回值：
            Dict[str, Any]: 策略信息
        """
        return {
            'available_strategies': list(self.strategies.keys()),
            'default_mode': self.default_mode,
            'config_root': str(self.config_root)
        }
