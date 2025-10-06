"""
基础配置策略类

为不同的配置策略提供通用的基础功能。
这个类是所有配置策略的父类，定义了配置加载的通用流程。

作者: DengLinWarehouse
版本: 1.0
日期: 2025年9月22日
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional
from pathlib import Path
import yaml
import copy


class BaseConfigStrategy(ABC):
    """
    基础配置策略类
    
    这个类定义了所有配置策略必须实现的方法。
    不同的配置策略（简单、高级）都会继承这个类。
    """
    
    def __init__(self, strategy_name: str):
        """
        初始化配置策略
        
        参数说明：
            strategy_name (str): 策略名称，比如 "simple" 或 "advanced"
        """
        # 保存策略名称，用于日志和调试
        self.strategy_name = strategy_name
        
        # 创建配置缓存，避免重复加载相同的配置文件
        self._config_cache: Dict[str, Dict[str, Any]] = {}
        
        # 记录已加载的配置文件路径，用于调试
        self._loaded_files: List[str] = []
    
    @abstractmethod
    def load_config(self, task_name: str, config_root: Path) -> Dict[str, Any]:
        """
        加载配置文件（抽象方法，子类必须实现）
        
        参数说明：
            task_name (str): 任务名称，如 "cifar100", "credit", "ptb"
            config_root (Path): 配置文件根目录路径
            
        返回值：
            Dict[str, Any]: 加载的配置字典
        """
        pass
    
    @abstractmethod
    def validate_config(self, config: Dict[str, Any]) -> bool:
        """
        验证配置是否正确（抽象方法，子类必须实现）
        
        参数说明：
            config (Dict[str, Any]): 要验证的配置字典
            
        返回值：
            bool: True表示配置正确，False表示配置有问题
        """
        pass
    
    def get_strategy_name(self) -> str:
        """
        获取策略名称
        
        返回值：
            str: 策略名称
        """
        return self.strategy_name
    
    def _load_yaml_file(self, file_path: Path) -> Dict[str, Any]:
        """
        加载YAML配置文件的通用方法
        
        参数说明：
            file_path (Path): YAML文件的路径
            
        返回值：
            Dict[str, Any]: 解析后的配置字典
            
        异常处理：
            如果文件不存在或格式错误，会返回空字典并打印错误信息
        """
        # 将路径转换为字符串，方便处理
        file_str = str(file_path)
        
        # 检查缓存中是否已经加载过这个文件
        if file_str in self._config_cache:
            print(f"📋 从缓存加载配置: {file_path.name}")
            return copy.deepcopy(self._config_cache[file_str])
        
        try:
            # 检查文件是否存在
            if not file_path.exists():
                print(f"⚠️ 配置文件不存在: {file_path}")
                return {}
            
            # 打开并读取YAML文件
            with open(file_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f) or {}
            
            # 将加载的配置保存到缓存中
            self._config_cache[file_str] = copy.deepcopy(config)
            
            # 记录已加载的文件
            self._loaded_files.append(file_str)
            
            print(f"✅ 成功加载配置文件: {file_path.name}")
            return config
            
        except yaml.YAMLError as e:
            # YAML格式错误
            print(f"❌ YAML格式错误 {file_path}: {e}")
            return {}
        except Exception as e:
            # 其他错误（如文件权限问题）
            print(f"❌ 加载配置文件失败 {file_path}: {e}")
            return {}
    
    def _merge_configs(self, base_config: Dict[str, Any], 
                      override_config: Dict[str, Any]) -> Dict[str, Any]:
        """
        合并两个配置字典的通用方法
        
        参数说明：
            base_config (Dict[str, Any]): 基础配置（会被覆盖）
            override_config (Dict[str, Any]): 覆盖配置（优先级更高）
            
        返回值：
            Dict[str, Any]: 合并后的配置字典
            
        工作原理：
            1. 先复制基础配置，避免修改原始数据
            2. 递归合并字典，如果两个配置都有相同的键：
               - 如果值都是字典，则递归合并
               - 否则，覆盖配置的值会替换基础配置的值
        """
        # 创建基础配置的深拷贝，避免修改原始数据
        result = copy.deepcopy(base_config)
        
        # 遍历覆盖配置的每一项
        for key, value in override_config.items():
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                # 如果两个值都是字典，递归合并
                result[key] = self._merge_configs(result[key], value)
            else:
                # 否则直接覆盖
                result[key] = copy.deepcopy(value)
        
        return result
    
    def _validate_required_keys(self, config: Dict[str, Any], 
                               required_keys: List[str]) -> bool:
        """
        验证配置中是否包含必需的键
        
        参数说明：
            config (Dict[str, Any]): 要验证的配置字典
            required_keys (List[str]): 必需的键列表
            
        返回值：
            bool: True表示所有必需键都存在，False表示缺少某些键
        """
        missing_keys = []
        
        # 检查每个必需的键
        for key in required_keys:
            if key not in config:
                missing_keys.append(key)
        
        # 如果有缺失的键，打印错误信息
        if missing_keys:
            print(f"❌ 配置验证失败，缺少必需的键: {missing_keys}")
            return False
        
        print(f"✅ 配置验证通过，包含所有必需的键")
        return True
    
    def get_loaded_files(self) -> List[str]:
        """
        获取已加载的配置文件列表
        
        返回值：
            List[str]: 已加载的文件路径列表
        """
        return self._loaded_files.copy()
    
    def clear_cache(self) -> None:
        """
        清空配置缓存
        
        用途：
            在配置文件更新后，可以调用此方法清空缓存，
            强制重新加载配置文件
        """
        self._config_cache.clear()
        self._loaded_files.clear()
        print(f"🧹 {self.strategy_name} 策略缓存已清空")
    
    def get_cache_info(self) -> Dict[str, Any]:
        """
        获取缓存信息，用于调试
        
        返回值：
            Dict[str, Any]: 包含缓存统计信息的字典
        """
        return {
            'strategy_name': self.strategy_name,
            'cached_files_count': len(self._config_cache),
            'loaded_files_count': len(self._loaded_files),
            'cached_files': list(self._config_cache.keys())
        }
    
    def __repr__(self) -> str:
        """
        返回对象的字符串表示，用于调试
        
        返回值：
            str: 对象的描述字符串
        """
        return (f"{self.__class__.__name__}(strategy='{self.strategy_name}', "
                f"cached_files={len(self._config_cache)})")
