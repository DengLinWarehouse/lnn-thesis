"""
配置服务接口定义

定义配置管理的统一接口，解决配置管理冗余问题。
支持多种配置策略，实现配置管理的统一化。

作者: DengLinWarehouse
版本: 1.0
日期: 2025年9月22日
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional
from pathlib import Path


class IConfigService(ABC):
    """配置服务统一接口"""
    
    @abstractmethod
    def load_config(self, task_name: str, mode: str = "auto") -> Dict[str, Any]:
        """
        加载配置文件
        
        Args:
            task_name: 任务名称 (cifar100, credit, ptb)
            mode: 配置模式 ("simple", "advanced", "auto")
            
        Returns:
            Dict[str, Any]: 配置字典
        """
        pass
    
    @abstractmethod
    def validate_config(self, config: Dict[str, Any]) -> bool:
        """
        验证配置完整性
        
        Args:
            config: 配置字典
            
        Returns:
            bool: 验证结果
        """
        pass
    
    @abstractmethod
    def get_supported_tasks(self) -> List[str]:
        """
        获取支持的任务列表
        
        Returns:
            List[str]: 支持的任务名称列表
        """
        pass
    
    @abstractmethod
    def get_config_summary(self, task_name: str) -> Dict[str, Any]:
        """
        获取配置摘要信息
        
        Args:
            task_name: 任务名称
            
        Returns:
            Dict[str, Any]: 配置摘要
        """
        pass
    
    @abstractmethod
    def save_config(self, config: Dict[str, Any], file_path: Path) -> bool:
        """
        保存配置到文件
        
        Args:
            config: 配置字典
            file_path: 保存路径
            
        Returns:
            bool: 保存结果
        """
        pass


class IConfigStrategy(ABC):
    """配置策略接口"""
    
    @abstractmethod
    def load_config(self, task_name: str, config_root: Path) -> Dict[str, Any]:
        """加载配置的具体策略"""
        pass
    
    @abstractmethod
    def validate_config(self, config: Dict[str, Any]) -> bool:
        """验证配置的具体策略"""
        pass
    
    @abstractmethod
    def get_strategy_name(self) -> str:
        """获取策略名称"""
        pass
