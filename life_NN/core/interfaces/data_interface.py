"""
数据服务接口定义

定义数据相关服务的统一接口，包括数据加载、预处理、增强等。
实现数据处理的标准化。

作者: DengLinWarehouse
版本: 1.0
日期: 2025年9月22日
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional, Tuple
from torch.utils.data import DataLoader, Dataset


class IDataService(ABC):
    """数据服务统一接口"""
    
    @abstractmethod
    def load_dataset(self, task_name: str, config: Dict[str, Any]) -> Tuple[DataLoader, DataLoader, DataLoader]:
        """
        加载数据集
        
        Args:
            task_name: 任务名称
            config: 数据配置
            
        Returns:
            Tuple[DataLoader, DataLoader, DataLoader]: 训练、验证、测试数据加载器
        """
        pass
    
    @abstractmethod
    def get_dataset_info(self, task_name: str) -> Dict[str, Any]:
        """
        获取数据集信息
        
        Args:
            task_name: 任务名称
            
        Returns:
            Dict[str, Any]: 数据集信息
        """
        pass
    
    @abstractmethod
    def validate_data_config(self, config: Dict[str, Any]) -> bool:
        """
        验证数据配置
        
        Args:
            config: 数据配置
            
        Returns:
            bool: 验证结果
        """
        pass


class IDataPreprocessor(ABC):
    """数据预处理器接口"""
    
    @abstractmethod
    def preprocess(self, data: Any, config: Dict[str, Any]) -> Any:
        """预处理数据"""
        pass
    
    @abstractmethod
    def get_preprocessing_info(self) -> Dict[str, Any]:
        """获取预处理信息"""
        pass


class IDataAugmentor(ABC):
    """数据增强器接口"""
    
    @abstractmethod
    def augment(self, data: Any, config: Dict[str, Any]) -> Any:
        """数据增强"""
        pass
    
    @abstractmethod
    def get_augmentation_info(self) -> Dict[str, Any]:
        """获取增强信息"""
        pass


class IDataValidator(ABC):
    """数据验证器接口"""
    
    @abstractmethod
    def validate_data_quality(self, dataset: Dataset) -> Dict[str, Any]:
        """验证数据质量"""
        pass
    
    @abstractmethod
    def detect_data_issues(self, dataset: Dataset) -> List[Dict[str, Any]]:
        """检测数据问题"""
        pass
