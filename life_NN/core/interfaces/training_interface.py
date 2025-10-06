"""
训练服务接口定义

定义训练相关服务的统一接口，包括训练管理、监控、数据收集等。
解决训练器模块的功能重叠问题。

作者: DengLinWarehouse
版本: 1.0
日期: 2025年9月22日
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional, Callable
import torch.nn as nn
from torch.utils.data import DataLoader


class ITrainingService(ABC):
    """训练服务统一接口"""
    
    @abstractmethod
    def train_model(self, model: nn.Module, config: Dict[str, Any]) -> Dict[str, Any]:
        """
        训练模型
        
        Args:
            model: 神经网络模型
            config: 训练配置
            
        Returns:
            Dict[str, Any]: 训练结果
        """
        pass
    
    @abstractmethod
    def validate_model(self, model: nn.Module, dataloader: DataLoader) -> Dict[str, Any]:
        """
        验证模型性能
        
        Args:
            model: 神经网络模型
            dataloader: 验证数据加载器
            
        Returns:
            Dict[str, Any]: 验证结果
        """
        pass
    
    @abstractmethod
    def save_checkpoint(self, model: nn.Module, optimizer, epoch: int, metrics: Dict[str, Any]) -> str:
        """
        保存训练检查点
        
        Args:
            model: 神经网络模型
            optimizer: 优化器
            epoch: 当前轮次
            metrics: 性能指标
            
        Returns:
            str: 检查点文件路径
        """
        pass
    
    @abstractmethod
    def load_checkpoint(self, checkpoint_path: str) -> Dict[str, Any]:
        """
        加载训练检查点
        
        Args:
            checkpoint_path: 检查点文件路径
            
        Returns:
            Dict[str, Any]: 检查点数据
        """
        pass


class ITrainingMonitor(ABC):
    """训练监控接口"""
    
    @abstractmethod
    def log_metrics(self, metrics: Dict[str, Any], step: int) -> None:
        """记录训练指标"""
        pass
    
    @abstractmethod
    def log_model_state(self, model: nn.Module, step: int) -> None:
        """记录模型状态"""
        pass
    
    @abstractmethod
    def should_stop_early(self, metrics: Dict[str, Any]) -> bool:
        """判断是否应该早停"""
        pass


class IDataCollector(ABC):
    """数据收集接口"""
    
    @abstractmethod
    def collect_training_data(self, step: int, metrics: Dict[str, Any]) -> None:
        """收集训练数据"""
        pass
    
    @abstractmethod
    def collect_model_statistics(self, model: nn.Module, step: int) -> None:
        """收集模型统计信息"""
        pass
    
    @abstractmethod
    def save_session_data(self) -> str:
        """保存会话数据"""
        pass


class ITrainingCallback(ABC):
    """训练回调接口"""
    
    @abstractmethod
    def on_epoch_start(self, epoch: int, model: nn.Module) -> None:
        """epoch开始时的回调"""
        pass
    
    @abstractmethod
    def on_epoch_end(self, epoch: int, model: nn.Module, metrics: Dict[str, Any]) -> None:
        """epoch结束时的回调"""
        pass
    
    @abstractmethod
    def on_batch_start(self, batch_idx: int, batch_data: Any) -> None:
        """batch开始时的回调"""
        pass
    
    @abstractmethod
    def on_batch_end(self, batch_idx: int, batch_data: Any, loss: float) -> None:
        """batch结束时的回调"""
        pass
