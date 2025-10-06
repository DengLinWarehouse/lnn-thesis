"""
基础服务类

提供所有服务的通用基础功能，包括日志记录、错误处理、配置管理等。

作者: DengLinWarehouse
版本: 1.0
日期: 2025年9月22日
"""

import logging
from abc import ABC
from typing import Dict, Any, Optional
from pathlib import Path


class BaseService(ABC):
    """基础服务类"""
    
    def __init__(self, service_name: str, config: Optional[Dict[str, Any]] = None):
        """
        初始化基础服务
        
        Args:
            service_name: 服务名称
            config: 服务配置
        """
        self.service_name = service_name
        self.config = config or {}
        self.logger = self._setup_logger()
        self._is_initialized = False
    
    def _setup_logger(self) -> logging.Logger:
        """设置日志记录器"""
        logger = logging.getLogger(f"LNN.{self.service_name}")
        if not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            handler.setFormatter(formatter)
            logger.addHandler(handler)
            logger.setLevel(logging.INFO)
        return logger
    
    def initialize(self) -> None:
        """初始化服务"""
        if self._is_initialized:
            return
        
        try:
            self._do_initialize()
            self._is_initialized = True
            self.logger.info(f"✅ {self.service_name} 服务初始化完成")
        except Exception as e:
            self.logger.error(f"❌ {self.service_name} 服务初始化失败: {e}")
            raise
    
    def _do_initialize(self) -> None:
        """子类实现的具体初始化逻辑"""
        pass
    
    def is_initialized(self) -> bool:
        """检查服务是否已初始化"""
        return self._is_initialized
    
    def get_service_info(self) -> Dict[str, Any]:
        """获取服务信息"""
        return {
            'service_name': self.service_name,
            'is_initialized': self._is_initialized,
            'config_keys': list(self.config.keys()) if self.config else []
        }
    
    def update_config(self, new_config: Dict[str, Any]) -> None:
        """更新服务配置"""
        self.config.update(new_config)
        self.logger.info(f"🔧 {self.service_name} 配置已更新")
    
    def validate_config(self, config: Dict[str, Any]) -> bool:
        """
        验证配置（子类可重写）
        
        Args:
            config: 配置字典
            
        Returns:
            bool: 验证结果
        """
        return True
    
    def handle_error(self, error: Exception, context: str = "") -> None:
        """
        统一错误处理
        
        Args:
            error: 异常对象
            context: 错误上下文
        """
        error_msg = f"{self.service_name} 服务错误"
        if context:
            error_msg += f" (上下文: {context})"
        error_msg += f": {str(error)}"
        
        self.logger.error(error_msg)
        
        # 可以在这里添加更多错误处理逻辑，如错误上报、恢复策略等
    
    def log_operation(self, operation: str, details: Optional[Dict[str, Any]] = None) -> None:
        """
        记录操作日志
        
        Args:
            operation: 操作名称
            details: 操作详情
        """
        log_msg = f"🔄 {self.service_name} 执行操作: {operation}"
        if details:
            log_msg += f" - 详情: {details}"
        self.logger.info(log_msg)
    
    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(service_name='{self.service_name}', initialized={self._is_initialized})"
