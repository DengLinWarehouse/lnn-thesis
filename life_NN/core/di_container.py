"""
依赖注入容器

实现依赖注入模式，解决模块间耦合问题。
提供服务注册、解析和生命周期管理功能。

作者: DengLinWarehouse
版本: 1.0
日期: 2025年9月22日
"""

from typing import Dict, Any, Type, TypeVar, Callable, Optional
from abc import ABC, abstractmethod
import threading
from enum import Enum


T = TypeVar('T')


class ServiceLifetime(Enum):
    """服务生命周期枚举"""
    SINGLETON = "singleton"      # 单例模式
    TRANSIENT = "transient"      # 每次创建新实例
    SCOPED = "scoped"           # 作用域内单例


class ServiceDescriptor:
    """服务描述符"""
    
    def __init__(self, 
                 interface: Type[T], 
                 implementation: Type[T], 
                 lifetime: ServiceLifetime = ServiceLifetime.SINGLETON,
                 factory: Optional[Callable[[], T]] = None):
        self.interface = interface
        self.implementation = implementation
        self.lifetime = lifetime
        self.factory = factory
        self.instance = None


class DIContainer:
    """依赖注入容器"""
    
    def __init__(self):
        self._services: Dict[Type, ServiceDescriptor] = {}
        self._instances: Dict[Type, Any] = {}
        self._lock = threading.Lock()
    
    def register_singleton(self, interface: Type[T], implementation: Type[T]) -> 'DIContainer':
        """
        注册单例服务
        
        Args:
            interface: 服务接口类型
            implementation: 服务实现类型
            
        Returns:
            DIContainer: 容器实例（支持链式调用）
        """
        descriptor = ServiceDescriptor(interface, implementation, ServiceLifetime.SINGLETON)
        self._services[interface] = descriptor
        return self
    
    def register_transient(self, interface: Type[T], implementation: Type[T]) -> 'DIContainer':
        """
        注册瞬态服务
        
        Args:
            interface: 服务接口类型
            implementation: 服务实现类型
            
        Returns:
            DIContainer: 容器实例（支持链式调用）
        """
        descriptor = ServiceDescriptor(interface, implementation, ServiceLifetime.TRANSIENT)
        self._services[interface] = descriptor
        return self
    
    def register_factory(self, interface: Type[T], factory: Callable[[], T], 
                        lifetime: ServiceLifetime = ServiceLifetime.SINGLETON) -> 'DIContainer':
        """
        注册工厂方法
        
        Args:
            interface: 服务接口类型
            factory: 工厂方法
            lifetime: 服务生命周期
            
        Returns:
            DIContainer: 容器实例（支持链式调用）
        """
        descriptor = ServiceDescriptor(interface, None, lifetime, factory)
        self._services[interface] = descriptor
        return self
    
    def register_instance(self, interface: Type[T], instance: T) -> 'DIContainer':
        """
        注册服务实例
        
        Args:
            interface: 服务接口类型
            instance: 服务实例
            
        Returns:
            DIContainer: 容器实例（支持链式调用）
        """
        with self._lock:
            self._instances[interface] = instance
        return self
    
    def resolve(self, interface: Type[T]) -> T:
        """
        解析服务实例
        
        Args:
            interface: 服务接口类型
            
        Returns:
            T: 服务实例
            
        Raises:
            ValueError: 服务未注册
            RuntimeError: 服务创建失败
        """
        # 检查是否有直接注册的实例
        if interface in self._instances:
            return self._instances[interface]
        
        # 检查是否有服务描述符
        if interface not in self._services:
            raise ValueError(f"Service {interface.__name__} is not registered")
        
        descriptor = self._services[interface]
        
        # 单例模式处理
        if descriptor.lifetime == ServiceLifetime.SINGLETON:
            if descriptor.instance is not None:
                return descriptor.instance
            
            with self._lock:
                # 双重检查锁定
                if descriptor.instance is not None:
                    return descriptor.instance
                
                instance = self._create_instance(descriptor)
                descriptor.instance = instance
                return instance
        
        # 瞬态模式，每次创建新实例
        return self._create_instance(descriptor)
    
    def _create_instance(self, descriptor: ServiceDescriptor) -> Any:
        """
        创建服务实例
        
        Args:
            descriptor: 服务描述符
            
        Returns:
            Any: 服务实例
        """
        try:
            if descriptor.factory:
                return descriptor.factory()
            else:
                # 使用构造函数创建实例
                return descriptor.implementation()
        except Exception as e:
            raise RuntimeError(f"Failed to create instance of {descriptor.interface.__name__}: {e}")
    
    def is_registered(self, interface: Type[T]) -> bool:
        """
        检查服务是否已注册
        
        Args:
            interface: 服务接口类型
            
        Returns:
            bool: 是否已注册
        """
        return interface in self._services or interface in self._instances
    
    def get_registered_services(self) -> Dict[Type, ServiceDescriptor]:
        """
        获取所有已注册的服务
        
        Returns:
            Dict[Type, ServiceDescriptor]: 服务描述符字典
        """
        return self._services.copy()
    
    def clear(self) -> None:
        """清空容器"""
        with self._lock:
            self._services.clear()
            self._instances.clear()


class ServiceRegistry:
    """服务注册表 - 全局服务容器管理"""
    
    _container: Optional[DIContainer] = None
    _lock = threading.Lock()
    
    @classmethod
    def get_container(cls) -> DIContainer:
        """
        获取全局容器实例
        
        Returns:
            DIContainer: 容器实例
        """
        if cls._container is None:
            with cls._lock:
                if cls._container is None:
                    cls._container = DIContainer()
        return cls._container
    
    @classmethod
    def reset(cls) -> None:
        """重置全局容器"""
        with cls._lock:
            if cls._container:
                cls._container.clear()
            cls._container = None
    
    @classmethod
    def register_default_services(cls) -> None:
        """注册默认服务"""
        container = cls.get_container()
        
        # 这里会在后续实现具体服务时进行注册
        # container.register_singleton(IConfigService, UnifiedConfigService)
        # container.register_singleton(ISurgeryService, UnifiedSurgeryService)
        # container.register_singleton(ITrainingService, UnifiedTrainingService)
        
        print("🔧 默认服务注册完成")


# 便捷函数
def get_service(interface: Type[T]) -> T:
    """
    获取服务实例的便捷函数
    
    Args:
        interface: 服务接口类型
        
    Returns:
        T: 服务实例
    """
    return ServiceRegistry.get_container().resolve(interface)


def register_service(interface: Type[T], implementation: Type[T], 
                    lifetime: ServiceLifetime = ServiceLifetime.SINGLETON) -> None:
    """
    注册服务的便捷函数
    
    Args:
        interface: 服务接口类型
        implementation: 服务实现类型
        lifetime: 服务生命周期
    """
    container = ServiceRegistry.get_container()
    if lifetime == ServiceLifetime.SINGLETON:
        container.register_singleton(interface, implementation)
    else:
        container.register_transient(interface, implementation)


# 全局容器实例
container = ServiceRegistry.get_container()
