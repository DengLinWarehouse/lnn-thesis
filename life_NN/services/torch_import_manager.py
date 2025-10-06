# life_NN/services/torch_import_manager.py
"""
统一PyTorch导入管理器

解决项目中232个torch导入分散的问题，提供：
1. 统一的torch模块导入接口
2. 导入性能优化和缓存
3. 版本兼容性管理
4. 导入依赖分析和优化
5. 延迟导入支持

作者: DengLinWarehouse
版本: 1.0 - 架构重构版
日期: 2025年9月22日
"""

import sys
import time
import logging
from typing import Dict, Any, Optional, List, Set, Union, Callable
from functools import wraps
import importlib
from pathlib import Path
import warnings


class TorchImportCache:
    """
    PyTorch导入缓存管理器
    
    缓存已导入的torch模块，避免重复导入开销。
    """
    
    def __init__(self):
        self.logger = logging.getLogger(self.__class__.__name__)
        self._cache: Dict[str, Any] = {}
        self._import_times: Dict[str, float] = {}
        self._access_counts: Dict[str, int] = {}
        self._failed_imports: Set[str] = set()
        
    def get_module(self, module_path: str, force_reload: bool = False) -> Optional[Any]:
        """
        获取torch模块，优先从缓存获取
        
        Args:
            module_path: 模块路径，如 'torch.nn', 'torch.optim'
            force_reload: 是否强制重新导入
            
        Returns:
            导入的模块对象，失败返回None
        """
        # 检查是否在失败列表中
        if module_path in self._failed_imports and not force_reload:
            return None
        
        # 检查缓存
        if module_path in self._cache and not force_reload:
            self._access_counts[module_path] = self._access_counts.get(module_path, 0) + 1
            return self._cache[module_path]
        
        # 尝试导入
        try:
            start_time = time.time()
            module = importlib.import_module(module_path)
            import_time = time.time() - start_time
            
            # 缓存结果
            self._cache[module_path] = module
            self._import_times[module_path] = import_time
            self._access_counts[module_path] = self._access_counts.get(module_path, 0) + 1
            
            # 从失败列表中移除（如果存在）
            self._failed_imports.discard(module_path)
            
            self.logger.debug(f"✅ 导入模块 '{module_path}' 成功 - 耗时: {import_time:.4f}s")
            return module
        
        except ImportError as e:
            self._failed_imports.add(module_path)
            self.logger.warning(f"⚠️ 导入模块 '{module_path}' 失败: {e}")
            return None
        except Exception as e:
            self.logger.error(f"❌ 导入模块 '{module_path}' 时发生未知错误: {e}")
            return None
    
    def get_attribute(self, module_path: str, attr_name: str) -> Optional[Any]:
        """
        获取模块属性
        
        Args:
            module_path: 模块路径
            attr_name: 属性名称
            
        Returns:
            属性对象，失败返回None
        """
        module = self.get_module(module_path)
        if module is None:
            return None
        
        try:
            return getattr(module, attr_name)
        except AttributeError:
            self.logger.warning(f"⚠️ 模块 '{module_path}' 没有属性 '{attr_name}'")
            return None
    
    def clear_cache(self, module_path: Optional[str] = None):
        """
        清理缓存
        
        Args:
            module_path: 指定模块路径，None表示清理所有缓存
        """
        if module_path:
            self._cache.pop(module_path, None)
            self._import_times.pop(module_path, None)
            self._access_counts.pop(module_path, None)
            self.logger.info(f"🧹 清理模块 '{module_path}' 的缓存")
        else:
            self._cache.clear()
            self._import_times.clear()
            self._access_counts.clear()
            self.logger.info("🧹 清理所有模块缓存")
    
    def get_statistics(self) -> Dict[str, Any]:
        """获取导入统计信息"""
        total_modules = len(self._cache)
        total_import_time = sum(self._import_times.values())
        total_accesses = sum(self._access_counts.values())
        
        # 按访问次数排序
        most_accessed = sorted(
            self._access_counts.items(),
            key=lambda x: x[1],
            reverse=True
        )[:10]
        
        # 按导入时间排序
        slowest_imports = sorted(
            self._import_times.items(),
            key=lambda x: x[1],
            reverse=True
        )[:10]
        
        return {
            'total_cached_modules': total_modules,
            'total_import_time': total_import_time,
            'total_accesses': total_accesses,
            'failed_imports': len(self._failed_imports),
            'most_accessed_modules': most_accessed,
            'slowest_imports': slowest_imports,
            'failed_modules': list(self._failed_imports)
        }


class LazyImporter:
    """
    延迟导入器
    
    支持延迟导入torch模块，只在实际使用时才导入。
    """
    
    def __init__(self, cache: TorchImportCache):
        self.cache = cache
        self.logger = logging.getLogger(self.__class__.__name__)
        self._lazy_modules: Dict[str, 'LazyModule'] = {}
    
    def create_lazy_module(self, module_path: str) -> 'LazyModule':
        """
        创建延迟导入模块
        
        Args:
            module_path: 模块路径
            
        Returns:
            延迟模块对象
        """
        if module_path not in self._lazy_modules:
            self._lazy_modules[module_path] = LazyModule(module_path, self.cache)
        return self._lazy_modules[module_path]


class LazyModule:
    """
    延迟模块包装器
    
    包装torch模块，实现延迟导入。
    """
    
    def __init__(self, module_path: str, cache: TorchImportCache):
        self._module_path = module_path
        self._cache = cache
        self._module = None
        self._loaded = False
    
    def _ensure_loaded(self):
        """确保模块已加载"""
        if not self._loaded:
            self._module = self._cache.get_module(self._module_path)
            self._loaded = True
    
    def __getattr__(self, name: str):
        """获取模块属性"""
        self._ensure_loaded()
        if self._module is None:
            raise ImportError(f"无法导入模块 '{self._module_path}'")
        return getattr(self._module, name)
    
    def __call__(self, *args, **kwargs):
        """如果模块本身可调用"""
        self._ensure_loaded()
        if self._module is None:
            raise ImportError(f"无法导入模块 '{self._module_path}'")
        return self._module(*args, **kwargs)


class TorchVersionManager:
    """
    PyTorch版本管理器
    
    处理不同PyTorch版本的兼容性问题。
    """
    
    def __init__(self):
        self.logger = logging.getLogger(self.__class__.__name__)
        self._torch_version = None
        self._compatibility_map = {}
        self._deprecated_warnings = set()
    
    def get_torch_version(self) -> Optional[str]:
        """获取PyTorch版本"""
        if self._torch_version is None:
            try:
                import torch
                self._torch_version = torch.__version__
                self.logger.info(f"🔍 检测到PyTorch版本: {self._torch_version}")
            except ImportError:
                self.logger.error("❌ 无法导入PyTorch")
                return None
        return self._torch_version
    
    def check_compatibility(self, feature_name: str, min_version: str) -> bool:
        """
        检查功能兼容性
        
        Args:
            feature_name: 功能名称
            min_version: 最低版本要求
            
        Returns:
            是否兼容
        """
        current_version = self.get_torch_version()
        if current_version is None:
            return False
        
        try:
            # 简单的版本比较，避免依赖packaging
            def parse_version(v):
                return tuple(map(int, v.split('.')[:3]))  # 只比较前三位
            
            is_compatible = parse_version(current_version) >= parse_version(min_version)
            
            if not is_compatible:
                self.logger.warning(
                    f"⚠️ 功能 '{feature_name}' 需要PyTorch >= {min_version}, "
                    f"当前版本: {current_version}"
                )
            
            return is_compatible
        except Exception as e:
            self.logger.error(f"❌ 版本检查失败: {e}")
            return False
    
    def get_compatible_alternative(self, deprecated_feature: str) -> Optional[str]:
        """
        获取兼容的替代方案
        
        Args:
            deprecated_feature: 已弃用的功能
            
        Returns:
            替代方案，如果没有返回None
        """
        alternatives = {
            'torch.nn.functional.relu_': 'torch.nn.functional.relu',
            'torch.nn.functional.sigmoid_': 'torch.nn.functional.sigmoid',
            # 可以添加更多映射
        }
        
        alternative = alternatives.get(deprecated_feature)
        if alternative and deprecated_feature not in self._deprecated_warnings:
            self.logger.warning(
                f"⚠️ '{deprecated_feature}' 已弃用，建议使用 '{alternative}'"
            )
            self._deprecated_warnings.add(deprecated_feature)
        
        return alternative


class UnifiedTorchImportManager:
    """
    统一PyTorch导入管理器
    
    整合所有torch导入相关功能，提供统一的导入接口。
    """
    
    def __init__(self):
        self.logger = logging.getLogger(self.__class__.__name__)
        
        # 初始化组件
        self.cache = TorchImportCache()
        self.lazy_importer = LazyImporter(self.cache)
        self.version_manager = TorchVersionManager()
        
        # 常用模块映射
        self._common_modules = {
            'torch': 'torch',
            'nn': 'torch.nn',
            'F': 'torch.nn.functional',
            'optim': 'torch.optim',
            'utils': 'torch.utils',
            'cuda': 'torch.cuda',
            'autograd': 'torch.autograd',
            'jit': 'torch.jit',
            'distributed': 'torch.distributed',
            'onnx': 'torch.onnx'
        }
        
        # 预加载核心模块
        self._preload_core_modules()
        
        self.logger.info("🚀 统一PyTorch导入管理器初始化完成")
    
    def _preload_core_modules(self):
        """预加载核心模块"""
        core_modules = ['torch', 'torch.nn', 'torch.nn.functional']
        
        for module_path in core_modules:
            try:
                self.cache.get_module(module_path)
                self.logger.debug(f"✅ 预加载核心模块: {module_path}")
            except Exception as e:
                self.logger.warning(f"⚠️ 预加载模块 '{module_path}' 失败: {e}")
    
    def get_torch(self) -> Optional[Any]:
        """获取torch主模块"""
        return self.cache.get_module('torch')
    
    def get_nn(self) -> Optional[Any]:
        """获取torch.nn模块"""
        return self.cache.get_module('torch.nn')
    
    def get_functional(self) -> Optional[Any]:
        """获取torch.nn.functional模块"""
        return self.cache.get_module('torch.nn.functional')
    
    def get_optim(self) -> Optional[Any]:
        """获取torch.optim模块"""
        return self.cache.get_module('torch.optim')
    
    def get_module(self, module_name: str) -> Optional[Any]:
        """
        获取指定模块
        
        Args:
            module_name: 模块名称，支持简写（如'nn', 'F'）和完整路径
            
        Returns:
            模块对象
        """
        # 检查是否是简写
        if module_name in self._common_modules:
            module_path = self._common_modules[module_name]
        else:
            module_path = module_name
        
        return self.cache.get_module(module_path)
    
    def get_lazy_module(self, module_name: str) -> 'LazyModule':
        """
        获取延迟导入模块
        
        Args:
            module_name: 模块名称
            
        Returns:
            延迟模块对象
        """
        # 检查是否是简写
        if module_name in self._common_modules:
            module_path = self._common_modules[module_name]
        else:
            module_path = module_name
        
        return self.lazy_importer.create_lazy_module(module_path)
    
    def get_class(self, class_path: str) -> Optional[type]:
        """
        获取torch类
        
        Args:
            class_path: 类路径，如 'torch.nn.Linear', 'torch.optim.Adam'
            
        Returns:
            类对象
        """
        try:
            parts = class_path.split('.')
            if len(parts) < 2:
                return None
            
            module_path = '.'.join(parts[:-1])
            class_name = parts[-1]
            
            return self.cache.get_attribute(module_path, class_name)
        except Exception as e:
            self.logger.error(f"❌ 获取类 '{class_path}' 失败: {e}")
            return None
    
    def get_function(self, func_path: str) -> Optional[Callable]:
        """
        获取torch函数
        
        Args:
            func_path: 函数路径，如 'torch.nn.functional.relu'
            
        Returns:
            函数对象
        """
        return self.get_class(func_path)  # 函数和类的获取方式相同
    
    def create_optimizer(self, optimizer_name: str, parameters, **kwargs) -> Optional[Any]:
        """
        创建优化器
        
        Args:
            optimizer_name: 优化器名称，如 'Adam', 'SGD'
            parameters: 模型参数
            **kwargs: 优化器参数
            
        Returns:
            优化器实例
        """
        optimizer_class = self.get_class(f'torch.optim.{optimizer_name}')
        if optimizer_class is None:
            self.logger.error(f"❌ 未找到优化器: {optimizer_name}")
            return None
        
        try:
            return optimizer_class(parameters, **kwargs)
        except Exception as e:
            self.logger.error(f"❌ 创建优化器 '{optimizer_name}' 失败: {e}")
            return None
    
    def create_loss_function(self, loss_name: str, **kwargs) -> Optional[Any]:
        """
        创建损失函数
        
        Args:
            loss_name: 损失函数名称，如 'CrossEntropyLoss', 'MSELoss'
            **kwargs: 损失函数参数
            
        Returns:
            损失函数实例
        """
        loss_class = self.get_class(f'torch.nn.{loss_name}')
        if loss_class is None:
            self.logger.error(f"❌ 未找到损失函数: {loss_name}")
            return None
        
        try:
            return loss_class(**kwargs)
        except Exception as e:
            self.logger.error(f"❌ 创建损失函数 '{loss_name}' 失败: {e}")
            return None
    
    def check_feature_availability(self, feature_path: str, min_version: str = None) -> bool:
        """
        检查功能可用性
        
        Args:
            feature_path: 功能路径
            min_version: 最低版本要求
            
        Returns:
            是否可用
        """
        # 检查版本兼容性
        if min_version and not self.version_manager.check_compatibility(feature_path, min_version):
            return False
        
        # 检查功能是否存在
        try:
            parts = feature_path.split('.')
            if len(parts) < 2:
                return False
            
            module_path = '.'.join(parts[:-1])
            feature_name = parts[-1]
            
            return self.cache.get_attribute(module_path, feature_name) is not None
        except Exception:
            return False
    
    def get_import_statistics(self) -> Dict[str, Any]:
        """获取导入统计信息"""
        cache_stats = self.cache.get_statistics()
        torch_version = self.version_manager.get_torch_version()
        
        return {
            'torch_version': torch_version,
            'cache_statistics': cache_stats,
            'common_modules_status': {
                name: self.cache.get_module(path) is not None
                for name, path in self._common_modules.items()
            }
        }
    
    def optimize_imports(self) -> Dict[str, Any]:
        """
        优化导入性能
        
        Returns:
            优化结果
        """
        self.logger.info("🔧 开始优化PyTorch导入...")
        
        # 清理未使用的缓存
        stats = self.cache.get_statistics()
        unused_modules = [
            module for module, count in stats['most_accessed_modules']
            if count == 0
        ]
        
        for module in unused_modules:
            self.cache.clear_cache(module)
        
        # 预加载常用模块
        self._preload_core_modules()
        
        optimization_result = {
            'cleared_unused_modules': len(unused_modules),
            'preloaded_core_modules': len(['torch', 'torch.nn', 'torch.nn.functional']),
            'total_cached_modules': len(self.cache._cache)
        }
        
        self.logger.info(f"✅ 导入优化完成: {optimization_result}")
        return optimization_result


# 全局导入管理器实例
_torch_import_manager = None


def get_torch_import_manager() -> UnifiedTorchImportManager:
    """
    获取全局torch导入管理器实例
    
    Returns:
        导入管理器实例
    """
    global _torch_import_manager
    if _torch_import_manager is None:
        _torch_import_manager = UnifiedTorchImportManager()
    return _torch_import_manager


# 便捷函数

def get_torch():
    """获取torch模块"""
    return get_torch_import_manager().get_torch()


def get_nn():
    """获取torch.nn模块"""
    return get_torch_import_manager().get_nn()


def get_F():
    """获取torch.nn.functional模块"""
    return get_torch_import_manager().get_functional()


def get_optim():
    """获取torch.optim模块"""
    return get_torch_import_manager().get_optim()


def create_optimizer(optimizer_name: str, parameters, **kwargs):
    """创建优化器"""
    return get_torch_import_manager().create_optimizer(optimizer_name, parameters, **kwargs)


def create_loss_function(loss_name: str, **kwargs):
    """创建损失函数"""
    return get_torch_import_manager().create_loss_function(loss_name, **kwargs)


# 装饰器支持

def torch_import_required(*required_modules):
    """
    装饰器：确保所需的torch模块已导入
    
    Args:
        *required_modules: 需要的模块列表
    """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            manager = get_torch_import_manager()
            
            # 检查所需模块
            for module_name in required_modules:
                if manager.get_module(module_name) is None:
                    raise ImportError(f"函数 '{func.__name__}' 需要模块 '{module_name}'")
            
            return func(*args, **kwargs)
        return wrapper
    return decorator


# 使用示例和测试函数

def test_torch_import_manager():
    """测试torch导入管理器"""
    manager = get_torch_import_manager()
    
    print("🧪 测试PyTorch导入管理器...")
    
    # 测试基本导入
    torch = manager.get_torch()
    nn = manager.get_nn()
    F = manager.get_functional()
    
    print(f"✅ torch导入: {torch is not None}")
    print(f"✅ nn导入: {nn is not None}")
    print(f"✅ F导入: {F is not None}")
    
    # 测试类获取
    linear_class = manager.get_class('torch.nn.Linear')
    adam_class = manager.get_class('torch.optim.Adam')
    
    print(f"✅ Linear类: {linear_class is not None}")
    print(f"✅ Adam类: {adam_class is not None}")
    
    # 测试统计信息
    stats = manager.get_import_statistics()
    print(f"📊 导入统计: {stats}")
    
    print("🎉 测试完成!")


if __name__ == "__main__":
    test_torch_import_manager()
