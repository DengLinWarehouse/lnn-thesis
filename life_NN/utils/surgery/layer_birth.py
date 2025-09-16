"""
层级生长机制 - 统一接口

提供向后兼容的接口，实际功能已模块化到layer_birth目录中。

作者：DengLinWarehouse
版本：v2.0 - 模块化重构版
"""

from typing import Dict, List, Optional, Tuple, Any, Union
import torch
import torch.nn as nn

# 导入模块化组件
from .layer_birth import (
    AdaptiveLayer,
    AdaptiveActivation,
    Swish,
    Mish,
    SimpleSelfAttention,
    LayerBirthExecutor,
    InsertionValidator,
    LayerDesigner,
    ConnectionManager
)

# 导出所有组件（保持向后兼容）
__all__ = [
    'AdaptiveLayer',
    'AdaptiveActivation',
    'Swish',
    'Mish',
    'SimpleSelfAttention',
    'LayerBirthExecutor',
    'InsertionValidator',
    'LayerDesigner',
    'ConnectionManager'
]

# 兼容性提示
import warnings

def _show_migration_warning():
    """显示迁移提示"""
    warnings.warn(
        "layer_birth.py已重构为模块化设计。"
        "建议使用新的模块化接口获得更好的性能和可维护性。"
        "当前接口保持兼容，但可能在未来版本中弃用。",
        FutureWarning,
        stacklevel=3
    )

# 可选：在导入时显示一次性提示
# _show_migration_warning()

# 便捷函数：快速创建生长执行器
def create_layer_birth_executor() -> LayerBirthExecutor:
    """
    创建层级生长执行器的便捷函数
    
    返回:
        LayerBirthExecutor实例
    """
    return LayerBirthExecutor()

# 便捷函数：快速创建自适应层
def create_adaptive_layer(
    input_dim: int,
    output_dim: int,
    layer_type: str = "enhanced_linear",
    **kwargs
) -> AdaptiveLayer:
    """
    创建自适应层的便捷函数
    
    参数:
        input_dim: 输入维度
        output_dim: 输出维度
        layer_type: 层类型
        **kwargs: 其他参数
        
    返回:
        AdaptiveLayer实例
    """
    return AdaptiveLayer(
        input_dim=input_dim,
        output_dim=output_dim,
        layer_type=layer_type,
        **kwargs
    )
