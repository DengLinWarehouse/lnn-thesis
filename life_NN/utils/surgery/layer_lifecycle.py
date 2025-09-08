"""
层级生命周期管理 - 向后兼容接口

这是原layer_lifecycle.py的向后兼容接口，实际功能已拆分到layer_lifecycle模块中。
现有代码可以继续使用原有的导入方式，而新代码建议使用模块化的接口。

向后兼容使用:
    from life_NN.utils.surgery.layer_lifecycle import LayerLifecycleManager  # 继续可用
    
推荐的新用法:
    from life_NN.utils.surgery.layer_lifecycle import LayerLifecycleManager  # 推荐
"""

# 向后兼容导入
from .layer_lifecycle import LayerLifecycleManager

# 为了完全兼容，也导出所有子组件
from .layer_lifecycle import (
    LayerDynamicsConfig,
    LayerLifeMetrics,
    LayerDependencyGraph,
    LayerDeathDetector,
    LayerBirthDetector
)

# 保持原有的所有导出
__all__ = [
    'LayerDynamicsConfig',
    'LayerLifeMetrics',
    'LayerDependencyGraph',
    'LayerDeathDetector',
    'LayerBirthDetector',
    'LayerLifecycleManager'
]

# 兼容性提示
import warnings

def _show_migration_warning():
    """显示迁移提示"""
    warnings.warn(
        "layer_lifecycle.py接口已重构为模块化设计。"
        "建议使用 'from life_NN.utils.surgery.layer_lifecycle import LayerLifecycleManager' 获得更好的性能。"
        "当前接口保持兼容，但可能在未来版本中弃用。",
        FutureWarning,
        stacklevel=3
    )

# 可选：在导入时显示一次性提示
# _show_migration_warning()
