#!/usr/bin/env python3
"""
工具管理器 - 向后兼容接口

这是原tools_manager.py的向后兼容接口，实际功能已拆分到tools_management模块中。
现有代码可以继续使用原有的导入方式，而新代码建议使用模块化的接口。

向后兼容使用:
    from tools_manager import ToolsManager  # 继续可用
    
推荐的新用法:
    from tools_management import ToolsManager  # 推荐
"""

# 向后兼容导入
from tools_management import ToolsManager

# 为了完全兼容，也导出所有子组件
from tools_management import (
    ToolDiscovery,
    AnalysisExecutor, 
    HistoricalAnalyzer
)

# 保持原有的所有导出
__all__ = [
    'ToolsManager',
    'ToolDiscovery',
    'AnalysisExecutor',
    'HistoricalAnalyzer'
]

# 兼容性提示
import warnings

def _show_migration_warning():
    """显示迁移提示"""
    warnings.warn(
        "tools_manager.py接口已重构为模块化设计。"
        "建议使用 'from tools_management import ToolsManager' 获得更好的性能。"
        "当前接口保持兼容，但可能在未来版本中弃用。",
        FutureWarning,
        stacklevel=3
    )

# 可选：在导入时显示一次性提示
# _show_migration_warning()
