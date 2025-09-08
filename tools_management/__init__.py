"""
工具管理模块

统一的分析工具管理系统，提供模块化的工具发现、执行和分析功能。

主要组件:
- ToolDiscovery: 工具发现和配置管理
- AnalysisExecutor: 日志分析执行器
- HistoricalAnalyzer: 历史数据分析器
- ToolsManager: 统一管理器接口

使用示例:
    from tools_management import ToolsManager
    
    manager = ToolsManager()
    manager.run_analyze_logs(mode="interactive")
"""

from .tool_discovery import ToolDiscovery
from .analysis_executor import AnalysisExecutor
from .historical_analyzer import HistoricalAnalyzer
from .tools_manager_new import ToolsManager

__all__ = [
    'ToolDiscovery',
    'AnalysisExecutor', 
    'HistoricalAnalyzer',
    'ToolsManager'
]

__version__ = "2.0.0"
__author__ = "DengLinWarehouse"
__description__ = "Modular analysis tools management system"
