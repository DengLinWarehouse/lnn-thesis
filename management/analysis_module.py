#!/usr/bin/env python3
"""
数据分析管理模块

整合原tools_management和data_analysis的功能，提供统一的分析管理。
"""

import json
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Any

# 导入原有组件（复用现有代码）
import sys
sys.path.append(str(Path(__file__).parent.parent))

from data_analysis.manager import DataAnalysisManager
from tools_management.analysis_executor import AnalysisExecutor
from tools_management.historical_analyzer import HistoricalAnalyzer
from tools_management.tool_discovery import ToolDiscovery


class AnalysisModule:
    """数据分析管理模块"""
    
    def __init__(self, workspace_root: Path, logger):
        self.workspace_root = workspace_root
        self.logger = logger
        
        # 初始化工具发现组件
        self.discovery = ToolDiscovery(workspace_root)
        self.analysis_executor = AnalysisExecutor(workspace_root, logger)
        self.historical_analyzer = HistoricalAnalyzer(workspace_root, logger)
        
        self.logger.info("📊 数据分析模块初始化完成")
    
    def run_data_analysis(self, task_type: str, analysis_type: str, 
                         sessions: Optional[List[str]] = None, **kwargs) -> str:
        """运行数据分析"""
        try:
            # 使用新的数据分析管理器
            data_manager = DataAnalysisManager(task_type)
            
            if analysis_type == "report":
                return data_manager.generate_optimization_report()
            elif analysis_type == "lifecycle":
                return data_manager.run_lnn_lifecycle_analysis(**kwargs)
            elif analysis_type == "comparative":
                return data_manager.run_comparative_analysis(**kwargs)
            elif analysis_type == "sensitivity":
                return data_manager.run_hyperparameter_analysis("sensitivity_analysis", sessions, **kwargs)
            else:
                return data_manager.run_hyperparameter_analysis(analysis_type, sessions, **kwargs)
                
        except Exception as e:
            self.logger.error(f"❌ 数据分析失败: {str(e)}")
            raise
    
    def run_log_analysis(self, mode: str = "interactive", 
                        log_files: Optional[List[str]] = None,
                        output_dir: Optional[str] = None, **kwargs) -> Dict[str, Any]:
        """运行统一数据分析"""
        return self.analysis_executor.run_unified_analysis(
            mode=mode,
            log_files=log_files,
            output_dir=output_dir,
            **kwargs
        )
    
    def generate_comprehensive_report(self, task_type: str, 
                                    output_dir: Optional[str] = None) -> Dict[str, Any]:
        """生成综合分析报告"""
        try:
            # 结合数据分析和历史分析
            data_manager = DataAnalysisManager(task_type)
            data_report = data_manager.generate_optimization_report()
            
            historical_report = self.historical_analyzer.generate_comprehensive_report(output_dir)
            
            return {
                "success": True,
                "data_analysis_report": data_report,
                "historical_analysis_report": historical_report,
                "report_time": datetime.now().isoformat()
            }
            
        except Exception as e:
            self.logger.error(f"❌ 综合报告生成失败: {str(e)}")
            return {
                "success": False,
                "error": str(e)
            }
    
    def list_available_tools(self) -> Dict[str, Dict]:
        """列出可用的分析工具"""
        return self.discovery.list_available_tools()
    
    def check_tool_dependencies(self, tool_name: str) -> tuple:
        """检查工具依赖"""
        return self.discovery.check_tool_dependencies(tool_name)
    
    def auto_analyze_latest_experiment(self, task_type: str) -> Dict[str, Any]:
        """自动分析最新实验"""
        return self.analysis_executor.auto_analyze_latest_experiment(task_type)
    
    def get_system_status(self) -> Dict[str, Any]:
        """获取分析系统状态"""
        available_tools = self.list_available_tools()
        
        return {
            "available_tools": len(available_tools),
            "discovery_status": "active",
            "analysis_executor_status": "active", 
            "historical_analyzer_status": "active"
        }
    
    def validate_environment(self) -> Dict[str, Any]:
        """验证分析环境"""
        try:
            # 检查数据分析目录
            data_analysis_dir = self.workspace_root / "data_analysis"
            data_analysis_exists = data_analysis_dir.exists()
            
            # 检查分析工具
            tools_dir = data_analysis_dir / "tools"
            tools_exists = tools_dir.exists() if data_analysis_exists else False
            
            # 检查历史数据分析
            historical_dir = self.workspace_root / "historical_data_analysis"
            historical_exists = historical_dir.exists()
            
            # 检查统一分析器
            unified_analyzer = self.workspace_root / "data_analysis/unified_analyzer.py"
            unified_analyzer_exists = unified_analyzer.exists()
            
            is_valid = (data_analysis_exists and tools_exists and 
                       historical_exists and unified_analyzer_exists)
            
            return {
                "status": "valid" if is_valid else "invalid",
                "details": {
                    "data_analysis_directory": data_analysis_exists,
                    "tools_directory": tools_exists,
                    "historical_analysis_directory": historical_exists,
                    "unified_analyzer_available": unified_analyzer_exists
                }
            }
            
        except Exception as e:
            return {
                "status": "invalid",
                "error": str(e)
            }
