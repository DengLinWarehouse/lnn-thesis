#!/usr/bin/env python3
"""
工具管理器主类（重构版）

统一管理analyze_logs和historical_data_analysis工具的使用，
提供简化的接口和标准化的工作流程。

这是原tools_manager.py的重构版本，功能被拆分到多个专门的模块中。
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
from datetime import datetime

from .tool_discovery import ToolDiscovery
from .analysis_executor import AnalysisExecutor
from .historical_analyzer import HistoricalAnalyzer


class ToolsManager:
    """分析工具统一管理器（重构版）"""
    
    def __init__(self, workspace_root: Optional[Path] = None):
        """
        初始化工具管理器
        
        Args:
            workspace_root: 工作空间根目录
        """
        self.workspace_root = workspace_root or Path(__file__).parent.parent
        
        # 初始化各个组件
        self.discovery = ToolDiscovery(self.workspace_root)
        self.analysis_executor = AnalysisExecutor(self.workspace_root, self.discovery.logger)
        self.historical_analyzer = HistoricalAnalyzer(self.workspace_root, self.discovery.logger)
        
        # 保持原有接口的引用
        self.logger = self.discovery.logger
    
    # === 工具发现和配置接口 ===
    
    def list_available_tools(self) -> Dict[str, Dict]:
        """列出所有可用的分析工具"""
        return self.discovery.list_available_tools()
    
    def check_tool_dependencies(self, tool_name: str) -> Tuple[bool, List[str]]:
        """检查工具依赖"""
        return self.discovery.check_tool_dependencies(tool_name)
    
    def find_training_logs(self, task_type: Optional[str] = None, 
                          limit: int = 10) -> List[Dict[str, str]]:
        """查找训练日志文件"""
        return self.discovery.find_training_logs(task_type, limit)
    
    # === 日志分析接口 ===
    
    def run_analyze_logs(self, mode: str = "interactive", 
                        log_files: Optional[List[str]] = None,
                        output_dir: Optional[str] = None,
                        task_filter: Optional[str] = None,
                        **kwargs) -> Dict[str, Any]:
        """运行训练日志分析"""
        return self.analysis_executor.run_analyze_logs(
            mode=mode,
            log_files=log_files,
            output_dir=output_dir,
            task_filter=task_filter,
            **kwargs
        )
    
    def auto_analyze_latest_experiment(self, task_type: Optional[str] = None) -> Dict[str, Any]:
        """自动分析最新的实验"""
        return self.analysis_executor.auto_analyze_latest_experiment(task_type)
    
    # === 历史数据分析接口 ===
    
    def run_historical_analysis(self, mode: str = "dashboard", **kwargs) -> Dict[str, Any]:
        """运行历史数据分析"""
        return self.historical_analyzer.run_historical_analysis(mode=mode, **kwargs)
    
    def generate_comprehensive_report(self, output_dir: Optional[str] = None) -> Dict[str, Any]:
        """生成综合分析报告"""
        return self.historical_analyzer.generate_comprehensive_report(output_dir)
    
    # === 系统验证接口 ===
    
    def validate_environment(self) -> Dict[str, Any]:
        """
        验证整体分析环境
        
        Returns:
            环境验证结果
        """
        self.logger.info("验证分析工具环境")
        
        # 验证各个组件
        analysis_validation = self.analysis_executor.validate_analysis_environment()
        historical_validation = self.historical_analyzer.validate_historical_environment()
        
        # 合并结果
        overall_result = {
            "valid": analysis_validation["valid"] and historical_validation["valid"],
            "components": {
                "analyze_logs": analysis_validation,
                "historical_analysis": historical_validation
            },
            "summary": {
                "total_checks": len(analysis_validation["checks"]) + len(historical_validation["checks"]),
                "total_errors": len(analysis_validation["errors"]) + len(historical_validation["errors"]),
                "validation_time": datetime.now().isoformat()
            }
        }
        
        return overall_result
    
    # === 便捷工作流接口 ===
    
    def quick_analysis_workflow(self, task_type: Optional[str] = None) -> Dict[str, Any]:
        """
        快速分析工作流
        
        自动执行完整的分析流程：
        1. 查找最新日志
        2. 运行日志分析
        3. 生成报告
        
        Args:
            task_type: 任务类型过滤
            
        Returns:
            工作流执行结果
        """
        self.logger.info(f"启动快速分析工作流 - 任务类型: {task_type or '全部'}")
        
        workflow_result = {
            "workflow": "quick_analysis",
            "task_type": task_type,
            "steps": [],
            "success": True
        }
        
        try:
            # 步骤1: 查找日志
            self.logger.info("步骤1: 查找训练日志")
            log_files = self.find_training_logs(task_type=task_type, limit=3)
            
            step1_result = {
                "step": "find_logs",
                "success": len(log_files) > 0,
                "found_logs": len(log_files),
                "details": log_files[:3] if log_files else []
            }
            workflow_result["steps"].append(step1_result)
            
            if not log_files:
                workflow_result["success"] = False
                workflow_result["error"] = "没有找到训练日志文件"
                return workflow_result
            
            # 步骤2: 运行分析
            self.logger.info("步骤2: 运行日志分析")
            analysis_result = self.run_analyze_logs(
                mode="single",
                log_files=[log_files[0]["path"]],
                output_dir=f"./quick_analysis_{task_type or 'latest'}"
            )
            
            step2_result = {
                "step": "run_analysis",
                "success": analysis_result.get("success", False),
                "details": analysis_result
            }
            workflow_result["steps"].append(step2_result)
            
            if not analysis_result.get("success", False):
                workflow_result["success"] = False
                workflow_result["error"] = f"分析失败: {analysis_result.get('error', '未知错误')}"
                return workflow_result
            
            # 步骤3: 生成摘要
            self.logger.info("步骤3: 生成分析摘要")
            workflow_result["analysis_summary"] = {
                "analyzed_log": log_files[0]["name"],
                "task_type": log_files[0]["task_type"],
                "analysis_mode": "single",
                "output_files": analysis_result.get("generated_files", [])
            }
            
            self.logger.info("快速分析工作流完成")
            return workflow_result
            
        except Exception as e:
            error_msg = f"快速分析工作流失败: {str(e)}"
            self.logger.error(error_msg)
            workflow_result["success"] = False
            workflow_result["error"] = error_msg
            workflow_result["exception"] = str(e)
            return workflow_result
    
    # === 使用指南接口 ===
    
    def show_usage_guide(self) -> str:
        """显示使用指南"""
        return self.discovery.show_usage_guide()
    
    def get_system_status(self) -> Dict[str, Any]:
        """
        获取系统状态
        
        Returns:
            系统状态信息
        """
        return {
            "workspace_root": str(self.workspace_root),
            "available_tools": list(self.list_available_tools().keys()),
            "environment_valid": self.validate_environment()["valid"],
            "recent_logs_count": len(self.find_training_logs(limit=10)),
            "status_check_time": datetime.now().isoformat()
        }


# 为了保持向后兼容，这里提供主入口函数
def main():
    """命令行入口函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description="分析工具管理器")
    parser.add_argument("--list-tools", action="store_true", help="列出可用工具")
    parser.add_argument("--validate", action="store_true", help="验证环境")
    parser.add_argument("--quick-analysis", action="store_true", help="快速分析最新实验")
    parser.add_argument("--task-type", help="任务类型过滤")
    parser.add_argument("--usage-guide", action="store_true", help="显示使用指南")
    
    args = parser.parse_args()
    
    # 初始化管理器
    manager = ToolsManager()
    
    if args.list_tools:
        tools = manager.list_available_tools()
        print("🔧 可用分析工具:")
        for name, config in tools.items():
            print(f"  • {config['name']}")
            print(f"    {config['description']}")
    
    elif args.validate:
        result = manager.validate_environment()
        print("🔍 环境验证结果:")
        print(f"  总体状态: {'✅ 有效' if result['valid'] else '❌ 无效'}")
        print(f"  检查项目: {result['summary']['total_checks']}")
        print(f"  错误数量: {result['summary']['total_errors']}")
    
    elif args.quick_analysis:
        result = manager.quick_analysis_workflow(task_type=args.task_type)
        print("🚀 快速分析结果:")
        print(f"  状态: {'✅ 成功' if result['success'] else '❌ 失败'}")
        if result['success']:
            print(f"  分析的日志: {result['analysis_summary']['analyzed_log']}")
        else:
            print(f"  错误: {result.get('error', '未知错误')}")
    
    elif args.usage_guide:
        print(manager.show_usage_guide())
    
    else:
        print("使用 --help 查看可用选项")


if __name__ == "__main__":
    main()
