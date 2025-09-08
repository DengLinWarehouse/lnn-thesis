#!/usr/bin/env python3
"""
分析工具执行器模块

负责执行analyze_logs工具的各种分析模式。
"""

import json
import subprocess
import sys
import logging
from pathlib import Path
from typing import Dict, List, Optional, Any


class AnalysisExecutor:
    """分析工具执行器"""
    
    def __init__(self, workspace_root: Path, logger: logging.Logger):
        """
        初始化分析执行器
        
        Args:
            workspace_root: 工作空间根目录
            logger: 日志记录器
        """
        self.workspace_root = workspace_root
        self.logger = logger
        self.analyze_logs_dir = self.workspace_root / "analyze_logs"
    
    def run_analyze_logs(self, mode: str = "interactive", 
                        log_files: Optional[List[str]] = None,
                        output_dir: Optional[str] = None,
                        task_filter: Optional[str] = None,
                        **kwargs) -> Dict[str, Any]:
        """
        运行训练日志分析
        
        Args:
            mode: 分析模式 (interactive, single, batch, aggregate)
            log_files: 要分析的日志文件列表
            output_dir: 输出目录
            task_filter: 任务类型过滤
            **kwargs: 其他参数
            
        Returns:
            分析结果字典
        """
        self.logger.info(f"启动日志分析 - 模式: {mode}")
        
        try:
            # 构建命令参数
            cmd = [sys.executable, "-m", "analyze_logs"]
            
            # 根据模式添加参数
            if mode == "interactive":
                cmd.append("--interactive")
            elif mode == "single":
                cmd.append("--mode=single")
                if log_files:
                    cmd.extend(["--log-file", log_files[0]])
            elif mode == "batch":
                cmd.append("--mode=batch")
                if log_files:
                    for log_file in log_files:
                        cmd.extend(["--log-file", log_file])
            elif mode == "aggregate":
                cmd.append("--mode=aggregate")
                if task_filter:
                    cmd.extend(["--task-filter", task_filter])
            
            # 输出目录
            if output_dir:
                cmd.extend(["--output-dir", output_dir])
            
            # 任务过滤
            if task_filter and mode != "aggregate":
                cmd.extend(["--task-filter", task_filter])
            
            # 其他参数
            for key, value in kwargs.items():
                if key.startswith("enable_") and value:
                    cmd.append(f"--{key.replace('_', '-')}")
                elif value is not None:
                    cmd.extend([f"--{key.replace('_', '-')}", str(value)])
            
            self.logger.info(f"执行命令: {' '.join(cmd)}")
            
            # 执行分析
            result = subprocess.run(
                cmd,
                cwd=self.workspace_root,
                capture_output=True,
                text=True,
                encoding='utf-8'
            )
            
            # 处理结果
            if result.returncode == 0:
                self.logger.info("日志分析完成")
                
                # 尝试解析输出中的JSON结果
                analysis_result = {
                    "success": True,
                    "mode": mode,
                    "output": result.stdout,
                    "command": ' '.join(cmd)
                }
                
                # 查找生成的输出文件
                if output_dir:
                    output_path = Path(output_dir)
                    if output_path.exists():
                        generated_files = list(output_path.glob("*"))
                        analysis_result["generated_files"] = [str(f) for f in generated_files]
                
                return analysis_result
            else:
                error_msg = f"分析失败 (退出码: {result.returncode})"
                self.logger.error(error_msg)
                self.logger.error(f"错误输出: {result.stderr}")
                
                return {
                    "success": False,
                    "error": error_msg,
                    "stderr": result.stderr,
                    "stdout": result.stdout,
                    "command": ' '.join(cmd)
                }
                
        except Exception as e:
            error_msg = f"执行analyze_logs时发生异常: {str(e)}"
            self.logger.error(error_msg)
            return {
                "success": False,
                "error": error_msg,
                "exception": str(e)
            }
    
    def auto_analyze_latest_experiment(self, task_type: Optional[str] = None) -> Dict[str, Any]:
        """
        自动分析最新的实验
        
        Args:
            task_type: 任务类型
            
        Returns:
            分析结果
        """
        self.logger.info(f"自动分析最新实验 - 任务类型: {task_type or '全部'}")
        
        try:
            # 导入工具发现器来查找日志
            from .tool_discovery import ToolDiscovery
            discovery = ToolDiscovery(self.workspace_root)
            
            # 查找最新的日志文件
            log_files = discovery.find_training_logs(task_type=task_type, limit=1)
            
            if not log_files:
                return {
                    "success": False,
                    "error": "没有找到训练日志文件",
                    "task_type": task_type
                }
            
            latest_log = log_files[0]
            self.logger.info(f"找到最新日志: {latest_log['name']}")
            
            # 执行分析
            return self.run_analyze_logs(
                mode="single",
                log_files=[latest_log["path"]],
                output_dir=f"./analysis_results/{latest_log['task_type']}_latest"
            )
            
        except Exception as e:
            error_msg = f"自动分析失败: {str(e)}"
            self.logger.error(error_msg)
            return {
                "success": False,
                "error": error_msg,
                "exception": str(e)
            }
    
    def validate_analysis_environment(self) -> Dict[str, Any]:
        """
        验证分析环境
        
        Returns:
            验证结果
        """
        validation_result = {
            "valid": True,
            "checks": [],
            "errors": []
        }
        
        # 检查analyze_logs目录
        if self.analyze_logs_dir.exists():
            validation_result["checks"].append("✅ analyze_logs目录存在")
        else:
            validation_result["valid"] = False
            validation_result["errors"].append("❌ analyze_logs目录不存在")
        
        # 检查主要脚本
        main_script = self.analyze_logs_dir / "__main__.py"
        if main_script.exists():
            validation_result["checks"].append("✅ 主分析脚本存在")
        else:
            validation_result["valid"] = False
            validation_result["errors"].append("❌ 主分析脚本不存在")
        
        # 检查Python环境
        try:
            import matplotlib
            import pandas
            import numpy
            validation_result["checks"].append("✅ 数据分析依赖包可用")
        except ImportError as e:
            validation_result["valid"] = False
            validation_result["errors"].append(f"❌ 缺少依赖包: {str(e)}")
        
        return validation_result
