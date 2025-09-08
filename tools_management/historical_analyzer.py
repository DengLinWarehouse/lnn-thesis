#!/usr/bin/env python3
"""
历史数据分析器模块

负责执行historical_data_analysis工具的各种分析模式。
"""

import json
import subprocess
import sys
import logging
from pathlib import Path
from typing import Dict, List, Optional, Any


class HistoricalAnalyzer:
    """历史数据分析器"""
    
    def __init__(self, workspace_root: Path, logger: logging.Logger):
        """
        初始化历史数据分析器
        
        Args:
            workspace_root: 工作空间根目录
            logger: 日志记录器
        """
        self.workspace_root = workspace_root
        self.logger = logger
        self.historical_analysis_dir = self.workspace_root / "historical_data_analysis"
    
    def run_historical_analysis(self, mode: str = "dashboard", **kwargs) -> Dict[str, Any]:
        """
        运行历史数据分析
        
        Args:
            mode: 分析模式 (dashboard, insights, comparison)
            **kwargs: 其他参数
            
        Returns:
            分析结果字典
        """
        self.logger.info(f"启动历史数据分析 - 模式: {mode}")
        
        try:
            if mode == "dashboard":
                return self._run_dashboard(**kwargs)
            elif mode == "insights":
                return self._run_insights_analysis(**kwargs)
            elif mode == "comparison":
                return self._run_comparison_analysis(**kwargs)
            else:
                return {
                    "success": False,
                    "error": f"不支持的分析模式: {mode}"
                }
                
        except Exception as e:
            error_msg = f"历史数据分析失败: {str(e)}"
            self.logger.error(error_msg)
            return {
                "success": False,
                "error": error_msg,
                "exception": str(e)
            }
    
    def _run_dashboard(self, port: int = 8050, host: str = "127.0.0.1", 
                      background: bool = False, **kwargs) -> Dict[str, Any]:
        """运行交互式仪表板"""
        dashboard_script = self.historical_analysis_dir / "run_dashboard.py"
        
        if not dashboard_script.exists():
            return {
                "success": False,
                "error": f"仪表板脚本不存在: {dashboard_script}"
            }
        
        cmd = [sys.executable, str(dashboard_script)]
        
        # 添加参数
        if port != 8050:
            cmd.extend(["--port", str(port)])
        if host != "127.0.0.1":
            cmd.extend(["--host", host])
        
        self.logger.info(f"启动仪表板: {' '.join(cmd)}")
        
        try:
            if background:
                # 后台运行
                process = subprocess.Popen(
                    cmd,
                    cwd=self.workspace_root,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True
                )
                return {
                    "success": True,
                    "mode": "dashboard",
                    "url": f"http://{host}:{port}",
                    "process_id": process.pid,
                    "background": True
                }
            else:
                # 前台运行
                result = subprocess.run(
                    cmd,
                    cwd=self.workspace_root,
                    capture_output=True,
                    text=True,
                    timeout=300  # 5分钟超时
                )
                
                return {
                    "success": result.returncode == 0,
                    "mode": "dashboard",
                    "output": result.stdout,
                    "error": result.stderr if result.returncode != 0 else None
                }
        except subprocess.TimeoutExpired:
            return {
                "success": False,
                "error": "仪表板启动超时",
                "timeout": True
            }
    
    def _run_insights_analysis(self, config_file: Optional[str] = None, 
                             output_dir: Optional[str] = None, **kwargs) -> Dict[str, Any]:
        """运行数据洞察分析"""
        insights_script = self.historical_analysis_dir / "hyperparam_insights.py"
        
        if not insights_script.exists():
            return {
                "success": False,
                "error": f"洞察分析脚本不存在: {insights_script}"
            }
        
        cmd = [sys.executable, str(insights_script)]
        
        # 添加配置文件
        if config_file:
            cmd.extend(["--config", config_file])
        else:
            # 使用默认配置
            default_config = self.historical_analysis_dir / "examples" / "insights_config.yaml"
            if default_config.exists():
                cmd.extend(["--config", str(default_config)])
        
        # 输出目录
        if output_dir:
            cmd.extend(["--output-dir", output_dir])
        
        self.logger.info(f"执行洞察分析: {' '.join(cmd)}")
        
        result = subprocess.run(
            cmd,
            cwd=self.workspace_root,
            capture_output=True,
            text=True
        )
        
        return {
            "success": result.returncode == 0,
            "mode": "insights",
            "output": result.stdout,
            "error": result.stderr if result.returncode != 0 else None,
            "command": ' '.join(cmd)
        }
    
    def _run_comparison_analysis(self, tasks: Optional[List[str]] = None,
                               output_dir: Optional[str] = None, **kwargs) -> Dict[str, Any]:
        """运行配置对比分析"""
        # 这里可以调用配置对比脚本
        # 目前先返回基本信息
        
        comparison_results = {
            "success": True,
            "mode": "comparison",
            "analysis_type": "configuration_comparison",
            "tasks_analyzed": tasks or ["cifar100", "ptb", "creditcardfraud"]
        }
        
        # 查找可用的配置对比报告
        reports_dir = self.historical_analysis_dir / "config_reports"
        if reports_dir.exists():
            report_files = list(reports_dir.glob("*.json"))
            comparison_results["available_reports"] = [str(f) for f in report_files]
            
            if report_files:
                # 读取最新的报告
                latest_report = max(report_files, key=lambda x: x.stat().st_mtime)
                try:
                    with open(latest_report, 'r', encoding='utf-8') as f:
                        latest_data = json.load(f)
                    comparison_results["latest_report"] = latest_data
                    comparison_results["latest_report_file"] = str(latest_report)
                except Exception as e:
                    self.logger.warning(f"无法读取最新报告: {e}")
        
        return comparison_results
    
    def generate_comprehensive_report(self, output_dir: Optional[str] = None) -> Dict[str, Any]:
        """
        生成综合分析报告
        
        Args:
            output_dir: 输出目录
            
        Returns:
            报告生成结果
        """
        self.logger.info("生成综合历史数据分析报告")
        
        try:
            # 设置输出目录
            if output_dir is None:
                output_dir = f"./historical_reports/{self.logger.name}_{self._get_timestamp()}"
            
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
            
            # 运行各种分析
            results = {}
            
            # 1. 洞察分析
            insights_result = self._run_insights_analysis(output_dir=str(output_path / "insights"))
            results["insights"] = insights_result
            
            # 2. 配置对比
            comparison_result = self._run_comparison_analysis(output_dir=str(output_path / "comparison"))
            results["comparison"] = comparison_result
            
            # 3. 生成综合报告摘要
            summary = {
                "generated_at": self._get_timestamp(),
                "output_directory": str(output_path),
                "analysis_modules": list(results.keys()),
                "success_count": sum(1 for r in results.values() if r.get("success", False)),
                "total_count": len(results)
            }
            
            # 保存摘要
            summary_file = output_path / "analysis_summary.json"
            with open(summary_file, 'w', encoding='utf-8') as f:
                json.dump(summary, f, ensure_ascii=False, indent=2)
            
            self.logger.info(f"综合报告生成完成: {output_path}")
            
            return {
                "success": True,
                "output_directory": str(output_path),
                "summary": summary,
                "detailed_results": results
            }
            
        except Exception as e:
            error_msg = f"生成综合报告失败: {str(e)}"
            self.logger.error(error_msg)
            return {
                "success": False,
                "error": error_msg,
                "exception": str(e)
            }
    
    def _get_timestamp(self) -> str:
        """获取时间戳"""
        from datetime import datetime
        return datetime.now().strftime("%Y%m%d_%H%M%S")
    
    def validate_historical_environment(self) -> Dict[str, Any]:
        """
        验证历史分析环境
        
        Returns:
            验证结果
        """
        validation_result = {
            "valid": True,
            "checks": [],
            "errors": []
        }
        
        # 检查历史分析目录
        if self.historical_analysis_dir.exists():
            validation_result["checks"].append("✅ 历史数据分析目录存在")
        else:
            validation_result["valid"] = False
            validation_result["errors"].append("❌ 历史数据分析目录不存在")
        
        # 检查关键脚本
        scripts_to_check = [
            "run_dashboard.py",
            "hyperparam_insights.py",
            "interactive_dashboard.py"
        ]
        
        for script_name in scripts_to_check:
            script_path = self.historical_analysis_dir / script_name
            if script_path.exists():
                validation_result["checks"].append(f"✅ {script_name} 存在")
            else:
                validation_result["errors"].append(f"⚠️ {script_name} 不存在")
        
        # 检查数据文件
        data_files = list(self.historical_analysis_dir.glob("*.csv"))
        if data_files:
            validation_result["checks"].append(f"✅ 找到 {len(data_files)} 个数据文件")
        else:
            validation_result["errors"].append("⚠️ 没有找到历史数据文件")
        
        # 检查配置目录
        config_examples = self.historical_analysis_dir / "examples"
        if config_examples.exists():
            validation_result["checks"].append("✅ 配置示例目录存在")
        else:
            validation_result["errors"].append("⚠️ 配置示例目录不存在")
        
        return validation_result
