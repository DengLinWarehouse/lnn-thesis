#!/usr/bin/env python3
"""
训练监控模块

负责监控训练进度、分析结果和清理实验。
"""

import json
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Any
from datetime import datetime
import logging


class TaskMonitor:
    """训练任务监控器"""
    
    def __init__(self, workspace_root: Path, logger: logging.Logger):
        """
        初始化训练监控器
        
        Args:
            workspace_root: 工作空间根目录
            logger: 日志记录器
        """
        self.workspace_root = workspace_root
        self.logger = logger
        self.experiments_dir = workspace_root / "life_NN" / "experiments"
    
    def monitor_training_progress(self, experiment_name: str, task_type: str) -> Dict[str, Any]:
        """
        监控训练进度
        
        Args:
            experiment_name: 实验名称
            task_type: 任务类型
            
        Returns:
            训练进度信息
        """
        experiment_dir = self.experiments_dir / task_type / experiment_name
        
        if not experiment_dir.exists():
            return {
                "error": f"实验目录不存在: {experiment_dir}",
                "exists": False
            }
        
        progress_info = {
            "experiment_name": experiment_name,
            "task_type": task_type,
            "experiment_dir": str(experiment_dir),
            "status": "unknown",
            "progress": {},
            "logs": {},
            "files": {},
            "last_updated": datetime.now().isoformat()
        }
        
        try:
            # 检查实验状态
            progress_info["status"] = self._get_experiment_status(experiment_dir)
            
            # 分析训练日志
            progress_info["progress"] = self._analyze_training_logs(experiment_dir)
            
            # 获取日志文件信息
            progress_info["logs"] = self._get_log_files_info(experiment_dir)
            
            # 获取输出文件信息
            progress_info["files"] = self._get_output_files_info(experiment_dir)
            
            # 读取实验元数据
            metadata_file = experiment_dir / "experiment_metadata.json"
            if metadata_file.exists():
                with open(metadata_file, 'r', encoding='utf-8') as f:
                    metadata = json.load(f)
                progress_info["metadata"] = metadata
            
            self.logger.info(f"监控完成 - 实验: {experiment_name}, 状态: {progress_info['status']}")
            return progress_info
            
        except Exception as e:
            error_msg = f"监控训练进度失败: {e}"
            self.logger.error(error_msg)
            progress_info["error"] = error_msg
            return progress_info
    
    def _get_experiment_status(self, experiment_dir: Path) -> str:
        """获取实验状态"""
        # 检查进程文件
        process_file = experiment_dir / "training_process.json"
        if process_file.exists():
            try:
                with open(process_file, 'r', encoding='utf-8') as f:
                    process_info = json.load(f)
                
                pid = process_info.get("pid")
                if pid:
                    try:
                        import psutil
                        if psutil.pid_exists(pid) and psutil.Process(pid).is_running():
                            return "running"
                        else:
                            return "stopped"
                    except ImportError:
                        # 没有psutil，检查其他指标
                        pass
            except Exception:
                pass
        
        # 检查结果文件
        result_file = experiment_dir / "training_result.json"
        if result_file.exists():
            try:
                with open(result_file, 'r', encoding='utf-8') as f:
                    result = json.load(f)
                
                if result.get("success", False):
                    return "completed"
                else:
                    return "failed"
            except Exception:
                pass
        
        # 检查日志文件是否存在
        logs_dir = experiment_dir / "logs"
        if logs_dir.exists() and any(logs_dir.iterdir()):
            return "initialized"
        
        return "unknown"
    
    def _analyze_training_logs(self, experiment_dir: Path) -> Dict[str, Any]:
        """分析训练日志"""
        progress = {
            "current_epoch": 0,
            "total_epochs": 0,
            "current_step": 0,
            "latest_metrics": {},
            "training_time": 0,
            "log_entries": 0
        }
        
        # 查找训练日志文件
        logs_dir = experiment_dir / "logs"
        if not logs_dir.exists():
            return progress
        
        # 查找JSON日志文件
        log_files = list(logs_dir.glob("*.json"))
        if not log_files:
            # 查找其他格式的日志
            log_files = list(logs_dir.glob("training_*.log"))
        
        if not log_files:
            return progress
        
        try:
            # 分析最新的日志文件
            latest_log = max(log_files, key=lambda x: x.stat().st_mtime)
            
            if latest_log.suffix == '.json':
                progress.update(self._parse_json_log(latest_log))
            else:
                progress.update(self._parse_text_log(latest_log))
                
        except Exception as e:
            self.logger.debug(f"分析训练日志失败: {e}")
        
        return progress
    
    def _parse_json_log(self, log_file: Path) -> Dict[str, Any]:
        """解析JSON格式的训练日志"""
        progress = {}
        
        try:
            with open(log_file, 'r', encoding='utf-8') as f:
                log_data = json.load(f)
            
            if isinstance(log_data, list) and log_data:
                # 获取最新的条目
                latest_entry = log_data[-1]
                
                progress["current_epoch"] = latest_entry.get("epoch", 0)
                progress["current_step"] = latest_entry.get("step", 0)
                progress["log_entries"] = len(log_data)
                
                # 提取最新指标
                metrics = {}
                for key in ["loss", "accuracy", "val_accuracy", "learning_rate"]:
                    if key in latest_entry:
                        metrics[key] = latest_entry[key]
                
                progress["latest_metrics"] = metrics
                
                # 计算训练时间
                if len(log_data) > 1:
                    start_time = log_data[0].get("timestamp")
                    end_time = latest_entry.get("timestamp")
                    if start_time and end_time:
                        try:
                            start_dt = datetime.fromisoformat(start_time.replace("Z", "+00:00"))
                            end_dt = datetime.fromisoformat(end_time.replace("Z", "+00:00"))
                            progress["training_time"] = (end_dt - start_dt).total_seconds()
                        except:
                            pass
                
        except Exception as e:
            self.logger.debug(f"解析JSON日志失败: {e}")
        
        return progress
    
    def _parse_text_log(self, log_file: Path) -> Dict[str, Any]:
        """解析文本格式的训练日志"""
        progress = {}
        
        try:
            with open(log_file, 'r', encoding='utf-8') as f:
                lines = f.readlines()
            
            # 简单的文本解析，查找epoch和loss信息
            for line in reversed(lines[-100:]):  # 检查最后100行
                line = line.lower()
                if "epoch" in line:
                    # 尝试提取epoch数字
                    import re
                    epoch_match = re.search(r'epoch[:\s]+(\d+)', line)
                    if epoch_match:
                        progress["current_epoch"] = int(epoch_match.group(1))
                        break
            
            progress["log_entries"] = len(lines)
            
        except Exception as e:
            self.logger.debug(f"解析文本日志失败: {e}")
        
        return progress
    
    def _get_log_files_info(self, experiment_dir: Path) -> Dict[str, Any]:
        """获取日志文件信息"""
        logs_info = {
            "files": [],
            "total_size_mb": 0,
            "latest_update": None
        }
        
        logs_dir = experiment_dir / "logs"
        if not logs_dir.exists():
            return logs_info
        
        try:
            total_size = 0
            latest_mtime = 0
            
            for log_file in logs_dir.iterdir():
                if log_file.is_file():
                    stat = log_file.stat()
                    size_mb = stat.st_size / (1024 * 1024)
                    total_size += size_mb
                    latest_mtime = max(latest_mtime, stat.st_mtime)
                    
                    logs_info["files"].append({
                        "name": log_file.name,
                        "size_mb": round(size_mb, 2),
                        "modified": datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M:%S")
                    })
            
            logs_info["total_size_mb"] = round(total_size, 2)
            if latest_mtime > 0:
                logs_info["latest_update"] = datetime.fromtimestamp(latest_mtime).strftime("%Y-%m-%d %H:%M:%S")
                
        except Exception as e:
            self.logger.debug(f"获取日志文件信息失败: {e}")
        
        return logs_info
    
    def _get_output_files_info(self, experiment_dir: Path) -> Dict[str, Any]:
        """获取输出文件信息"""
        files_info = {
            "checkpoints": [],
            "outputs": [],
            "analysis": []
        }
        
        # 检查检查点文件
        checkpoints_dir = experiment_dir / "checkpoints"
        if checkpoints_dir.exists():
            for ckpt_file in checkpoints_dir.glob("*.pth"):
                stat = ckpt_file.stat()
                files_info["checkpoints"].append({
                    "name": ckpt_file.name,
                    "size_mb": round(stat.st_size / (1024 * 1024), 2),
                    "modified": datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M:%S")
                })
        
        # 检查输出文件
        outputs_dir = experiment_dir / "outputs"
        if outputs_dir.exists():
            for output_file in outputs_dir.iterdir():
                if output_file.is_file():
                    stat = output_file.stat()
                    files_info["outputs"].append({
                        "name": output_file.name,
                        "size_mb": round(stat.st_size / (1024 * 1024), 2),
                        "modified": datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M:%S")
                    })
        
        # 检查分析文件
        analysis_dir = experiment_dir / "analysis"
        if analysis_dir.exists():
            for analysis_file in analysis_dir.iterdir():
                if analysis_file.is_file():
                    stat = analysis_file.stat()
                    files_info["analysis"].append({
                        "name": analysis_file.name,
                        "size_mb": round(stat.st_size / (1024 * 1024), 2),
                        "modified": datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M:%S")
                    })
        
        return files_info
    
    def run_analysis(self, experiment_name: str, task_type: str, analysis_type: str = "full") -> Dict[str, Any]:
        """
        运行实验分析
        
        Args:
            experiment_name: 实验名称
            task_type: 任务类型
            analysis_type: 分析类型 (quick, full, custom)
            
        Returns:
            分析结果
        """
        experiment_dir = self.experiments_dir / task_type / experiment_name
        
        if not experiment_dir.exists():
            return {
                "success": False,
                "error": f"实验目录不存在: {experiment_dir}"
            }
        
        self.logger.info(f"开始分析实验 - {experiment_name} ({analysis_type})")
        
        analysis_result = {
            "experiment_name": experiment_name,
            "task_type": task_type,
            "analysis_type": analysis_type,
            "timestamp": datetime.now().isoformat(),
            "success": True
        }
        
        try:
            # 导入分析工具
            from tools_management import ToolsManager
            tools_manager = ToolsManager(self.workspace_root)
            
            # 查找训练日志
            logs_dir = experiment_dir / "logs"
            log_files = []
            
            if logs_dir.exists():
                log_files = [str(f) for f in logs_dir.glob("*.json")]
            
            if not log_files:
                return {
                    "success": False,
                    "error": "没有找到可分析的日志文件"
                }
            
            # 运行日志分析
            analysis_output_dir = experiment_dir / "analysis" / f"analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            
            if analysis_type == "quick":
                # 快速分析 - 只分析最新的日志文件
                latest_log = max(log_files, key=lambda x: Path(x).stat().st_mtime)
                tools_result = tools_manager.run_analyze_logs(
                    mode="single",
                    log_files=[latest_log],
                    output_dir=str(analysis_output_dir)
                )
            else:
                # 全面分析 - 分析所有日志文件
                tools_result = tools_manager.run_analyze_logs(
                    mode="batch",
                    log_files=log_files,
                    output_dir=str(analysis_output_dir)
                )
            
            analysis_result["tools_result"] = tools_result
            analysis_result["output_directory"] = str(analysis_output_dir)
            analysis_result["analyzed_files"] = log_files
            
            # 生成分析摘要
            if tools_result.get("success", False):
                analysis_result["summary"] = self._generate_analysis_summary(experiment_dir, analysis_output_dir)
            
            self.logger.info(f"实验分析完成 - {experiment_name}")
            return analysis_result
            
        except Exception as e:
            error_msg = f"运行分析失败: {e}"
            self.logger.error(error_msg)
            analysis_result["success"] = False
            analysis_result["error"] = error_msg
            return analysis_result
    
    def _generate_analysis_summary(self, experiment_dir: Path, analysis_output_dir: Path) -> Dict[str, Any]:
        """生成分析摘要"""
        summary = {
            "analysis_completed_at": datetime.now().isoformat(),
            "output_files": [],
            "key_findings": {}
        }
        
        try:
            # 列出生成的分析文件
            if Path(analysis_output_dir).exists():
                for analysis_file in Path(analysis_output_dir).iterdir():
                    if analysis_file.is_file():
                        summary["output_files"].append({
                            "name": analysis_file.name,
                            "size_kb": round(analysis_file.stat().st_size / 1024, 1),
                            "type": "plot" if analysis_file.suffix in [".png", ".jpg", ".svg"] else "data"
                        })
            
            # 提取关键发现（从训练日志）
            logs_dir = experiment_dir / "logs"
            if logs_dir.exists():
                json_logs = list(logs_dir.glob("*.json"))
                if json_logs:
                    latest_log = max(json_logs, key=lambda x: x.stat().st_mtime)
                    summary["key_findings"] = self._extract_key_findings(latest_log)
            
        except Exception as e:
            self.logger.debug(f"生成分析摘要失败: {e}")
        
        return summary
    
    def _extract_key_findings(self, log_file: Path) -> Dict[str, Any]:
        """从日志中提取关键发现"""
        findings = {}
        
        try:
            with open(log_file, 'r', encoding='utf-8') as f:
                log_data = json.load(f)
            
            if isinstance(log_data, list) and log_data:
                # 训练进度
                final_entry = log_data[-1]
                findings["final_epoch"] = final_entry.get("epoch", 0)
                findings["total_steps"] = len(log_data)
                
                # 最终指标
                final_metrics = {}
                for key in ["loss", "accuracy", "val_accuracy"]:
                    if key in final_entry:
                        final_metrics[key] = final_entry[key]
                findings["final_metrics"] = final_metrics
                
                # 最佳性能
                if len(log_data) > 10:
                    best_acc = max((entry.get("accuracy", 0) for entry in log_data), default=0)
                    best_val_acc = max((entry.get("val_accuracy", 0) for entry in log_data), default=0)
                    findings["best_accuracy"] = best_acc
                    findings["best_val_accuracy"] = best_val_acc
                
                # LNN特有信息
                if "lnn_stats" in final_entry:
                    lnn_stats = final_entry["lnn_stats"]
                    findings["lnn_info"] = {
                        "final_neurons": lnn_stats.get("total_neurons", 0),
                        "alive_neurons": lnn_stats.get("alive_neurons", 0),
                        "survival_rate": lnn_stats.get("alive_neurons", 0) / max(lnn_stats.get("total_neurons", 1), 1)
                    }
        
        except Exception as e:
            self.logger.debug(f"提取关键发现失败: {e}")
        
        return findings
    
    def cleanup_experiment(self, experiment_name: str, task_type: str, keep_logs: bool = True) -> bool:
        """
        清理实验文件
        
        Args:
            experiment_name: 实验名称
            task_type: 任务类型
            keep_logs: 是否保留日志文件
            
        Returns:
            清理是否成功
        """
        experiment_dir = self.experiments_dir / task_type / experiment_name
        
        if not experiment_dir.exists():
            self.logger.warning(f"实验目录不存在: {experiment_dir}")
            return False
        
        try:
            self.logger.info(f"开始清理实验 - {experiment_name}")
            
            # 清理临时文件
            temp_patterns = ["*.tmp", "*.temp", "*~", "*.bak"]
            for pattern in temp_patterns:
                for temp_file in experiment_dir.rglob(pattern):
                    temp_file.unlink()
                    self.logger.debug(f"删除临时文件: {temp_file}")
            
            # 清理大型检查点文件（保留最新的几个）
            checkpoints_dir = experiment_dir / "checkpoints"
            if checkpoints_dir.exists():
                ckpt_files = list(checkpoints_dir.glob("*.pth"))
                if len(ckpt_files) > 3:  # 保留最新的3个检查点
                    ckpt_files.sort(key=lambda x: x.stat().st_mtime, reverse=True)
                    for old_ckpt in ckpt_files[3:]:
                        old_ckpt.unlink()
                        self.logger.debug(f"删除旧检查点: {old_ckpt}")
            
            # 可选：删除日志文件
            if not keep_logs:
                logs_dir = experiment_dir / "logs"
                if logs_dir.exists():
                    shutil.rmtree(logs_dir)
                    self.logger.info(f"删除日志目录: {logs_dir}")
            
            self.logger.info(f"实验清理完成 - {experiment_name}")
            return True
            
        except Exception as e:
            self.logger.error(f"清理实验失败: {e}")
            return False
    
    def export_experiment_summary(self, experiment_name: str, task_type: str,
                                 output_path: Optional[str] = None) -> Dict[str, Any]:
        """
        导出实验摘要
        
        Args:
            experiment_name: 实验名称
            task_type: 任务类型
            output_path: 输出路径
            
        Returns:
            导出结果
        """
        experiment_dir = self.experiments_dir / task_type / experiment_name
        
        if not experiment_dir.exists():
            return {
                "success": False,
                "error": f"实验目录不存在: {experiment_dir}"
            }
        
        try:
            # 收集实验信息
            summary_data = {
                "experiment_name": experiment_name,
                "task_type": task_type,
                "exported_at": datetime.now().isoformat(),
                "experiment_directory": str(experiment_dir)
            }
            
            # 添加进度信息
            progress_info = self.monitor_training_progress(experiment_name, task_type)
            summary_data["progress"] = progress_info.get("progress", {})
            summary_data["status"] = progress_info.get("status", "unknown")
            
            # 添加文件信息
            summary_data["files"] = progress_info.get("files", {})
            summary_data["logs"] = progress_info.get("logs", {})
            
            # 设置输出路径
            if output_path is None:
                output_path = experiment_dir / f"experiment_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            
            output_file = Path(output_path)
            output_file.parent.mkdir(parents=True, exist_ok=True)
            
            # 保存摘要
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(summary_data, f, ensure_ascii=False, indent=2)
            
            self.logger.info(f"实验摘要已导出: {output_file}")
            
            return {
                "success": True,
                "output_path": str(output_file),
                "summary_data": summary_data
            }
            
        except Exception as e:
            error_msg = f"导出实验摘要失败: {e}"
            self.logger.error(error_msg)
            return {
                "success": False,
                "error": error_msg
            }
