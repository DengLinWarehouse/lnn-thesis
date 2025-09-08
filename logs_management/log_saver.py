#!/usr/bin/env python3
"""
日志保存器模块

负责保存训练日志和创建实验日志结构。
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any, Union
import logging


class LogSaver:
    """日志保存器"""
    
    # 日志格式版本
    LOG_FORMAT_VERSION = "v2.0"
    
    def __init__(self, workspace_root: Path, logger: logging.Logger):
        """
        初始化日志保存器
        
        Args:
            workspace_root: 工作空间根目录
            logger: 日志记录器
        """
        self.workspace_root = workspace_root
        self.logger = logger
    
    def create_experiment_log_structure(self, task_type: str, experiment_name: str) -> Dict[str, Path]:
        """
        创建实验日志目录结构
        
        Args:
            task_type: 任务类型
            experiment_name: 实验名称
            
        Returns:
            创建的目录路径字典
        """
        self.logger.info(f"创建实验日志结构 - 任务: {task_type}, 实验: {experiment_name}")
        
        # 创建基础目录结构
        base_dir = self.workspace_root / "life_NN" / "experiments" / task_type
        experiment_dir = base_dir / experiment_name
        
        # 创建子目录
        subdirs = {
            "base": experiment_dir,
            "logs": experiment_dir / "logs",
            "checkpoints": experiment_dir / "checkpoints",
            "analysis": experiment_dir / "analysis",
            "configs": experiment_dir / "configs",
            "plots": experiment_dir / "plots"
        }
        
        # 创建目录
        for name, path in subdirs.items():
            path.mkdir(parents=True, exist_ok=True)
            self.logger.debug(f"创建目录: {path}")
        
        # 创建日志配置文件
        self._create_log_config(subdirs["logs"])
        
        # 创建实验元数据文件
        self._create_experiment_metadata(
            experiment_dir, task_type, experiment_name
        )
        
        self.logger.info(f"实验目录结构创建完成: {experiment_dir}")
        return subdirs
    
    def _create_log_config(self, logs_dir: Path):
        """创建日志配置文件"""
        log_config = {
            "log_format_version": self.LOG_FORMAT_VERSION,
            "created_at": datetime.now().isoformat(),
            "log_files": {
                "training_log": "training_log.json",
                "error_log": "error.log",
                "debug_log": "debug.log"
            },
            "log_settings": {
                "save_frequency": "every_epoch",
                "max_entries_per_file": 10000,
                "auto_archive_days": 30
            }
        }
        
        config_file = logs_dir / "log_config.json"
        with open(config_file, 'w', encoding='utf-8') as f:
            json.dump(log_config, f, ensure_ascii=False, indent=2)
    
    def _create_experiment_metadata(self, experiment_dir: Path, 
                                   task_type: str, experiment_name: str):
        """创建实验元数据文件"""
        metadata = {
            "experiment_name": experiment_name,
            "task_type": task_type,
            "created_at": datetime.now().isoformat(),
            "log_format_version": self.LOG_FORMAT_VERSION,
            "status": "initialized",
            "directories": {
                "base": str(experiment_dir),
                "logs": str(experiment_dir / "logs"),
                "checkpoints": str(experiment_dir / "checkpoints"),
                "analysis": str(experiment_dir / "analysis"),
                "configs": str(experiment_dir / "configs"),
                "plots": str(experiment_dir / "plots")
            }
        }
        
        metadata_file = experiment_dir / "experiment_metadata.json"
        with open(metadata_file, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)
    
    def save_training_log(self, log_data: List[Dict[str, Any]], 
                         output_path: Union[str, Path],
                         format_type: str = "json",
                         append_mode: bool = False) -> bool:
        """
        保存训练日志
        
        Args:
            log_data: 日志数据列表
            output_path: 输出文件路径
            format_type: 保存格式 (json, jsonl)
            append_mode: 是否追加模式
            
        Returns:
            保存是否成功
        """
        output_file = Path(output_path)
        
        try:
            # 确保目录存在
            output_file.parent.mkdir(parents=True, exist_ok=True)
            
            if format_type == "json":
                self._save_json_log(log_data, output_file, append_mode)
            elif format_type == "jsonl":
                self._save_jsonl_log(log_data, output_file, append_mode)
            else:
                raise ValueError(f"不支持的保存格式: {format_type}")
            
            self.logger.info(f"日志保存成功: {output_file} ({len(log_data)} 条记录)")
            return True
            
        except Exception as e:
            self.logger.error(f"保存日志失败 {output_file}: {e}")
            return False
    
    def _save_json_log(self, log_data: List[Dict[str, Any]], 
                      output_file: Path, append_mode: bool):
        """保存JSON格式日志"""
        if append_mode and output_file.exists():
            # 追加模式：读取现有数据并合并
            try:
                with open(output_file, 'r', encoding='utf-8') as f:
                    existing_data = json.load(f)
                
                if isinstance(existing_data, list):
                    combined_data = existing_data + log_data
                else:
                    combined_data = [existing_data] + log_data
            except (json.JSONDecodeError, FileNotFoundError):
                combined_data = log_data
        else:
            combined_data = log_data
        
        # 添加元数据
        if combined_data:
            for entry in combined_data:
                if "log_format_version" not in entry:
                    entry["log_format_version"] = self.LOG_FORMAT_VERSION
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(combined_data, f, ensure_ascii=False, indent=2)
    
    def _save_jsonl_log(self, log_data: List[Dict[str, Any]], 
                       output_file: Path, append_mode: bool):
        """保存JSONL格式日志"""
        mode = 'a' if append_mode else 'w'
        
        with open(output_file, mode, encoding='utf-8') as f:
            for entry in log_data:
                # 添加元数据
                if "log_format_version" not in entry:
                    entry["log_format_version"] = self.LOG_FORMAT_VERSION
                
                json.dump(entry, f, ensure_ascii=False)
                f.write('\n')
    
    def create_training_log_entry(self, epoch: int, step: int, 
                                 metrics: Dict[str, Any],
                                 extra_data: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        创建标准的训练日志条目
        
        Args:
            epoch: 训练轮次
            step: 训练步数
            metrics: 训练指标
            extra_data: 额外数据
            
        Returns:
            格式化的日志条目
        """
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "log_format_version": self.LOG_FORMAT_VERSION,
            "epoch": epoch,
            "step": step,
            **metrics
        }
        
        if extra_data:
            log_entry.update(extra_data)
        
        return log_entry
    
    def save_experiment_summary(self, experiment_dir: Path,
                               training_summary: Dict[str, Any]) -> bool:
        """
        保存实验摘要
        
        Args:
            experiment_dir: 实验目录
            training_summary: 训练摘要数据
            
        Returns:
            保存是否成功
        """
        try:
            summary_data = {
                "summary_created_at": datetime.now().isoformat(),
                "log_format_version": self.LOG_FORMAT_VERSION,
                **training_summary
            }
            
            summary_file = experiment_dir / "training_summary.json"
            with open(summary_file, 'w', encoding='utf-8') as f:
                json.dump(summary_data, f, ensure_ascii=False, indent=2)
            
            self.logger.info(f"实验摘要保存成功: {summary_file}")
            return True
            
        except Exception as e:
            self.logger.error(f"保存实验摘要失败: {e}")
            return False
    
    def backup_experiment_logs(self, experiment_dir: Path,
                             backup_dir: Optional[Path] = None) -> Dict[str, Any]:
        """
        备份实验日志
        
        Args:
            experiment_dir: 实验目录
            backup_dir: 备份目录，None则使用默认位置
            
        Returns:
            备份操作结果
        """
        if backup_dir is None:
            backup_dir = self.workspace_root / "backup" / "experiments"
        
        backup_dir.mkdir(parents=True, exist_ok=True)
        
        try:
            # 创建带时间戳的备份目录
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            experiment_name = experiment_dir.name
            backup_experiment_dir = backup_dir / f"{experiment_name}_{timestamp}"
            
            # 复制整个实验目录
            import shutil
            shutil.copytree(experiment_dir, backup_experiment_dir)
            
            backup_result = {
                "success": True,
                "backup_path": str(backup_experiment_dir),
                "original_path": str(experiment_dir),
                "backup_time": datetime.now().isoformat()
            }
            
            self.logger.info(f"实验备份成功: {experiment_dir} -> {backup_experiment_dir}")
            return backup_result
            
        except Exception as e:
            error_msg = f"备份实验失败: {e}"
            self.logger.error(error_msg)
            return {
                "success": False,
                "error": error_msg,
                "original_path": str(experiment_dir)
            }
