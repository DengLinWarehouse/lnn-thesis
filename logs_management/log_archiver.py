#!/usr/bin/env python3
"""
日志归档器模块

负责日志文件的归档、压缩和清理操作。
"""

import gzip
import shutil
import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
import logging


class LogArchiver:
    """日志归档器"""
    
    def __init__(self, workspace_root: Path, logger: logging.Logger):
        """
        初始化日志归档器
        
        Args:
            workspace_root: 工作空间根目录
            logger: 日志记录器
        """
        self.workspace_root = workspace_root
        self.logger = logger
        self.archive_dir = workspace_root / "archived_logs"
        self.archive_dir.mkdir(exist_ok=True)
    
    def archive_old_logs(self, days_threshold: int = 30, 
                        compress: bool = True,
                        preserve_recent_count: int = 5) -> Dict[str, Any]:
        """
        归档旧的日志文件
        
        Args:
            days_threshold: 归档阈值（天数）
            compress: 是否压缩归档文件
            preserve_recent_count: 保留最近的文件数量（不归档）
            
        Returns:
            归档操作结果
        """
        self.logger.info(f"开始归档 {days_threshold} 天前的日志文件")
        
        archive_result = {
            "archived_files": [],
            "skipped_files": [],
            "errors": [],
            "total_size_archived": 0,
            "total_size_saved": 0  # 通过压缩节省的空间
        }
        
        cutoff_date = datetime.now() - timedelta(days=days_threshold)
        
        # 搜索需要归档的日志目录
        log_directories = [
            self.workspace_root / "life_NN" / "experiments",
            self.workspace_root / "logs",
            self.workspace_root / "experiments"
        ]
        
        for log_dir in log_directories:
            if log_dir.exists():
                self._archive_directory(
                    log_dir, cutoff_date, compress, 
                    preserve_recent_count, archive_result
                )
        
        self.logger.info(f"归档完成 - 处理了 {len(archive_result['archived_files'])} 个文件")
        return archive_result
    
    def _archive_directory(self, directory: Path, cutoff_date: datetime, 
                          compress: bool, preserve_recent_count: int,
                          result: Dict[str, Any]):
        """归档指定目录中的文件"""
        # 查找日志文件
        log_files = []
        for pattern in ["*.json", "*.jsonl", "*.log"]:
            log_files.extend(directory.rglob(pattern))
        
        # 按修改时间排序，最新的在前
        log_files.sort(key=lambda x: x.stat().st_mtime, reverse=True)
        
        # 保留最近的文件，其余按日期判断是否归档
        files_to_check = log_files[preserve_recent_count:]
        
        for log_file in files_to_check:
            try:
                file_mtime = datetime.fromtimestamp(log_file.stat().st_mtime)
                
                if file_mtime < cutoff_date:
                    # 需要归档
                    archived_file = self._archive_single_file(log_file, compress)
                    if archived_file:
                        original_size = log_file.stat().st_size
                        archived_size = archived_file.stat().st_size
                        
                        result["archived_files"].append({
                            "original_path": str(log_file),
                            "archived_path": str(archived_file),
                            "original_size": original_size,
                            "archived_size": archived_size,
                            "compression_ratio": archived_size / original_size if original_size > 0 else 0
                        })
                        
                        result["total_size_archived"] += original_size
                        result["total_size_saved"] += (original_size - archived_size)
                        
                        # 删除原文件
                        log_file.unlink()
                else:
                    result["skipped_files"].append(str(log_file))
                    
            except Exception as e:
                error_info = f"归档文件失败 {log_file}: {e}"
                self.logger.error(error_info)
                result["errors"].append(error_info)
    
    def _archive_single_file(self, file_path: Path, compress: bool) -> Optional[Path]:
        """归档单个文件"""
        try:
            # 创建归档子目录结构
            relative_path = file_path.relative_to(self.workspace_root)
            archive_subdir = self.archive_dir / relative_path.parent
            archive_subdir.mkdir(parents=True, exist_ok=True)
            
            # 生成归档文件名（加上时间戳）
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            base_name = file_path.stem
            extension = file_path.suffix
            
            if compress:
                archived_name = f"{base_name}_{timestamp}{extension}.gz"
                archived_path = archive_subdir / archived_name
                
                # 压缩归档
                with open(file_path, 'rb') as f_in:
                    with gzip.open(archived_path, 'wb') as f_out:
                        shutil.copyfileobj(f_in, f_out)
            else:
                archived_name = f"{base_name}_{timestamp}{extension}"
                archived_path = archive_subdir / archived_name
                
                # 直接复制
                shutil.copy2(file_path, archived_path)
            
            self.logger.debug(f"文件已归档: {file_path} -> {archived_path}")
            return archived_path
            
        except Exception as e:
            self.logger.error(f"归档文件失败 {file_path}: {e}")
            return None
    
    def cleanup_temp_files(self, experiment_dir: Optional[Path] = None) -> int:
        """
        清理临时文件
        
        Args:
            experiment_dir: 指定清理目录，None则清理所有
            
        Returns:
            清理的文件数量
        """
        self.logger.info("开始清理临时文件")
        
        if experiment_dir:
            cleanup_dirs = [experiment_dir]
        else:
            cleanup_dirs = [
                self.workspace_root / "life_NN" / "experiments",
                self.workspace_root / "logs",
                self.workspace_root / "temp"
            ]
        
        cleaned_count = 0
        
        # 临时文件模式
        temp_patterns = [
            "*.tmp", "*.temp", "*~", "*.bak", 
            "*.swp", ".DS_Store", "Thumbs.db",
            "*.lock", "*.pid"
        ]
        
        for cleanup_dir in cleanup_dirs:
            if cleanup_dir.exists():
                for pattern in temp_patterns:
                    for temp_file in cleanup_dir.rglob(pattern):
                        try:
                            temp_file.unlink()
                            cleaned_count += 1
                            self.logger.debug(f"删除临时文件: {temp_file}")
                        except Exception as e:
                            self.logger.warning(f"删除临时文件失败 {temp_file}: {e}")
        
        self.logger.info(f"清理完成，删除了 {cleaned_count} 个临时文件")
        return cleaned_count
    
    def restore_archived_log(self, archived_path: str, 
                           restore_location: Optional[str] = None) -> Dict[str, Any]:
        """
        恢复归档的日志文件
        
        Args:
            archived_path: 归档文件路径
            restore_location: 恢复位置，None则恢复到原位置
            
        Returns:
            恢复操作结果
        """
        archived_file = Path(archived_path)
        
        if not archived_file.exists():
            return {
                "success": False,
                "error": f"归档文件不存在: {archived_path}"
            }
        
        try:
            if restore_location:
                restore_path = Path(restore_location)
            else:
                # 尝试从路径推断原位置
                relative_path = archived_file.relative_to(self.archive_dir)
                restore_path = self.workspace_root / relative_path.parent
            
            restore_path.mkdir(parents=True, exist_ok=True)
            
            # 生成恢复文件名
            original_name = archived_file.name
            if original_name.endswith('.gz'):
                # 压缩文件，需要解压
                restored_name = original_name[:-3]  # 移除.gz
                restored_file = restore_path / restored_name
                
                with gzip.open(archived_file, 'rb') as f_in:
                    with open(restored_file, 'wb') as f_out:
                        shutil.copyfileobj(f_in, f_out)
            else:
                # 直接复制
                restored_file = restore_path / original_name
                shutil.copy2(archived_file, restored_file)
            
            self.logger.info(f"日志文件已恢复: {archived_file} -> {restored_file}")
            
            return {
                "success": True,
                "restored_path": str(restored_file),
                "original_archived_path": str(archived_file)
            }
            
        except Exception as e:
            error_msg = f"恢复归档文件失败: {e}"
            self.logger.error(error_msg)
            return {
                "success": False,
                "error": error_msg
            }
    
    def list_archived_logs(self, task_type: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        列出归档的日志文件
        
        Args:
            task_type: 任务类型过滤
            
        Returns:
            归档文件信息列表
        """
        archived_files = []
        
        if not self.archive_dir.exists():
            return archived_files
        
        # 搜索归档文件
        for archived_file in self.archive_dir.rglob("*"):
            if archived_file.is_file() and archived_file.suffix in [".json", ".jsonl", ".gz"]:
                file_info = self._extract_archived_file_info(archived_file)
                
                # 任务类型过滤
                if task_type and file_info.get("task_type") != task_type:
                    continue
                
                archived_files.append(file_info)
        
        # 按归档时间排序
        archived_files.sort(key=lambda x: x.get("archived_time", ""), reverse=True)
        
        return archived_files
    
    def _extract_archived_file_info(self, archived_file: Path) -> Dict[str, Any]:
        """提取归档文件信息"""
        stat = archived_file.stat()
        
        file_info = {
            "path": str(archived_file),
            "name": archived_file.name,
            "size_mb": round(stat.st_size / (1024 * 1024), 2),
            "archived_time": datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
            "is_compressed": archived_file.name.endswith('.gz')
        }
        
        # 尝试从文件名提取任务类型
        file_name = archived_file.name.lower()
        if "cifar100" in file_name:
            file_info["task_type"] = "cifar100"
        elif "ptb" in file_name:
            file_info["task_type"] = "ptb"
        elif "credit" in file_name:
            file_info["task_type"] = "creditcardfraud"
        else:
            file_info["task_type"] = "unknown"
        
        return file_info
    
    def get_archive_statistics(self) -> Dict[str, Any]:
        """
        获取归档统计信息
        
        Returns:
            归档统计数据
        """
        if not self.archive_dir.exists():
            return {
                "total_files": 0,
                "total_size_mb": 0,
                "by_task_type": {},
                "by_compression": {"compressed": 0, "uncompressed": 0}
            }
        
        stats = {
            "total_files": 0,
            "total_size_mb": 0,
            "by_task_type": {},
            "by_compression": {"compressed": 0, "uncompressed": 0}
        }
        
        for archived_file in self.archive_dir.rglob("*"):
            if archived_file.is_file():
                stats["total_files"] += 1
                
                file_size = archived_file.stat().st_size / (1024 * 1024)
                stats["total_size_mb"] += file_size
                
                # 按任务类型统计
                file_info = self._extract_archived_file_info(archived_file)
                task_type = file_info["task_type"]
                if task_type not in stats["by_task_type"]:
                    stats["by_task_type"][task_type] = {"count": 0, "size_mb": 0}
                
                stats["by_task_type"][task_type]["count"] += 1
                stats["by_task_type"][task_type]["size_mb"] += file_size
                
                # 按压缩类型统计
                if file_info["is_compressed"]:
                    stats["by_compression"]["compressed"] += 1
                else:
                    stats["by_compression"]["uncompressed"] += 1
        
        stats["total_size_mb"] = round(stats["total_size_mb"], 2)
        
        return stats
