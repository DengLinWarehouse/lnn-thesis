#!/usr/bin/env python3
"""
日志报告器模块

负责生成日志分析报告和统计信息。
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any
import logging


class LogReporter:
    """日志报告器"""
    
    def __init__(self, workspace_root: Path, logger: logging.Logger):
        """
        初始化日志报告器
        
        Args:
            workspace_root: 工作空间根目录
            logger: 日志记录器
        """
        self.workspace_root = workspace_root
        self.logger = logger
    
    def generate_logs_report(self, output_path: Optional[str] = None) -> Dict[str, Any]:
        """
        生成日志系统报告
        
        Args:
            output_path: 报告输出路径
            
        Returns:
            报告数据
        """
        self.logger.info("生成日志系统报告")
        
        # 导入其他模块来获取数据
        from .log_finder import LogFinder
        from .log_parser import LogParser
        from .log_archiver import LogArchiver
        
        finder = LogFinder(self.workspace_root, self.logger)
        parser = LogParser(self.workspace_root, self.logger)
        archiver = LogArchiver(self.workspace_root, self.logger)
        
        report_data = {
            "report_generated_at": datetime.now().isoformat(),
            "workspace_root": str(self.workspace_root),
            "summary": {},
            "active_logs": {},
            "archived_logs": {},
            "quality_analysis": {},
            "recommendations": []
        }
        
        try:
            # 分析活跃日志
            active_logs = finder.find_training_logs(limit=100)
            report_data["active_logs"] = self._analyze_active_logs(active_logs, parser)
            
            # 分析归档日志
            archived_logs = archiver.list_archived_logs()
            archive_stats = archiver.get_archive_statistics()
            report_data["archived_logs"] = {
                "files": archived_logs[:20],  # 只显示前20个
                "statistics": archive_stats
            }
            
            # 生成摘要
            report_data["summary"] = self._generate_summary(
                report_data["active_logs"], 
                report_data["archived_logs"]
            )
            
            # 质量分析
            report_data["quality_analysis"] = self._analyze_log_quality(active_logs, parser)
            
            # 生成建议
            report_data["recommendations"] = self._generate_recommendations(report_data)
            
            # 保存报告
            if output_path:
                self._save_report(report_data, output_path)
            
            self.logger.info("日志系统报告生成完成")
            return report_data
            
        except Exception as e:
            error_msg = f"生成报告失败: {e}"
            self.logger.error(error_msg)
            report_data["error"] = error_msg
            return report_data
    
    def _analyze_active_logs(self, log_files: List[Dict[str, Any]], 
                           parser: 'LogParser') -> Dict[str, Any]:
        """分析活跃日志"""
        analysis = {
            "total_files": len(log_files),
            "by_task_type": {},
            "by_format": {},
            "size_distribution": {},
            "recent_activity": {},
            "sample_metrics": {}
        }
        
        total_size = 0
        task_types = {}
        formats = {}
        
        for log_file in log_files:
            # 按任务类型统计
            task_type = log_file.get("task_type", "unknown")
            if task_type not in task_types:
                task_types[task_type] = {"count": 0, "size_mb": 0}
            task_types[task_type]["count"] += 1
            task_types[task_type]["size_mb"] += log_file.get("size_mb", 0)
            
            # 按格式统计
            format_type = log_file.get("format", "unknown")
            formats[format_type] = formats.get(format_type, 0) + 1
            
            total_size += log_file.get("size_mb", 0)
        
        analysis["by_task_type"] = task_types
        analysis["by_format"] = formats
        analysis["total_size_mb"] = round(total_size, 2)
        
        # 分析最近活动
        if log_files:
            recent_logs = log_files[:5]
            analysis["recent_activity"] = {
                "most_recent": recent_logs[0] if recent_logs else None,
                "recent_count_7days": len([
                    f for f in log_files 
                    if self._is_recent_file(f, days=7)
                ]),
                "recent_count_30days": len([
                    f for f in log_files 
                    if self._is_recent_file(f, days=30)
                ])
            }
            
            # 提取样本指标（从最新的几个日志文件）
            analysis["sample_metrics"] = self._extract_sample_metrics(
                recent_logs[:3], parser
            )
        
        return analysis
    
    def _analyze_log_quality(self, log_files: List[Dict[str, Any]], 
                           parser: 'LogParser') -> Dict[str, Any]:
        """分析日志质量"""
        quality_analysis = {
            "total_analyzed": 0,
            "validation_results": [],
            "common_issues": {},
            "quality_score": 0.0
        }
        
        # 分析前10个最新的日志文件
        sample_files = log_files[:10]
        quality_scores = []
        issue_counts = {}
        
        for log_file in sample_files:
            try:
                log_data = parser.load_training_log(log_file["path"])
                if log_data:
                    validation = parser.validate_log_consistency(log_data)
                    
                    # 计算质量评分
                    score = self._calculate_quality_score(validation)
                    quality_scores.append(score)
                    
                    # 统计问题
                    for warning in validation.get("warnings", []):
                        issue_type = self._categorize_issue(warning)
                        issue_counts[issue_type] = issue_counts.get(issue_type, 0) + 1
                    
                    quality_analysis["validation_results"].append({
                        "file": log_file["name"],
                        "score": score,
                        "warnings_count": len(validation.get("warnings", [])),
                        "errors_count": len(validation.get("errors", []))
                    })
                    
                    quality_analysis["total_analyzed"] += 1
                    
            except Exception as e:
                self.logger.warning(f"分析日志质量失败 {log_file['path']}: {e}")
        
        # 计算总体质量评分
        if quality_scores:
            quality_analysis["quality_score"] = round(
                sum(quality_scores) / len(quality_scores), 2
            )
        
        quality_analysis["common_issues"] = issue_counts
        
        return quality_analysis
    
    def _generate_summary(self, active_logs: Dict[str, Any], 
                         archived_logs: Dict[str, Any]) -> Dict[str, Any]:
        """生成报告摘要"""
        return {
            "total_active_logs": active_logs.get("total_files", 0),
            "total_active_size_mb": active_logs.get("total_size_mb", 0),
            "total_archived_logs": archived_logs.get("statistics", {}).get("total_files", 0),
            "total_archived_size_mb": archived_logs.get("statistics", {}).get("total_size_mb", 0),
            "most_active_task": self._find_most_active_task(active_logs),
            "recent_activity_7days": active_logs.get("recent_activity", {}).get("recent_count_7days", 0),
            "storage_efficiency": self._calculate_storage_efficiency(active_logs, archived_logs)
        }
    
    def _generate_recommendations(self, report_data: Dict[str, Any]) -> List[str]:
        """生成维护建议"""
        recommendations = []
        
        # 基于活跃日志数量的建议
        active_count = report_data["summary"].get("total_active_logs", 0)
        if active_count > 100:
            recommendations.append(
                f"活跃日志文件较多 ({active_count} 个)，建议定期归档旧文件"
            )
        
        # 基于文件大小的建议
        total_size = report_data["summary"].get("total_active_size_mb", 0)
        if total_size > 1000:  # 超过1GB
            recommendations.append(
                f"活跃日志占用空间较大 ({total_size:.1f} MB)，建议启用压缩归档"
            )
        
        # 基于质量分析的建议
        quality_score = report_data.get("quality_analysis", {}).get("quality_score", 100)
        if quality_score < 80:
            recommendations.append(
                f"日志质量评分较低 ({quality_score}/100)，建议检查日志格式一致性"
            )
        
        # 基于归档效率的建议
        archive_stats = report_data.get("archived_logs", {}).get("statistics", {})
        compressed_ratio = 0
        if archive_stats.get("total_files", 0) > 0:
            compressed_count = archive_stats.get("by_compression", {}).get("compressed", 0)
            compressed_ratio = compressed_count / archive_stats["total_files"]
        
        if compressed_ratio < 0.5:
            recommendations.append(
                f"归档文件压缩率较低 ({compressed_ratio:.1%})，建议启用压缩归档以节省空间"
            )
        
        # 基于最近活动的建议
        recent_7days = report_data["summary"].get("recent_activity_7days", 0)
        if recent_7days == 0:
            recommendations.append("最近7天无训练活动，可能需要检查训练流程")
        elif recent_7days > 50:
            recommendations.append("最近训练活动频繁，建议优化日志保存频率")
        
        return recommendations
    
    def _save_report(self, report_data: Dict[str, Any], output_path: str):
        """保存报告到文件"""
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(report_data, f, ensure_ascii=False, indent=2)
        
        self.logger.info(f"报告已保存到: {output_file}")
    
    def _is_recent_file(self, log_file: Dict[str, Any], days: int) -> bool:
        """判断文件是否在指定天数内"""
        try:
            from datetime import timedelta
            file_time = datetime.fromisoformat(
                log_file.get("modified", "1900-01-01 00:00:00").replace(" ", "T")
            )
            cutoff_time = datetime.now() - timedelta(days=days)
            return file_time > cutoff_time
        except:
            return False
    
    def _extract_sample_metrics(self, log_files: List[Dict[str, Any]], 
                              parser: 'LogParser') -> Dict[str, Any]:
        """提取样本指标"""
        sample_metrics = {}
        
        for log_file in log_files:
            try:
                log_data = parser.load_training_log(log_file["path"])
                if log_data:
                    metrics = parser.extract_training_metrics(log_data)
                    task_type = log_file.get("task_type", "unknown")
                    
                    if task_type not in sample_metrics:
                        sample_metrics[task_type] = []
                    
                    sample_metrics[task_type].append({
                        "file": log_file["name"],
                        "metrics": metrics
                    })
                    
            except Exception as e:
                self.logger.debug(f"提取指标失败 {log_file['path']}: {e}")
        
        return sample_metrics
    
    def _calculate_quality_score(self, validation: Dict[str, Any]) -> float:
        """计算日志质量评分"""
        base_score = 100.0
        
        # 扣除警告分数
        warnings_count = len(validation.get("warnings", []))
        score = base_score - (warnings_count * 5)
        
        # 扣除错误分数
        errors_count = len(validation.get("errors", []))
        score = score - (errors_count * 10)
        
        # 确保评分在0-100范围内
        return max(0.0, min(100.0, score))
    
    def _categorize_issue(self, warning: str) -> str:
        """对问题进行分类"""
        if "字段" in warning:
            return "字段问题"
        elif "时间戳" in warning:
            return "时间戳问题"
        elif "epoch" in warning or "step" in warning:
            return "训练进度问题"
        else:
            return "其他问题"
    
    def _find_most_active_task(self, active_logs: Dict[str, Any]) -> str:
        """找到最活跃的任务类型"""
        task_types = active_logs.get("by_task_type", {})
        if not task_types:
            return "unknown"
        
        most_active = max(task_types.keys(), key=lambda x: task_types[x]["count"])
        return most_active
    
    def _calculate_storage_efficiency(self, active_logs: Dict[str, Any], 
                                    archived_logs: Dict[str, Any]) -> float:
        """计算存储效率"""
        active_size = active_logs.get("total_size_mb", 0)
        archived_size = archived_logs.get("statistics", {}).get("total_size_mb", 0)
        
        total_size = active_size + archived_size
        if total_size == 0:
            return 100.0
        
        # 效率 = 归档大小 / 总大小，表示归档比例
        efficiency = (archived_size / total_size) * 100
        return round(efficiency, 1)
