#!/usr/bin/env python3
"""
日志解析器模块

负责读取和解析不同格式的训练日志文件。
"""

import json
import csv
import gzip
from pathlib import Path
from typing import Dict, List, Optional, Any, Union
import logging


class LogParser:
    """日志解析器"""
    
    def __init__(self, workspace_root: Path, logger: logging.Logger):
        """
        初始化日志解析器
        
        Args:
            workspace_root: 工作空间根目录
            logger: 日志记录器
        """
        self.workspace_root = workspace_root
        self.logger = logger
    
    def load_training_log(self, log_file_path: Union[str, Path]) -> Optional[List[Dict[str, Any]]]:
        """
        加载训练日志文件
        
        Args:
            log_file_path: 日志文件路径
            
        Returns:
            日志数据列表，失败时返回None
        """
        file_path = Path(log_file_path)
        
        if not file_path.exists():
            self.logger.error(f"日志文件不存在: {file_path}")
            return None
        
        self.logger.info(f"加载日志文件: {file_path}")
        
        try:
            # 根据文件扩展名选择解析方法
            if file_path.suffix == ".json":
                return self._load_json_log(file_path)
            elif file_path.suffix == ".jsonl":
                return self._load_jsonl_log(file_path)
            elif file_path.suffix == ".csv":
                return self._load_csv_log(file_path)
            elif file_path.suffix == ".gz":
                return self._load_compressed_log(file_path)
            else:
                self.logger.warning(f"不支持的日志文件格式: {file_path.suffix}")
                return None
                
        except Exception as e:
            self.logger.error(f"加载日志文件失败 {file_path}: {e}")
            return None
    
    def _load_json_log(self, file_path: Path) -> Optional[List[Dict[str, Any]]]:
        """加载JSON格式日志"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            if isinstance(data, list):
                self.logger.info(f"成功加载JSON日志，包含 {len(data)} 条记录")
                return data
            elif isinstance(data, dict):
                # 单条记录，转换为列表
                self.logger.info("加载JSON日志，包含 1 条记录")
                return [data]
            else:
                self.logger.error(f"无效的JSON日志格式: {type(data)}")
                return None
                
        except json.JSONDecodeError as e:
            self.logger.error(f"JSON解析错误: {e}")
            return None
    
    def _load_jsonl_log(self, file_path: Path) -> Optional[List[Dict[str, Any]]]:
        """加载JSONL格式日志（每行一个JSON对象）"""
        try:
            data = []
            with open(file_path, 'r', encoding='utf-8') as f:
                for line_no, line in enumerate(f, 1):
                    line = line.strip()
                    if line:
                        try:
                            entry = json.loads(line)
                            data.append(entry)
                        except json.JSONDecodeError as e:
                            self.logger.warning(f"第 {line_no} 行JSON解析错误: {e}")
            
            self.logger.info(f"成功加载JSONL日志，包含 {len(data)} 条记录")
            return data
            
        except Exception as e:
            self.logger.error(f"JSONL加载错误: {e}")
            return None
    
    def _load_csv_log(self, file_path: Path) -> Optional[List[Dict[str, Any]]]:
        """加载CSV格式日志"""
        try:
            data = []
            with open(file_path, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    # 转换数值字段
                    converted_row = self._convert_csv_types(row)
                    data.append(converted_row)
            
            self.logger.info(f"成功加载CSV日志，包含 {len(data)} 条记录")
            return data
            
        except Exception as e:
            self.logger.error(f"CSV加载错误: {e}")
            return None
    
    def _load_compressed_log(self, file_path: Path) -> Optional[List[Dict[str, Any]]]:
        """加载压缩格式日志"""
        try:
            with gzip.open(file_path, 'rt', encoding='utf-8') as f:
                content = f.read()
            
            # 尝试解析为JSON
            try:
                data = json.loads(content)
                if isinstance(data, list):
                    self.logger.info(f"成功加载压缩JSON日志，包含 {len(data)} 条记录")
                    return data
                else:
                    return [data]
            except json.JSONDecodeError:
                # 尝试按行解析JSONL
                lines = content.strip().split('\n')
                data = []
                for line in lines:
                    if line.strip():
                        try:
                            entry = json.loads(line)
                            data.append(entry)
                        except json.JSONDecodeError:
                            continue
                
                if data:
                    self.logger.info(f"成功加载压缩JSONL日志，包含 {len(data)} 条记录")
                    return data
                
            return None
            
        except Exception as e:
            self.logger.error(f"压缩日志加载错误: {e}")
            return None
    
    def _convert_csv_types(self, row: Dict[str, str]) -> Dict[str, Any]:
        """转换CSV行的数据类型"""
        converted = {}
        
        for key, value in row.items():
            if value == '':
                converted[key] = None
            elif value.lower() in ('true', 'false'):
                converted[key] = value.lower() == 'true'
            elif key in ['epoch', 'step']:
                try:
                    converted[key] = int(value)
                except ValueError:
                    converted[key] = value
            elif key in ['loss', 'accuracy', 'val_accuracy', 'learning_rate']:
                try:
                    converted[key] = float(value)
                except ValueError:
                    converted[key] = value
            elif value.startswith('{') or value.startswith('['):
                # 尝试解析JSON字段
                try:
                    converted[key] = json.loads(value)
                except json.JSONDecodeError:
                    converted[key] = value
            else:
                converted[key] = value
        
        return converted
    
    def parse_log_metadata(self, log_data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        解析日志元数据
        
        Args:
            log_data: 日志数据列表
            
        Returns:
            元数据字典
        """
        if not log_data:
            return {}
        
        first_entry = log_data[0]
        last_entry = log_data[-1]
        
        metadata = {
            "total_entries": len(log_data),
            "start_timestamp": first_entry.get("timestamp"),
            "end_timestamp": last_entry.get("timestamp"),
            "fields": list(first_entry.keys()),
            "log_format_version": first_entry.get("log_format_version", "unknown")
        }
        
        # 检查特殊字段
        special_fields = {
            "has_lnn_stats": "lnn_stats" in first_entry,
            "has_accuracy_guidance": "accuracy_guidance_stats" in first_entry,
            "has_layer_dynamics": "layer_dynamics" in first_entry,
            "has_surgery_events": "surgery_events" in first_entry
        }
        metadata.update(special_fields)
        
        # 统计训练进度
        epochs = [entry.get("epoch", 0) for entry in log_data if "epoch" in entry]
        if epochs:
            metadata.update({
                "start_epoch": min(epochs),
                "end_epoch": max(epochs),
                "total_epochs": max(epochs) - min(epochs) + 1
            })
        
        # 统计训练步数
        steps = [entry.get("step", 0) for entry in log_data if "step" in entry]
        if steps:
            metadata.update({
                "start_step": min(steps),
                "end_step": max(steps),
                "total_steps": len(steps)
            })
        
        # 提取实验信息
        if "experiment_name" in first_entry:
            metadata["experiment_name"] = first_entry["experiment_name"]
        
        if "task_type" in first_entry:
            metadata["task_type"] = first_entry["task_type"]
        
        return metadata
    
    def extract_training_metrics(self, log_data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        提取训练指标摘要
        
        Args:
            log_data: 日志数据列表
            
        Returns:
            训练指标摘要
        """
        if not log_data:
            return {}
        
        metrics = {}
        
        # 提取损失值
        losses = [entry.get("loss") for entry in log_data if "loss" in entry and entry["loss"] is not None]
        if losses:
            metrics["loss"] = {
                "initial": losses[0],
                "final": losses[-1],
                "min": min(losses),
                "max": max(losses),
                "avg": sum(losses) / len(losses)
            }
        
        # 提取准确率
        accuracies = [entry.get("accuracy") for entry in log_data if "accuracy" in entry and entry["accuracy"] is not None]
        if accuracies:
            metrics["accuracy"] = {
                "initial": accuracies[0],
                "final": accuracies[-1],
                "min": min(accuracies),
                "max": max(accuracies),
                "avg": sum(accuracies) / len(accuracies)
            }
        
        # 提取验证准确率
        val_accuracies = [entry.get("val_accuracy") for entry in log_data if "val_accuracy" in entry and entry["val_accuracy"] is not None]
        if val_accuracies:
            metrics["val_accuracy"] = {
                "initial": val_accuracies[0],
                "final": val_accuracies[-1],
                "min": min(val_accuracies),
                "max": max(val_accuracies),
                "avg": sum(val_accuracies) / len(val_accuracies)
            }
        
        # 提取LNN特有指标
        if any("lnn_stats" in entry for entry in log_data):
            lnn_metrics = self._extract_lnn_metrics(log_data)
            metrics["lnn_stats"] = lnn_metrics
        
        return metrics
    
    def _extract_lnn_metrics(self, log_data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """提取LNN特有指标"""
        lnn_metrics = {}
        
        # 提取神经元数量变化
        total_neurons = []
        alive_neurons = []
        
        for entry in log_data:
            if "lnn_stats" in entry:
                stats = entry["lnn_stats"]
                if "total_neurons" in stats:
                    total_neurons.append(stats["total_neurons"])
                if "alive_neurons" in stats:
                    alive_neurons.append(stats["alive_neurons"])
        
        if total_neurons:
            lnn_metrics["total_neurons"] = {
                "initial": total_neurons[0],
                "final": total_neurons[-1],
                "min": min(total_neurons),
                "max": max(total_neurons)
            }
        
        if alive_neurons:
            lnn_metrics["alive_neurons"] = {
                "initial": alive_neurons[0],
                "final": alive_neurons[-1],
                "min": min(alive_neurons),
                "max": max(alive_neurons)
            }
        
        # 计算存活率
        if total_neurons and alive_neurons:
            survival_rates = [alive / total if total > 0 else 0 for alive, total in zip(alive_neurons, total_neurons)]
            lnn_metrics["survival_rate"] = {
                "initial": survival_rates[0],
                "final": survival_rates[-1],
                "min": min(survival_rates),
                "max": max(survival_rates),
                "avg": sum(survival_rates) / len(survival_rates)
            }
        
        return lnn_metrics
    
    def validate_log_consistency(self, log_data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        验证日志一致性
        
        Args:
            log_data: 日志数据列表
            
        Returns:
            一致性验证结果
        """
        if not log_data:
            return {"valid": False, "error": "空日志数据"}
        
        validation_result = {
            "valid": True,
            "warnings": [],
            "errors": [],
            "statistics": {}
        }
        
        # 检查字段一致性
        first_fields = set(log_data[0].keys())
        field_consistency = True
        
        for i, entry in enumerate(log_data[1:], 1):
            entry_fields = set(entry.keys())
            if entry_fields != first_fields:
                field_consistency = False
                missing = first_fields - entry_fields
                extra = entry_fields - first_fields
                if missing:
                    validation_result["warnings"].append(f"第 {i} 条记录缺少字段: {missing}")
                if extra:
                    validation_result["warnings"].append(f"第 {i} 条记录额外字段: {extra}")
        
        validation_result["statistics"]["field_consistency"] = field_consistency
        
        # 检查时间戳单调性
        timestamps = [entry.get("timestamp") for entry in log_data if "timestamp" in entry]
        if len(timestamps) > 1:
            timestamp_monotonic = all(
                timestamps[i] <= timestamps[i+1] 
                for i in range(len(timestamps)-1)
            )
            validation_result["statistics"]["timestamp_monotonic"] = timestamp_monotonic
            if not timestamp_monotonic:
                validation_result["warnings"].append("时间戳不是单调递增的")
        
        # 检查epoch和step的逻辑性
        epochs = [entry.get("epoch") for entry in log_data if "epoch" in entry]
        steps = [entry.get("step") for entry in log_data if "step" in entry]
        
        if epochs and len(set(epochs)) > 1:
            epoch_logical = all(
                epochs[i] <= epochs[i+1] 
                for i in range(len(epochs)-1)
            )
            if not epoch_logical:
                validation_result["warnings"].append("epoch序列不合逻辑")
        
        return validation_result
