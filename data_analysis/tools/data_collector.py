"""
训练数据收集器

用于在训练过程中收集LNN相关数据，支持超参数优化和技术改进分析。
"""

import json
import time
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List, Optional


class TrainingDataCollector:
    """训练数据收集器"""
    
    def __init__(self, task_name: str, session_id: Optional[str] = None):
        self.task_name = task_name
        self.session_id = session_id or f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        # 数据保存路径
        self.data_root = Path(f"data_analysis/data/{task_name}")
        self.session_path = self.data_root / "training_sessions" / self.session_id
        self.session_path.mkdir(parents=True, exist_ok=True)
        
        # 数据存储
        self.hyperparameter_config = {}
        self.training_dynamics = {
            "train_accuracy": [],
            "train_loss": [],
            "val_accuracy": [], 
            "val_loss": [],
            "alive_neurons_count": [],
            "dead_neurons_count": [],
            "regenerated_neurons_count": [],
            "network_depth": [],
            "gradient_norm": [],
            "learning_rate_actual": [],
            "training_time_per_epoch": [],
            "memory_usage": [],
            "model_parameters_count": []
        }
        self.lnn_specific_data = {
            "neuron_life_values": {},
            "neuron_importance_scores": {},
            "structure_change_events": [],
            "surgery_operations": []
        }
        
        print(f"✅ 初始化数据收集器: {self.session_id}")
    
    def collect_hyperparameter_config(self, config: Dict[str, Any]):
        """收集超参数配置"""
        self.hyperparameter_config = {
            # 基础训练参数
            "learning_rate": config.get("learning_rate", 0.001),
            "batch_size": config.get("batch_size", 64),
            "epochs": config.get("epochs", 100),
            "optimizer": config.get("optimizer", "Adam"),
            "scheduler": config.get("scheduler", "StepLR"),
            
            # LNN核心参数
            "life_threshold": config.get("life_threshold", 0.1),
            "death_threshold": config.get("death_threshold", 0.05), 
            "regeneration_rate": config.get("regeneration_rate", 0.1),
            "surgery_interval": config.get("surgery_interval", 1000),
            "importance_ema_decay": config.get("importance_ema_decay", 0.99),
            
            # 网络架构参数
            "initial_layers": config.get("initial_layers", [128, 64, 32]),
            "max_depth": config.get("max_depth", 10),
            "max_width": config.get("max_width", 512),
            "activation_function": config.get("activation_function", "ReLU"),
            "dropout_rate": config.get("dropout_rate", 0.1),
            
            # 元数据
            "collection_timestamp": datetime.now().isoformat(),
            "task_name": self.task_name,
            "session_id": self.session_id
        }
        
        # 保存配置
        config_path = self.data_root / "hyperparameter_configs" / f"{self.session_id}_config.json"
        config_path.parent.mkdir(parents=True, exist_ok=True)
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(self.hyperparameter_config, f, indent=2, ensure_ascii=False)
    
    def collect_epoch_data(self, epoch: int, metrics: Dict[str, float], 
                          network_info: Optional[Dict[str, Any]] = None):
        """收集每个epoch的训练数据"""
        # 基础性能指标
        self.training_dynamics["train_accuracy"].append(metrics.get("train_accuracy", 0.0))
        self.training_dynamics["train_loss"].append(metrics.get("train_loss", 0.0))
        self.training_dynamics["val_accuracy"].append(metrics.get("val_accuracy", 0.0))
        self.training_dynamics["val_loss"].append(metrics.get("val_loss", 0.0))
        
        # 训练状态指标
        self.training_dynamics["gradient_norm"].append(metrics.get("gradient_norm", 0.0))
        self.training_dynamics["learning_rate_actual"].append(metrics.get("learning_rate", 0.0))
        self.training_dynamics["training_time_per_epoch"].append(metrics.get("epoch_time", 0.0))
        self.training_dynamics["memory_usage"].append(metrics.get("memory_usage", 0.0))
        
        # LNN网络信息
        if network_info:
            self.training_dynamics["alive_neurons_count"].append(
                network_info.get("alive_neurons", 0)
            )
            self.training_dynamics["network_depth"].append(
                network_info.get("network_depth", 0)
            )
            self.training_dynamics["model_parameters_count"].append(
                network_info.get("parameters_count", 0)
            )
    
    def collect_surgery_data(self, step: int, surgery_info: Dict[str, Any]):
        """收集手术操作数据"""
        surgery_record = {
            "step": step,
            "timestamp": datetime.now().isoformat(),
            "dead_neurons_removed": surgery_info.get("dead_neurons_removed", 0),
            "new_neurons_added": surgery_info.get("new_neurons_added", 0),
            "optimizer_state_migrated": surgery_info.get("optimizer_state_migrated", False),
            "accuracy_before": surgery_info.get("accuracy_before", 0.0),
            "accuracy_after": surgery_info.get("accuracy_after", 0.0),
            "layers_modified": surgery_info.get("layers_modified", [])
        }
        
        self.lnn_specific_data["surgery_operations"].append(surgery_record)
        
        # 更新死亡和再生神经元统计
        self.training_dynamics["dead_neurons_count"].append(
            surgery_info.get("dead_neurons_removed", 0)
        )
        self.training_dynamics["regenerated_neurons_count"].append(
            surgery_info.get("new_neurons_added", 0)
        )
    
    def collect_structure_change_event(self, event_type: str, details: Dict[str, Any]):
        """收集网络结构变化事件"""
        event_record = {
            "timestamp": datetime.now().isoformat(),
            "type": event_type,  # "neuron_death", "neuron_birth", "layer_insertion", "layer_deletion"
            "details": details,
            "impact_on_accuracy": details.get("accuracy_impact", 0.0)
        }
        
        self.lnn_specific_data["structure_change_events"].append(event_record)
    
    def collect_neuron_life_data(self, layer_idx: int, neuron_data: Dict[str, Any]):
        """收集神经元生命数据"""
        if layer_idx not in self.lnn_specific_data["neuron_life_values"]:
            self.lnn_specific_data["neuron_life_values"][layer_idx] = []
        
        life_record = {
            "timestamp": datetime.now().isoformat(),
            "life_values": neuron_data.get("life_values", []),
            "importance_scores": neuron_data.get("importance_scores", []),
            "survival_times": neuron_data.get("survival_times", [])
        }
        
        self.lnn_specific_data["neuron_life_values"][layer_idx].append(life_record)
    
    def save_training_session(self):
        """保存完整的训练会话数据"""
        # 保存训练动态数据
        dynamics_path = self.session_path / "training_dynamics.json"
        with open(dynamics_path, 'w', encoding='utf-8') as f:
            json.dump(self.training_dynamics, f, indent=2, ensure_ascii=False)
        
        # 保存LNN特有数据
        lnn_data_path = self.session_path / "lnn_specific_data.json" 
        with open(lnn_data_path, 'w', encoding='utf-8') as f:
            json.dump(self.lnn_specific_data, f, indent=2, ensure_ascii=False)
        
        # 保存会话元数据
        metadata = {
            "session_id": self.session_id,
            "task_name": self.task_name,
            "start_time": self.hyperparameter_config.get("collection_timestamp"),
            "end_time": datetime.now().isoformat(),
            "total_epochs": len(self.training_dynamics["train_accuracy"]),
            "total_surgeries": len(self.lnn_specific_data["surgery_operations"]),
            "final_accuracy": self.training_dynamics["val_accuracy"][-1] if self.training_dynamics["val_accuracy"] else 0.0,
            "data_files": {
                "hyperparameter_config": f"hyperparameter_configs/{self.session_id}_config.json",
                "training_dynamics": f"training_sessions/{self.session_id}/training_dynamics.json",
                "lnn_specific_data": f"training_sessions/{self.session_id}/lnn_specific_data.json"
            }
        }
        
        metadata_path = self.session_path / "session_metadata.json"
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
        
        print(f"✅ 保存训练会话数据: {self.session_path}")
        return str(self.session_path)


# 使用示例
if __name__ == "__main__":
    # 创建数据收集器
    collector = TrainingDataCollector("cifar100")
    
    # 收集超参数配置
    config = {
        "learning_rate": 0.001,
        "batch_size": 64,
        "life_threshold": 0.1,
        "death_threshold": 0.05
    }
    collector.collect_hyperparameter_config(config)
    
    # 模拟训练过程数据收集
    for epoch in range(5):
        metrics = {
            "train_accuracy": 0.1 + epoch * 0.1,
            "train_loss": 2.0 - epoch * 0.2,
            "val_accuracy": 0.08 + epoch * 0.08,
            "val_loss": 2.2 - epoch * 0.18
        }
        network_info = {
            "alive_neurons": 256 - epoch * 5,
            "network_depth": 3 + (epoch // 2),
            "parameters_count": 125000 + epoch * 1000
        }
        collector.collect_epoch_data(epoch, metrics, network_info)
    
    # 保存会话数据
    collector.save_training_session()
