"""
增强训练数据收集器
支持训练中断时的自动数据保存
"""

import json
import time
import signal
import atexit
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List, Optional
import threading
import warnings


class EnhancedTrainingDataCollector:
    """增强训练数据收集器 - 支持中断保存"""
    
    def __init__(self, task_name: str, session_id: Optional[str] = None, 
                 auto_save_interval: int = 5, enable_interrupt_save: bool = True):
        self.task_name = task_name
        self.session_id = session_id or f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.auto_save_interval = auto_save_interval  # 每N个epoch自动保存一次
        self.enable_interrupt_save = enable_interrupt_save
        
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
        
        # 会话元数据
        self.session_metadata = {
            "session_id": self.session_id,
            "task_name": self.task_name,
            "start_time": datetime.now().isoformat(),
            "end_time": None,
            "total_epochs": 0,
            "total_surgeries": 0,
            "final_accuracy": 0.0,
            "training_completed": False,
            "data_files": {}
        }
        
        # 状态标记
        self._data_saved = False
        self._save_lock = threading.Lock()
        
        # 注册中断信号处理器
        if self.enable_interrupt_save:
            self._register_interrupt_handlers()
        
        print(f"✅ 初始化增强数据收集器: {self.session_id}")
        print(f"📁 数据保存路径: {self.session_path}")
    
    def _register_interrupt_handlers(self):
        """注册中断信号处理器"""
        try:
            # 注册常见的中断信号
            signal.signal(signal.SIGINT, self._handle_interrupt)   # Ctrl+C
            signal.signal(signal.SIGTERM, self._handle_interrupt)  # 终止信号
            
            # 注册程序退出时的清理函数
            atexit.register(self._emergency_save)
            
            print("🛡️ 中断保护已启用")
        except (AttributeError, OSError) as e:
            # 在某些平台上可能不支持某些信号
            print(f"⚠️ 部分中断信号注册失败: {e}")
    
    def _handle_interrupt(self, signum, frame):
        """处理中断信号"""
        print(f"\n🚨 检测到中断信号 {signum}")
        print("💾 正在紧急保存训练数据...")
        self._emergency_save()
        print("✅ 数据已保存，程序即将退出")
        exit(0)
    
    def _emergency_save(self):
        """紧急保存数据"""
        with self._save_lock:
            if self._data_saved:
                return
            
            try:
                self.session_metadata["end_time"] = datetime.now().isoformat()
                self.session_metadata["training_completed"] = False  # 标记为不完整
                self.session_metadata["total_epochs"] = len(self.training_dynamics.get("train_accuracy", []))
                
                # 保存所有数据
                self._save_all_data()
                self._data_saved = True
                print(f"🚨 紧急保存完成: {self.session_path}")
                
            except Exception as e:
                print(f"❌ 紧急保存失败: {e}")
    
    def collect_hyperparameter_config(self, config: Dict[str, Any]):
        """收集超参数配置"""
        self.hyperparameter_config = {
            "learning_rate": config.get("training", {}).get("lr", config.get("lr", 0.001)),
            "batch_size": config.get("training", {}).get("batch_size", config.get("batch_size", 32)),
            "epochs": config.get("training", {}).get("epochs", config.get("epochs", 100)),
            "optimizer": "Adam",  # 假设使用Adam
            "scheduler": "CosineAnnealingLR",
            "life_threshold": config.get("lnn", {}).get("life_threshold", 0.1),
            "death_threshold": config.get("lnn", {}).get("death_threshold", 0.05),
            "regeneration_rate": config.get("lnn", {}).get("regeneration_rate", 0.1),
            "surgery_interval": config.get("lnn", {}).get("surgery_interval", 100),
            "importance_ema_decay": config.get("lnn", {}).get("importance_ema_decay", 0.99),
            "initial_layers": config.get("model", {}).get("head", {}).get("layers", [512, 256, 128, 100]),
            "max_depth": config.get("lnn", {}).get("max_depth", 10),
            "max_width": config.get("lnn", {}).get("max_width", 512),
            "activation_function": "ReLU",
            "dropout_rate": config.get("model", {}).get("dropout", 0.1),
            "collection_timestamp": datetime.now().isoformat(),
            "task_name": self.task_name,
            "session_id": self.session_id
        }
        
        # 立即保存配置
        self._save_hyperparameter_config()
        print("📋 超参数配置已收集并保存")
    
    def collect_epoch_data(self, epoch: int, metrics: Dict[str, float], 
                          network_info: Dict[str, Any] = None):
        """收集每个epoch的训练数据"""
        # 收集基础训练指标
        self.training_dynamics["train_accuracy"].append(metrics.get("train_accuracy", 0.0))
        self.training_dynamics["train_loss"].append(metrics.get("train_loss", 0.0))
        self.training_dynamics["val_accuracy"].append(metrics.get("val_accuracy", 0.0))
        self.training_dynamics["val_loss"].append(metrics.get("val_loss", 0.0))
        
        # 收集网络信息
        if network_info:
            self.training_dynamics["alive_neurons_count"].append(network_info.get("alive_neurons", 0))
            self.training_dynamics["network_depth"].append(network_info.get("network_depth", 0))
            self.training_dynamics["model_parameters_count"].append(network_info.get("parameters_count", 0))
        
        # 收集其他指标
        self.training_dynamics["learning_rate_actual"].append(metrics.get("learning_rate", 0.001))
        self.training_dynamics["training_time_per_epoch"].append(metrics.get("epoch_time", 0.0))
        self.training_dynamics["memory_usage"].append(metrics.get("memory_usage", 0.0))
        self.training_dynamics["gradient_norm"].append(metrics.get("gradient_norm", 0.0))
        
        # 更新会话元数据
        self.session_metadata["total_epochs"] = epoch
        self.session_metadata["final_accuracy"] = metrics.get("val_accuracy", 0.0)
        
        # 定期自动保存
        if epoch % self.auto_save_interval == 0:
            self._auto_save(epoch)
    
    def collect_surgery_data(self, step: int, surgery_info: Dict[str, Any]):
        """收集手术操作数据"""
        surgery_record = {
            "step": step,
            "timestamp": datetime.now().isoformat(),
            "dead_neurons": surgery_info.get("dead_neurons", {}),
            "regenerated_neurons": surgery_info.get("regenerated_neurons", {}),
            "total_dead": surgery_info.get("total_dead", 0),
            "total_regenerated": surgery_info.get("total_regenerated", 0)
        }
        
        self.lnn_specific_data["surgery_operations"].append(surgery_record)
        self.session_metadata["total_surgeries"] += 1
    
    def collect_network_evolution_data(self, step: int, evolution_info: Dict[str, Any]):
        """收集网络演化数据"""
        evolution_record = {
            "step": step,
            "timestamp": datetime.now().isoformat(),
            "layer_changes": evolution_info.get("layer_changes", []),
            "depth_changes": evolution_info.get("depth_changes", 0),
            "width_changes": evolution_info.get("width_changes", 0)
        }
        
        self.lnn_specific_data["structure_change_events"].append(evolution_record)
    
    def collect_neuron_life_data(self, step: int, life_data: Dict[str, Any]):
        """收集神经元生命值数据"""
        life_record = {
            "step": step,
            "timestamp": datetime.now().isoformat(),
            "layer_life_stats": life_data.get("layer_life_stats", {}),
            "importance_stats": life_data.get("importance_stats", {})
        }
        
        # 存储到历史记录中
        step_key = str(step)
        self.lnn_specific_data["neuron_life_values"][step_key] = life_record["layer_life_stats"]
        self.lnn_specific_data["neuron_importance_scores"][step_key] = life_record["importance_stats"]
    
    def _auto_save(self, epoch: int):
        """自动保存数据"""
        try:
            with self._save_lock:
                self._save_all_data()
            print(f"💾 自动保存完成 (Epoch {epoch})")
        except Exception as e:
            print(f"⚠️ 自动保存失败: {e}")
    
    def _save_all_data(self):
        """保存所有收集的数据"""
        # 保存超参数配置
        self._save_hyperparameter_config()
        
        # 保存训练动态数据
        training_file = self.session_path / "training_dynamics.json"
        with open(training_file, 'w', encoding='utf-8') as f:
            json.dump(self.training_dynamics, f, indent=2, ensure_ascii=False)
        
        # 保存LNN特有数据
        lnn_file = self.session_path / "lnn_specific_data.json"
        with open(lnn_file, 'w', encoding='utf-8') as f:
            json.dump(self.lnn_specific_data, f, indent=2, ensure_ascii=False)
        
        # 保存会话元数据
        metadata_file = self.session_path / "session_metadata.json"
        self.session_metadata["data_files"] = {
            "hyperparameter_config": f"hyperparameter_configs/{self.session_id}_config.json",
            "training_dynamics": f"training_sessions/{self.session_id}/training_dynamics.json",
            "lnn_specific_data": f"training_sessions/{self.session_id}/lnn_specific_data.json"
        }
        
        with open(metadata_file, 'w', encoding='utf-8') as f:
            json.dump(self.session_metadata, f, indent=2, ensure_ascii=False)
    
    def _save_hyperparameter_config(self):
        """保存超参数配置"""
        if not self.hyperparameter_config:
            return
            
        config_dir = self.data_root / "hyperparameter_configs"
        config_dir.mkdir(parents=True, exist_ok=True)
        
        config_file = config_dir / f"{self.session_id}_config.json"
        with open(config_file, 'w', encoding='utf-8') as f:
            json.dump(self.hyperparameter_config, f, indent=2, ensure_ascii=False)
    
    def save_training_session(self, completed: bool = True):
        """保存训练会话（手动调用）"""
        with self._save_lock:
            if self._data_saved:
                return self.session_path
            
            self.session_metadata["end_time"] = datetime.now().isoformat()
            self.session_metadata["training_completed"] = completed
            
            self._save_all_data()
            self._data_saved = True
            
            print(f"📊 训练会话已保存: {self.session_path}")
            return self.session_path
    
    def get_session_summary(self) -> Dict[str, Any]:
        """获取会话摘要"""
        return {
            "session_id": self.session_id,
            "task_name": self.task_name,
            "total_epochs": self.session_metadata["total_epochs"],
            "total_surgeries": self.session_metadata["total_surgeries"],
            "final_accuracy": self.session_metadata["final_accuracy"],
            "training_completed": self.session_metadata.get("training_completed", False),
            "data_path": str(self.session_path)
        }
