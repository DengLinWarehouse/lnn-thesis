"""
统一训练数据收集器

整合TrainingDataCollector和EnhancedTrainingDataCollector的功能，
通过配置参数控制高级功能的启用，简化数据收集器的使用。

作者: DengLinWarehouse
版本: v1.0 - 收集器统一版
日期: 2025年9月19日
"""

import json
import time
import signal
import atexit
import threading
import warnings
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List, Optional


class UnifiedTrainingDataCollector:
    """统一训练数据收集器"""
    
    def __init__(self, 
                 task_name: str, 
                 session_id: Optional[str] = None,
                 # 增强功能配置
                 enhanced_mode: bool = True,              # 启用增强功能
                 interrupt_protection: bool = True,       # 启用中断保护
                 auto_save_interval: int = 5,             # 自动保存间隔
                 compression_enabled: bool = False,       # 启用数据压缩
                 backup_enabled: bool = True,             # 启用备份
                 # 数据收集配置
                 collect_detailed_lnn: bool = True,       # 收集详细LNN数据
                 collect_network_metrics: bool = True,    # 收集网络指标
                 collect_system_metrics: bool = False     # 收集系统指标
                 ):
        """
        初始化统一数据收集器
        
        Args:
            task_name: 任务名称
            session_id: 会话ID，默认自动生成
            enhanced_mode: 是否启用增强功能
            interrupt_protection: 是否启用中断保护
            auto_save_interval: 自动保存间隔（epoch数）
            compression_enabled: 是否启用数据压缩
            backup_enabled: 是否启用数据备份
            collect_detailed_lnn: 是否收集详细LNN数据
            collect_network_metrics: 是否收集网络指标
            collect_system_metrics: 是否收集系统指标
        """
        self.task_name = task_name
        self.session_id = session_id or f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        # 功能配置
        self.enhanced_mode = enhanced_mode
        self.interrupt_protection = interrupt_protection and enhanced_mode
        self.auto_save_interval = auto_save_interval if enhanced_mode else 0
        self.compression_enabled = compression_enabled
        self.backup_enabled = backup_enabled
        self.collect_detailed_lnn = collect_detailed_lnn
        self.collect_network_metrics = collect_network_metrics
        self.collect_system_metrics = collect_system_metrics
        
        # 数据保存路径
        self.data_root = Path(f"data_analysis/data/{task_name}")
        self.session_path = self.data_root / "training_sessions" / self.session_id
        self.session_path.mkdir(parents=True, exist_ok=True)
        
        # 数据存储结构
        self._initialize_data_structures()
        
        # 设置中断保护
        if self.interrupt_protection:
            self._setup_interrupt_protection()
        
        print(f"✅ 统一数据收集器初始化: {self.session_id}")
        if enhanced_mode:
            print(f"  🔧 增强模式: 中断保护={interrupt_protection}, 自动保存间隔={auto_save_interval}")
    
    def _initialize_data_structures(self):
        """初始化数据存储结构"""
        # 基础数据结构
        self.hyperparameter_config = {}
        self.training_dynamics = {
            "train_accuracy": [],
            "train_loss": [],
            "val_accuracy": [], 
            "val_loss": [],
            "learning_rate_actual": [],
            "training_time_per_epoch": [],
            "gradient_norm": []
        }
        
        # 网络指标（可选）
        if self.collect_network_metrics:
            self.training_dynamics.update({
                "alive_neurons_count": [],
                "dead_neurons_count": [],
                "regenerated_neurons_count": [],
                "network_depth": [],
                "model_parameters_count": [],
                "memory_usage": []
            })
        
        # 系统指标（可选）
        if self.collect_system_metrics:
            self.training_dynamics.update({
                "cpu_usage": [],
                "gpu_memory_usage": [],
                "disk_io": [],
                "network_io": []
            })
        
        # LNN特有数据（可选）
        if self.collect_detailed_lnn:
            self.lnn_specific_data = {
                "neuron_life_values": {},
                "neuron_importance_scores": {},
                "structure_change_events": [],
                "surgery_operations": [],
                "layer_dynamics": {},
                "accuracy_guidance_stats": {}
            }
        else:
            self.lnn_specific_data = {}
        
        # 增强模式的会话元数据
        if self.enhanced_mode:
            self.session_metadata = {
                "task_name": self.task_name,
                "session_id": self.session_id,
                "start_time": datetime.now().isoformat(),
                "total_epochs": 0,
                "final_accuracy": 0.0,
                "configuration_mode": "enhanced" if self.enhanced_mode else "basic",
                "data_collection_features": {
                    "interrupt_protection": self.interrupt_protection,
                    "auto_save_interval": self.auto_save_interval,
                    "detailed_lnn_data": self.collect_detailed_lnn,
                    "network_metrics": self.collect_network_metrics,
                    "system_metrics": self.collect_system_metrics
                }
            }
        
        # 运行时状态
        self.data_lock = threading.Lock() if self.enhanced_mode else None
        self.last_save_time = time.time()
    
    def _setup_interrupt_protection(self):
        """设置中断保护机制"""
        def signal_handler(signum, frame):
            print(f"\n🛡️ 接收到中断信号 {signum}，正在保存数据...")
            self._emergency_save()
            print("💾 数据已安全保存，程序退出")
            exit(0)
        
        def atexit_handler():
            print("🔚 程序正常退出，保存最终数据...")
            self.save_training_session()
        
        # 注册信号处理器
        signal.signal(signal.SIGINT, signal_handler)   # Ctrl+C
        signal.signal(signal.SIGTERM, signal_handler)  # 终止信号
        
        # 注册退出处理器
        atexit.register(atexit_handler)
        
        print("🛡️ 中断保护已启用")
    
    def collect_hyperparameter_config(self, config: Dict[str, Any]):
        """收集超参数配置"""
        self.hyperparameter_config = config.copy()
        
        # 保存到文件
        config_path = self.session_path / "session_metadata.json"
        if self.enhanced_mode:
            self.session_metadata["hyperparameter_config"] = config
            with open(config_path, 'w', encoding='utf-8') as f:
                json.dump(self.session_metadata, f, indent=2, ensure_ascii=False)
        
        # 同时保存独立的配置文件（兼容性）
        hyperparameter_configs_dir = self.data_root / "hyperparameter_configs"
        hyperparameter_configs_dir.mkdir(exist_ok=True)
        
        config_file = hyperparameter_configs_dir / f"{self.session_id}_config.json"
        with open(config_file, 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=2, ensure_ascii=False)
        
        print("📋 超参数配置已收集并保存")
    
    def collect_epoch_data(self, epoch: int, metrics: Dict[str, float], 
                          network_info: Optional[Dict[str, Any]] = None):
        """收集每个epoch的训练数据"""
        if self.data_lock:
            with self.data_lock:
                self._collect_epoch_data_internal(epoch, metrics, network_info)
        else:
            self._collect_epoch_data_internal(epoch, metrics, network_info)
        
        # 自动保存检查
        if self.enhanced_mode and self.auto_save_interval > 0:
            if epoch % self.auto_save_interval == 0:
                self._auto_save(epoch)
    
    def _collect_epoch_data_internal(self, epoch: int, metrics: Dict[str, float], 
                                   network_info: Optional[Dict[str, Any]]):
        """内部的epoch数据收集逻辑"""
        # 基础训练指标
        self.training_dynamics["train_accuracy"].append(metrics.get("train_accuracy", 0.0))
        self.training_dynamics["train_loss"].append(metrics.get("train_loss", 0.0))
        self.training_dynamics["val_accuracy"].append(metrics.get("val_accuracy", 0.0))
        self.training_dynamics["val_loss"].append(metrics.get("val_loss", 0.0))
        self.training_dynamics["learning_rate_actual"].append(metrics.get("learning_rate", 0.0))
        self.training_dynamics["training_time_per_epoch"].append(metrics.get("epoch_time", 0.0))
        self.training_dynamics["gradient_norm"].append(metrics.get("gradient_norm", 0.0))
        
        # 网络指标（可选）
        if self.collect_network_metrics and network_info:
            self.training_dynamics["alive_neurons_count"].append(
                network_info.get("alive_neurons", 0)
            )
            self.training_dynamics["network_depth"].append(
                network_info.get("network_depth", 0)
            )
            self.training_dynamics["model_parameters_count"].append(
                network_info.get("parameters_count", 0)
            )
            self.training_dynamics["memory_usage"].append(
                metrics.get("memory_usage", 0.0)
            )
        
        # 系统指标（可选）
        if self.collect_system_metrics:
            self.training_dynamics["cpu_usage"].append(metrics.get("cpu_usage", 0.0))
            self.training_dynamics["gpu_memory_usage"].append(metrics.get("gpu_memory", 0.0))
        
        # 更新会话元数据
        if self.enhanced_mode:
            self.session_metadata["total_epochs"] = epoch
            self.session_metadata["final_accuracy"] = metrics.get("val_accuracy", 0.0)
    
    def collect_surgery_data(self, step: int, surgery_info: Dict[str, Any]):
        """收集LNN手术数据"""
        if not self.collect_detailed_lnn:
            return
        
        surgery_event = {
            "step": step,
            "timestamp": datetime.now().isoformat(),
            "operation_type": surgery_info.get("operation", "unknown"),
            "affected_layers": surgery_info.get("layers", []),
            "neurons_killed": surgery_info.get("killed", 0),
            "neurons_regenerated": surgery_info.get("regenerated", 0),
            "performance_impact": surgery_info.get("performance_change", 0.0)
        }
        
        self.lnn_specific_data["surgery_operations"].append(surgery_event)
    
    def collect_layer_dynamics_data(self, step: int, layer_dynamics: Dict[str, Any]):
        """收集层级动态变化数据"""
        if not self.collect_detailed_lnn:
            return
        
        self.lnn_specific_data["layer_dynamics"][step] = {
            "timestamp": datetime.now().isoformat(),
            "network_depth": layer_dynamics.get("network_depth", 0),
            "layer_changes": layer_dynamics.get("changes", []),
            "safety_status": layer_dynamics.get("safety_status", "normal")
        }
    
    def _auto_save(self, epoch: int):
        """自动保存（增强模式）"""
        if not self.enhanced_mode:
            return
        
        try:
            # 保存训练动态数据
            dynamics_path = self.session_path / "training_dynamics.json"
            with open(dynamics_path, 'w', encoding='utf-8') as f:
                json.dump(self.training_dynamics, f, indent=2, ensure_ascii=False)
            
            # 保存LNN特有数据
            if self.collect_detailed_lnn:
                lnn_path = self.session_path / "lnn_specific_data.json"
                with open(lnn_path, 'w', encoding='utf-8') as f:
                    json.dump(self.lnn_specific_data, f, indent=2, ensure_ascii=False)
            
            self.last_save_time = time.time()
            print(f"💾 Epoch {epoch}: 自动保存完成")
            
        except Exception as e:
            print(f"⚠️ 自动保存失败: {str(e)}")
    
    def _emergency_save(self):
        """紧急保存（中断时）"""
        if not self.enhanced_mode:
            return
        
        try:
            emergency_suffix = f"_emergency_{int(time.time())}"
            
            # 保存训练动态数据
            dynamics_path = self.session_path / f"training_dynamics{emergency_suffix}.json"
            with open(dynamics_path, 'w', encoding='utf-8') as f:
                json.dump(self.training_dynamics, f, indent=2, ensure_ascii=False)
            
            # 保存会话元数据
            metadata_path = self.session_path / f"session_metadata{emergency_suffix}.json"
            self.session_metadata["emergency_save"] = True
            self.session_metadata["emergency_time"] = datetime.now().isoformat()
            with open(metadata_path, 'w', encoding='utf-8') as f:
                json.dump(self.session_metadata, f, indent=2, ensure_ascii=False)
            
            # 保存LNN数据
            if self.collect_detailed_lnn:
                lnn_path = self.session_path / f"lnn_specific_data{emergency_suffix}.json"
                with open(lnn_path, 'w', encoding='utf-8') as f:
                    json.dump(self.lnn_specific_data, f, indent=2, ensure_ascii=False)
            
        except Exception as e:
            print(f"❌ 紧急保存失败: {str(e)}")
    
    def save_training_session(self):
        """保存完整训练会话"""
        try:
            # 保存训练动态数据
            dynamics_path = self.session_path / "training_dynamics.json"
            with open(dynamics_path, 'w', encoding='utf-8') as f:
                json.dump(self.training_dynamics, f, indent=2, ensure_ascii=False)
            
            # 保存会话元数据（增强模式）
            if self.enhanced_mode:
                self.session_metadata["end_time"] = datetime.now().isoformat()
                metadata_path = self.session_path / "session_metadata.json"
                with open(metadata_path, 'w', encoding='utf-8') as f:
                    json.dump(self.session_metadata, f, indent=2, ensure_ascii=False)
            
            # 保存LNN特有数据
            if self.collect_detailed_lnn:
                lnn_path = self.session_path / "lnn_specific_data.json"
                with open(lnn_path, 'w', encoding='utf-8') as f:
                    json.dump(self.lnn_specific_data, f, indent=2, ensure_ascii=False)
            
            print(f"✅ 训练会话数据已保存: {self.session_path}")
            return str(self.session_path)
            
        except Exception as e:
            print(f"❌ 保存训练会话失败: {str(e)}")
            return None
    
    def get_session_summary(self) -> Dict[str, Any]:
        """获取会话摘要"""
        summary = {
            "session_id": self.session_id,
            "task_name": self.task_name,
            "mode": "enhanced" if self.enhanced_mode else "basic",
            "epochs_collected": len(self.training_dynamics.get("train_accuracy", [])),
            "data_types_collected": []
        }
        
        if self.training_dynamics:
            summary["data_types_collected"].append("training_dynamics")
        if self.collect_detailed_lnn and self.lnn_specific_data:
            summary["data_types_collected"].append("lnn_specific")
        if self.hyperparameter_config:
            summary["data_types_collected"].append("hyperparameters")
        
        if self.enhanced_mode and hasattr(self, 'session_metadata'):
            summary.update({
                "start_time": self.session_metadata.get("start_time"),
                "final_accuracy": self.session_metadata.get("final_accuracy", 0.0)
            })
        
        return summary


# 便捷创建函数
def create_basic_collector(task_name: str, session_id: Optional[str] = None) -> UnifiedTrainingDataCollector:
    """创建基础版数据收集器（兼容原TrainingDataCollector）"""
    return UnifiedTrainingDataCollector(
        task_name=task_name,
        session_id=session_id,
        enhanced_mode=False,
        collect_detailed_lnn=True,
        collect_network_metrics=True,
        collect_system_metrics=False
    )


def create_enhanced_collector(task_name: str, session_id: Optional[str] = None) -> UnifiedTrainingDataCollector:
    """创建增强版数据收集器（兼容原EnhancedTrainingDataCollector）"""
    return UnifiedTrainingDataCollector(
        task_name=task_name,
        session_id=session_id,
        enhanced_mode=True,
        interrupt_protection=True,
        auto_save_interval=5,
        collect_detailed_lnn=True,
        collect_network_metrics=True,
        collect_system_metrics=False
    )


def create_production_collector(task_name: str, session_id: Optional[str] = None) -> UnifiedTrainingDataCollector:
    """创建生产环境数据收集器（最高级配置）"""
    return UnifiedTrainingDataCollector(
        task_name=task_name,
        session_id=session_id,
        enhanced_mode=True,
        interrupt_protection=True,
        auto_save_interval=3,
        compression_enabled=True,
        backup_enabled=True,
        collect_detailed_lnn=True,
        collect_network_metrics=True,
        collect_system_metrics=True
    )


# 使用示例
if __name__ == "__main__":
    # 基础模式示例
    print("=== 基础模式示例 ===")
    basic_collector = create_basic_collector("cifar100")
    
    # 增强模式示例
    print("\n=== 增强模式示例 ===")
    enhanced_collector = create_enhanced_collector("cifar100")
    
    # 生产模式示例
    print("\n=== 生产模式示例 ===")
    production_collector = create_production_collector("cifar100")
    
    print(f"\n📊 会话摘要:")
    print(f"基础模式: {basic_collector.get_session_summary()}")
    print(f"增强模式: {enhanced_collector.get_session_summary()}")
    print(f"生产模式: {production_collector.get_session_summary()}")
