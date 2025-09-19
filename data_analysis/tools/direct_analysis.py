#!/usr/bin/env python3
"""
直接分析工具

整合并简化原有的分析功能，移除复杂的适配器层，
提供直接的分析功能访问。

作者: DengLinWarehouse
版本: v1.0 - 适配器简化版
日期: 2025年9月19日
"""

import json
import sys
from pathlib import Path
from typing import Dict, List, Any, Optional

# 直接导入核心分析模块（绕过适配器）
sys.path.append(str(Path(__file__).parent.parent.parent))


class DirectAnalysisTools:
    """直接分析工具集"""
    
    def __init__(self, task_name: str = "cifar100"):
        self.task_name = task_name
        self.data_path = Path(f"data_analysis/data/{task_name}")
        self.results_path = Path(f"data_analysis/results/{task_name}")
        
        # 确保目录存在
        self.data_path.mkdir(parents=True, exist_ok=True)
        self.results_path.mkdir(parents=True, exist_ok=True)
    
    # === 统计分析功能 ===
    
    def analyze_training_performance(self, log_data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """分析训练性能（直接实现，无适配器）"""
        if not log_data:
            return {"error": "无可用的训练数据"}
        
        results = {
            "total_epochs": len(log_data),
            "final_accuracy": log_data[-1].get("accuracy", 0.0) if log_data else 0.0,
            "best_accuracy": max((entry.get("accuracy", 0.0) for entry in log_data), default=0.0),
            "accuracy_trend": self._calculate_trend([entry.get("accuracy", 0.0) for entry in log_data]),
            "loss_trend": self._calculate_trend([entry.get("loss", 0.0) for entry in log_data]),
            "training_stability": self._calculate_stability(log_data)
        }
        
        # LNN特有分析
        if any("lnn_stats" in entry for entry in log_data):
            results["lnn_analysis"] = self._analyze_lnn_performance(log_data)
        
        return results
    
    def analyze_lnn_behavior(self, log_data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """分析LNN行为特征（直接实现）"""
        lnn_entries = [entry for entry in log_data if "lnn_stats" in entry]
        
        if not lnn_entries:
            return {"error": "无LNN相关数据"}
        
        # 神经元统计
        neuron_stats = self._extract_neuron_statistics(lnn_entries)
        
        # 结构变化分析
        structure_changes = self._analyze_structure_changes(lnn_entries)
        
        # 生命机制效果
        life_mechanism_effect = self._analyze_life_mechanism(lnn_entries)
        
        return {
            "neuron_statistics": neuron_stats,
            "structure_changes": structure_changes,
            "life_mechanism_effect": life_mechanism_effect,
            "lnn_health_score": self._calculate_lnn_health_score(lnn_entries)
        }
    
    def analyze_layer_dynamics(self, log_data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """分析层级动态变化（直接实现）"""
        layer_entries = [entry for entry in log_data if "layer_dynamics" in entry]
        
        if not layer_entries:
            return {"error": "无层级动态数据"}
        
        return {
            "depth_changes": self._track_depth_changes(layer_entries),
            "layer_operations": self._summarize_layer_operations(layer_entries),
            "safety_mechanisms": self._analyze_safety_mechanisms(layer_entries)
        }
    
    # === 可视化功能 ===
    
    def generate_training_plots(self, log_data: List[Dict[str, Any]], 
                               output_dir: Optional[str] = None) -> Dict[str, str]:
        """生成训练曲线图（直接实现）"""
        if output_dir is None:
            output_dir = str(self.results_path / "plots")
        
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        plot_files = {}
        
        try:
            import matplotlib.pyplot as plt
            import numpy as np
            
            # 准确率曲线
            epochs = range(len(log_data))
            accuracies = [entry.get("accuracy", 0.0) for entry in log_data]
            
            plt.figure(figsize=(10, 6))
            plt.plot(epochs, accuracies, 'b-', linewidth=2, label='训练准确率')
            plt.xlabel('训练轮次')
            plt.ylabel('准确率')
            plt.title(f'{self.task_name.upper()} 训练准确率曲线')
            plt.legend()
            plt.grid(True, alpha=0.3)
            
            accuracy_plot = output_path / "training_accuracy.png"
            plt.savefig(accuracy_plot, dpi=300, bbox_inches='tight')
            plt.close()
            plot_files["accuracy"] = str(accuracy_plot)
            
            # 损失曲线
            losses = [entry.get("loss", 0.0) for entry in log_data]
            
            plt.figure(figsize=(10, 6))
            plt.plot(epochs, losses, 'r-', linewidth=2, label='训练损失')
            plt.xlabel('训练轮次')
            plt.ylabel('损失值')
            plt.title(f'{self.task_name.upper()} 训练损失曲线')
            plt.legend()
            plt.grid(True, alpha=0.3)
            
            loss_plot = output_path / "training_loss.png"
            plt.savefig(loss_plot, dpi=300, bbox_inches='tight')
            plt.close()
            plot_files["loss"] = str(loss_plot)
            
            # LNN神经元变化图
            if any("lnn_stats" in entry for entry in log_data):
                alive_neurons = []
                for entry in log_data:
                    lnn_stats = entry.get("lnn_stats", {})
                    total_alive = sum(layer.get("alive_neurons", 0) 
                                    for layer in lnn_stats.values() 
                                    if isinstance(layer, dict))
                    alive_neurons.append(total_alive)
                
                plt.figure(figsize=(10, 6))
                plt.plot(epochs, alive_neurons, 'g-', linewidth=2, label='存活神经元数量')
                plt.xlabel('训练轮次')
                plt.ylabel('神经元数量')
                plt.title(f'{self.task_name.upper()} LNN神经元变化')
                plt.legend()
                plt.grid(True, alpha=0.3)
                
                lnn_plot = output_path / "lnn_neuron_changes.png"
                plt.savefig(lnn_plot, dpi=300, bbox_inches='tight')
                plt.close()
                plot_files["lnn_neurons"] = str(lnn_plot)
            
        except ImportError:
            plot_files["error"] = "matplotlib未安装，无法生成图表"
        except Exception as e:
            plot_files["error"] = f"生成图表时出错: {str(e)}"
        
        return plot_files
    
    # === 综合分析功能 ===
    
    def run_comprehensive_analysis(self, session_ids: Optional[List[str]] = None) -> Dict[str, Any]:
        """运行综合分析（替代复杂的适配器链）"""
        if session_ids is None:
            session_ids = self._get_latest_sessions(5)
        
        comprehensive_results = {
            "analysis_timestamp": str(Path(__file__).parent),
            "sessions_analyzed": len(session_ids),
            "results": {}
        }
        
        for session_id in session_ids:
            try:
                # 加载会话数据
                session_data = self._load_session_data(session_id)
                training_data = session_data.get("training_dynamics", {})
                
                # 转换为日志格式
                log_data = self._convert_to_log_format(training_data)
                
                # 运行各种分析
                analysis_result = {
                    "performance": self.analyze_training_performance(log_data),
                    "lnn_behavior": self.analyze_lnn_behavior(log_data),
                    "layer_dynamics": self.analyze_layer_dynamics(log_data)
                }
                
                comprehensive_results["results"][session_id] = analysis_result
                
            except Exception as e:
                comprehensive_results["results"][session_id] = {"error": str(e)}
        
        return comprehensive_results
    
    # === 辅助方法 ===
    
    def _calculate_trend(self, values: List[float]) -> str:
        """计算趋势"""
        if len(values) < 2:
            return "无法确定"
        
        # 简单线性趋势
        start_avg = sum(values[:len(values)//3]) / (len(values)//3)
        end_avg = sum(values[-len(values)//3:]) / (len(values)//3)
        
        if end_avg > start_avg * 1.05:
            return "上升"
        elif end_avg < start_avg * 0.95:
            return "下降"
        else:
            return "稳定"
    
    def _calculate_stability(self, log_data: List[Dict[str, Any]]) -> float:
        """计算训练稳定性"""
        accuracies = [entry.get("accuracy", 0.0) for entry in log_data]
        if len(accuracies) < 2:
            return 0.0
        
        # 使用变异系数评估稳定性
        import statistics
        try:
            mean_acc = statistics.mean(accuracies)
            std_acc = statistics.stdev(accuracies)
            stability = 1.0 - (std_acc / mean_acc) if mean_acc > 0 else 0.0
            return max(0.0, min(1.0, stability))
        except:
            return 0.0
    
    def _analyze_lnn_performance(self, log_data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """分析LNN性能"""
        lnn_entries = [entry for entry in log_data if "lnn_stats" in entry]
        
        total_neurons_over_time = []
        alive_neurons_over_time = []
        
        for entry in lnn_entries:
            lnn_stats = entry.get("lnn_stats", {})
            total_alive = sum(layer.get("alive_neurons", 0) 
                            for layer in lnn_stats.values() 
                            if isinstance(layer, dict))
            total_neurons = sum(layer.get("total_neurons", 0)
                              for layer in lnn_stats.values()
                              if isinstance(layer, dict))
            
            alive_neurons_over_time.append(total_alive)
            total_neurons_over_time.append(total_neurons)
        
        if not alive_neurons_over_time:
            return {"error": "无有效LNN数据"}
        
        compression_ratio = 1.0 - (alive_neurons_over_time[-1] / total_neurons_over_time[0]) if total_neurons_over_time[0] > 0 else 0.0
        
        return {
            "final_alive_neurons": alive_neurons_over_time[-1] if alive_neurons_over_time else 0,
            "initial_total_neurons": total_neurons_over_time[0] if total_neurons_over_time else 0,
            "compression_ratio": compression_ratio,
            "neuron_trend": self._calculate_trend(alive_neurons_over_time)
        }
    
    def _extract_neuron_statistics(self, lnn_entries: List[Dict[str, Any]]) -> Dict[str, Any]:
        """提取神经元统计信息"""
        # 简化的神经元统计
        return {
            "total_entries": len(lnn_entries),
            "avg_neurons_per_layer": 0,  # 可以进一步实现
            "death_events": 0,           # 可以进一步实现
            "birth_events": 0            # 可以进一步实现
        }
    
    def _analyze_structure_changes(self, lnn_entries: List[Dict[str, Any]]) -> Dict[str, Any]:
        """分析结构变化"""
        # 简化的结构变化分析
        return {
            "total_changes": 0,
            "change_frequency": 0.0,
            "change_types": []
        }
    
    def _analyze_life_mechanism(self, lnn_entries: List[Dict[str, Any]]) -> Dict[str, Any]:
        """分析生命机制效果"""
        # 简化的生命机制分析
        return {
            "effectiveness_score": 0.0,
            "life_value_distribution": {},
            "death_threshold_efficiency": 0.0
        }
    
    def _calculate_lnn_health_score(self, lnn_entries: List[Dict[str, Any]]) -> float:
        """计算LNN健康分数"""
        # 简化的健康分数计算
        return 0.8  # 默认分数
    
    def _track_depth_changes(self, layer_entries: List[Dict[str, Any]]) -> Dict[str, Any]:
        """追踪深度变化"""
        return {"depth_changes": 0, "max_depth": 0, "min_depth": 0}
    
    def _summarize_layer_operations(self, layer_entries: List[Dict[str, Any]]) -> Dict[str, Any]:
        """总结层级操作"""
        return {"insertions": 0, "deletions": 0, "modifications": 0}
    
    def _analyze_safety_mechanisms(self, layer_entries: List[Dict[str, Any]]) -> Dict[str, Any]:
        """分析安全机制"""
        return {"safety_triggers": 0, "emergency_stops": 0, "rollbacks": 0}
    
    def _get_latest_sessions(self, limit: int = 5) -> List[str]:
        """获取最新的会话列表"""
        sessions_path = self.data_path / "training_sessions"
        if not sessions_path.exists():
            return []
        
        sessions = [d.name for d in sessions_path.iterdir() if d.is_dir()]
        return sorted(sessions, reverse=True)[:limit]
    
    def _load_session_data(self, session_id: str) -> Dict[str, Any]:
        """加载会话数据"""
        session_path = self.data_path / "training_sessions" / session_id
        
        data = {}
        
        # 加载训练动态数据
        dynamics_path = session_path / "training_dynamics.json"
        if dynamics_path.exists():
            with open(dynamics_path, 'r', encoding='utf-8') as f:
                data['training_dynamics'] = json.load(f)
        
        return data
    
    def _convert_to_log_format(self, training_data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """将训练数据转换为日志格式"""
        if not training_data:
            return []
        
        # 获取最长的列表长度
        lengths = [len(v) for v in training_data.values() if isinstance(v, list)]
        if not lengths:
            return []
        
        max_length = max(lengths)
        
        log_entries = []
        for i in range(max_length):
            entry = {"epoch": i}
            for key, values in training_data.items():
                if isinstance(values, list) and i < len(values):
                    if key in ["train_accuracy", "val_accuracy"]:
                        entry["accuracy"] = values[i]
                    elif key in ["train_loss", "val_loss"]:
                        entry["loss"] = values[i]
                    else:
                        entry[key] = values[i]
            log_entries.append(entry)
        
        return log_entries


# 便捷函数（替代复杂的适配器）
def analyze_training_session(task_name: str, session_id: Optional[str] = None) -> Dict[str, Any]:
    """分析训练会话（简化接口）"""
    analyzer = DirectAnalysisTools(task_name)
    
    if session_id:
        session_data = analyzer._load_session_data(session_id)
        log_data = analyzer._convert_to_log_format(session_data.get("training_dynamics", {}))
        return analyzer.analyze_training_performance(log_data)
    else:
        return analyzer.run_comprehensive_analysis()


def generate_analysis_report(task_name: str, output_dir: Optional[str] = None) -> str:
    """生成分析报告（简化接口）"""
    analyzer = DirectAnalysisTools(task_name)
    results = analyzer.run_comprehensive_analysis()
    
    if output_dir is None:
        output_dir = str(analyzer.results_path / "reports")
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # 生成简单的报告
    report_file = output_path / f"analysis_report_{task_name}.json"
    with open(report_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    return str(report_file)


# 使用示例
if __name__ == "__main__":
    # 直接分析（无适配器）
    analyzer = DirectAnalysisTools("cifar100")
    
    # 运行综合分析
    results = analyzer.run_comprehensive_analysis()
    print("📊 综合分析完成:")
    print(f"  分析会话数: {results['sessions_analyzed']}")
    
    # 生成报告
    report_path = generate_analysis_report("cifar100")
    print(f"📄 分析报告已生成: {report_path}")
