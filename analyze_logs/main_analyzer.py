"""
主分析器模块

整合所有分析功能，提供统一的接口和工作流程。
这是原analyze_logs.py主要逻辑的重构版本。
"""
import json
from pathlib import Path
from typing import List, Dict, Any, Optional

from .core.log_loader import load_log_data, load_multiple_log_files
from .core.config_inference import load_config_from_path
from .core.metadata_extractor import extract_experiment_metadata
from .analysis.performance_analyzer import analyze_training_results
from .analysis.layer_dynamics_analyzer import analyze_layer_dynamics
from .storage.csv_manager import save_to_historical_csv
from .visualization.training_plots import plot_training_curves
from .visualization.lnn_plots import plot_lnn_stats
from .visualization.layer_dynamics_plots import plot_layer_dynamics_overview, plot_detailed_layer_dynamics
from .visualization.comparison_plots import plot_model_comparison


def analyze_and_plot(lnn_log_path: str, classic_log_path: Optional[str] = None, save_csv: bool = True) -> None:
    """
    分析并绘制LNN模型和经典神经网络模型的训练日志
    
    参数:
        lnn_log_path: LNN训练日志路径
        classic_log_path: 经典NN训练日志路径（可选）
        save_csv: 是否保存结果到CSV文件
    """
    print("=" * 80)
    print("开始分析训练日志...")
    print("=" * 80)
    
    # 支持成组加载（同目录下的多 seeds）
    lnn_files = expand_log_files(lnn_log_path)
    if not lnn_files:
        print(f"未找到 LNN 日志文件: {lnn_log_path}")
        return
    
    classic_files = []
    if classic_log_path:
        classic_files = expand_log_files(classic_log_path)
    
    # 处理CSV保存
    if save_csv:
        print("\n正在提取实验配置和结果...")
        process_csv_saves(lnn_files, classic_files)
        print("\n历史数据保存完成！")
    
    # 生成可视化
    print("\n开始生成可视化图表...")
    generate_visualizations(lnn_files, classic_files)
    
    # 生成分析摘要
    print("\n生成分析摘要...")
    generate_analysis_summary(lnn_files[0])


def analyze_multiple_experiments(base_patterns: List[str], save_csv: bool = True) -> None:
    """
    批量分析多个实验的日志文件
    
    参数:
        base_patterns: 基础路径模式列表
        save_csv: 是否保存到CSV
    """
    print("=" * 80)
    print("批量分析多个实验...")
    print("=" * 80)
    
    analyzed_count = 0
    
    for pattern in base_patterns:
        log_files = list(Path().glob(pattern))
        print(f"\n在模式 '{pattern}' 下找到 {len(log_files)} 个日志文件")
        
        for log_file in log_files:
            try:
                print(f"\n处理文件: {log_file}")
                
                # 加载配置和数据
                config, model_type = load_config_from_path(str(log_file))
                if config is None:
                    print(f"  跳过（无法加载配置）: {log_file}")
                    continue
                
                log_data = load_log_data(str(log_file))
                if log_data is None:
                    print(f"  跳过（无法加载日志）: {log_file}")
                    continue
                
                # 分析和保存
                if save_csv:
                    metadata = extract_experiment_metadata(str(log_file), config, model_type)
                    results = analyze_training_results(log_data, metadata, model_type)
                    csv_file = save_to_historical_csv(metadata, results, model_type)
                    print(f"  ✅ 已保存到: {csv_file}")
                
                analyzed_count += 1
                
            except Exception as e:
                print(f"  ❌ 处理失败 {log_file}: {e}")
                continue
    
    print(f"\n批量分析完成！成功处理了 {analyzed_count} 个实验")


def expand_log_files(path_str: str) -> List[Path]:
    """
    扩展日志文件路径，支持同目录下的多seed文件
    
    参数:
        path_str: 文件路径字符串
    
    返回:
        文件路径列表
    """
    p = Path(path_str)
    if p.exists() and p.is_file():
        # 同目录下所有 training_data_*.json
        return sorted(p.parent.glob('training_data_*.json'))
    
    # 如果传入的是模式，直接使用glob
    return sorted(Path().glob(path_str))


def process_csv_saves(lnn_files: List[Path], classic_files: List[Path]) -> None:
    """
    处理CSV保存逻辑
    
    参数:
        lnn_files: LNN日志文件列表
        classic_files: 经典NN日志文件列表
    """
    # 处理LNN文件
    for lf in lnn_files:
        try:
            lnn_data = load_log_data(str(lf))
            if lnn_data is None:
                continue
            
            lnn_config, lnn_model_type = load_config_from_path(str(lf))
            lnn_metadata = extract_experiment_metadata(str(lf), lnn_config, lnn_model_type)
            lnn_results = analyze_training_results(lnn_data, lnn_metadata, lnn_model_type)
            lnn_csv_file = save_to_historical_csv(lnn_metadata, lnn_results, lnn_model_type)
            print(f"LNN实验结果已保存: {lnn_csv_file}")
            
        except Exception as e:
            print(f"处理LNN文件失败 {lf}: {e}")
    
    # 处理经典NN文件
    for cf in classic_files:
        try:
            classic_data = load_log_data(str(cf))
            if classic_data is None:
                continue
                
            classic_config, classic_model_type = load_config_from_path(str(cf))
            classic_metadata = extract_experiment_metadata(str(cf), classic_config, classic_model_type)
            classic_results = analyze_training_results(classic_data, classic_metadata, classic_model_type)
            classic_csv_file = save_to_historical_csv(classic_metadata, classic_results, classic_model_type)
            print(f"经典NN实验结果已保存: {classic_csv_file}")
            
        except Exception as e:
            print(f"处理经典NN文件失败 {cf}: {e}")


def generate_visualizations(lnn_files: List[Path], classic_files: List[Path]) -> None:
    """
    生成可视化图表
    
    参数:
        lnn_files: LNN日志文件列表
        classic_files: 经典NN日志文件列表
    """
    if not lnn_files:
        print("没有LNN数据可供可视化")
        return
    
    # 加载第一个LNN文件用于绘图
    lnn_data_first = load_log_data(str(lnn_files[0]))
    if lnn_data_first is None:
        print("无法加载LNN数据")
        return
    
    # 加载第一个经典NN文件（如果有）
    classic_data_first = None
    if classic_files:
        classic_data_first = load_log_data(str(classic_files[0]))
    
    # 推断任务类型
    task = infer_task_from_path(str(lnn_files[0]))
    
    try:
        # 绘制基础训练曲线
        plot_training_curves(lnn_data_first, classic_data_first, task)
        
        # 如果有经典NN数据，绘制对比图
        if classic_data_first:
            plot_model_comparison(lnn_data_first, classic_data_first, task)
        
        # 绘制LNN特有统计
        plot_lnn_stats(lnn_data_first)
        
        # 🆕 分析和绘制层级动态变化
        print("分析层级动态变化...")
        layer_dynamics_analysis = analyze_layer_dynamics(lnn_data_first)
        if layer_dynamics_analysis.get('enabled', False):
            print("生成层级动态变化可视化...")
            save_dir = lnn_files[0].parent
            plot_layer_dynamics_overview(layer_dynamics_analysis, save_path=save_dir)
            plot_detailed_layer_dynamics(layer_dynamics_analysis, save_path=save_dir)
            print("层级动态变化可视化完成！")
        else:
            print(f"层级动态变化未启用: {layer_dynamics_analysis.get('reason', 'unknown')}")
        
    except Exception as e:
        print(f"可视化生成失败: {e}")


def generate_analysis_summary(lnn_file: Path) -> None:
    """
    生成分析摘要并保存
    
    参数:
        lnn_file: LNN日志文件
    """
    try:
        # 加载数据
        lnn_data = load_log_data(str(lnn_file))
        if lnn_data is None:
            return
        
        config, model_type = load_config_from_path(str(lnn_file))
        metadata = extract_experiment_metadata(str(lnn_file), config, model_type)
        results = analyze_training_results(lnn_data, metadata, model_type)
        
        # 🆕 分析层级动态变化
        layer_dynamics_analysis = analyze_layer_dynamics(lnn_data) if model_type == "life_NN" else {}
        
        # 创建摘要
        summary_data = {
            "experiment_info": {
                "name": metadata.get("experiment_name", "unknown"),
                "task": metadata.get("task", "unknown"),
                "model_type": model_type,
                "total_steps": len(lnn_data),
            },
            "performance_summary": extract_performance_summary(results, metadata.get("task")),
            "lnn_specific": extract_lnn_summary(results) if model_type == "life_NN" else {},
            "layer_dynamics_summary": extract_layer_dynamics_summary(layer_dynamics_analysis) if layer_dynamics_analysis.get('enabled', False) else {},
            "efficiency_summary": extract_efficiency_summary(results),
        }
        
        # 保存摘要
        summary_filepath = lnn_file.parent / "analysis_summary.json"
        with open(summary_filepath, 'w', encoding='utf-8') as f:
            json.dump(summary_data, f, indent=4, ensure_ascii=False)
        
        print(f"\n统计摘要已保存至: {summary_filepath}")
        print("\n--- 统计分析摘要 ---")
        print_summary(summary_data)
        
    except Exception as e:
        print(f"生成分析摘要失败: {e}")


def extract_performance_summary(results: Dict[str, Any], task: str) -> Dict[str, Any]:
    """提取性能摘要"""
    summary = {}
    
    if task == 'cifar100':
        summary.update({
            "best_accuracy": results.get("best_val_accuracy", 0),
            "final_accuracy": results.get("final_val_accuracy", 0),
        })
    elif task == 'ptb':
        summary.update({
            "best_perplexity": results.get("best_val_perplexity", 0),
            "final_perplexity": results.get("final_val_perplexity", 0),
        })
    elif task == 'creditcardfraud':
        summary.update({
            "best_auc": results.get("best_val_auc", 0),
            "final_auc": results.get("final_val_auc", 0),
        })
    
    summary.update({
        "final_loss": results.get("final_loss", 0),
        "min_loss": results.get("min_loss", 0),
    })
    
    return summary


def extract_lnn_summary(results: Dict[str, Any]) -> Dict[str, Any]:
    """提取LNN特有摘要"""
    return {
        "compression_rate": results.get("overall_compression_rate", 0),
        "initial_neurons": results.get("total_initial_neurons", 0),
        "final_neurons": results.get("total_final_neurons", 0),
        "layers_analyzed": results.get("lnn_layers_analyzed", 0),
    }


def extract_efficiency_summary(results: Dict[str, Any]) -> Dict[str, Any]:
    """提取效率摘要"""
    return {
        "avg_step_time_ms": results.get("avg_step_time_ms", 0),
        "avg_throughput": results.get("avg_throughput_per_s", 0),
        "peak_memory_gb": results.get("max_cuda_mem_bytes_peak", 0) / (1024**3) if results.get("max_cuda_mem_bytes_peak") else 0,
    }


def print_summary(summary_data: Dict[str, Any]) -> None:
    """打印格式化的摘要"""
    exp_info = summary_data["experiment_info"]
    perf_summary = summary_data["performance_summary"]
    lnn_summary = summary_data["lnn_specific"]
    layer_dynamics_summary = summary_data.get("layer_dynamics_summary", {})
    eff_summary = summary_data["efficiency_summary"]
    
    print(f"实验: {exp_info['name']}")
    print(f"任务: {exp_info['task']}")
    print(f"模型: {exp_info['model_type']}")
    print(f"总步数: {exp_info['total_steps']}")
    
    print(f"\n性能指标:")
    for key, value in perf_summary.items():
        print(f"  {key}: {value:.4f}")
    
    if lnn_summary:
        print(f"\nLNN特有指标:")
        for key, value in lnn_summary.items():
            print(f"  {key}: {value}")
    
    if layer_dynamics_summary:
        print(f"\n🆕 层级动态变化指标:")
        print(f"  安全模式: {layer_dynamics_summary.get('safety_mode', 'unknown')}")
        
        depth_changes = layer_dynamics_summary.get('network_depth_changes', {})
        print(f"  网络深度: {depth_changes.get('initial_depth', 0)} → {depth_changes.get('final_depth', 0)}")
        print(f"  深度变化次数: {depth_changes.get('total_changes', 0)} (生长: {depth_changes.get('growth_events', 0)}, 死亡: {depth_changes.get('death_events', 0)})")
        print(f"  深度稳定性: {depth_changes.get('depth_stability', 0):.3f}")
        
        operations = layer_dynamics_summary.get('structure_operations', {})
        print(f"  结构操作成功率: {operations.get('success_rate', 0):.1%}")
        print(f"  回滚次数: {operations.get('rollbacks', 0)}")
        
        safety = layer_dynamics_summary.get('safety_mechanisms', {})
        print(f"  安全机制有效性: {safety.get('safety_effectiveness', 0):.3f}")
        print(f"  紧急激活率: {safety.get('emergency_activation_rate', 0):.1%}")
        
        impact = layer_dynamics_summary.get('performance_impact', {})
        print(f"  性能影响评估: {impact.get('overall_assessment', 'neutral')}")
        print(f"  平均准确率影响: {impact.get('average_accuracy_impact', 0):+.4f}")
    
    print(f"\n效率指标:")
    for key, value in eff_summary.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.2f}")
        else:
            print(f"  {key}: {value}")


def infer_task_from_path(log_path: str) -> str:
    """从路径推断任务类型"""
    log_path_lower = log_path.lower()
    
    if "cifar100" in log_path_lower:
        return 'cifar100'
    elif "ptb" in log_path_lower:
        return 'ptb'
    elif "credit" in log_path_lower:
        return 'creditcardfraud'
    else:
        return 'unknown'


def find_corresponding_classic_file(lnn_file: Path, classic_files: List[Path]) -> Optional[Path]:
    """为LNN文件找到对应的经典NN文件"""
    # 简单匹配：相同任务类型
    lnn_task = infer_task_from_path(str(lnn_file))
    
    for classic_file in classic_files:
        classic_task = infer_task_from_path(str(classic_file))
        if classic_task == lnn_task:
            return classic_file
    
    return None


def extract_layer_dynamics_summary(layer_dynamics_analysis: Dict[str, Any]) -> Dict[str, Any]:
    """提取层级动态变化摘要"""
    if not layer_dynamics_analysis.get('enabled', False):
        return {}
    
    basic_stats = layer_dynamics_analysis.get('basic_stats', {})
    depth_analysis = layer_dynamics_analysis.get('depth_analysis', {})
    structure_events = layer_dynamics_analysis.get('structure_events', {})
    safety_analysis = layer_dynamics_analysis.get('safety_analysis', {})
    performance_impact = layer_dynamics_analysis.get('performance_impact', {})
    
    return {
        "enabled": True,
        "safety_mode": basic_stats.get('safety_mode', 'unknown'),
        "network_depth_changes": {
            "initial_depth": depth_analysis.get('network_depth', {}).get('initial', 0),
            "final_depth": depth_analysis.get('network_depth', {}).get('final', 0),
            "total_changes": depth_analysis.get('total_changes', 0),
            "growth_events": depth_analysis.get('growth_events', 0),
            "death_events": depth_analysis.get('death_events', 0),
            "depth_stability": depth_analysis.get('depth_stability', 0)
        },
        "structure_operations": {
            "total_structure_changes": basic_stats.get('operations_summary', {}).get('total_structure_changes', 0),
            "successful_operations": basic_stats.get('operations_summary', {}).get('total_successful_operations', 0),
            "failed_operations": basic_stats.get('operations_summary', {}).get('total_failed_operations', 0),
            "rollbacks": basic_stats.get('operations_summary', {}).get('total_rollbacks', 0),
            "success_rate": basic_stats.get('operations_summary', {}).get('success_rate', 0)
        },
        "safety_mechanisms": {
            "safety_enabled_ratio": safety_analysis.get('safety_enabled_ratio', 0),
            "emergency_activation_rate": safety_analysis.get('emergency_activation_rate', 0),
            "performance_degradation_rate": safety_analysis.get('performance_degradation_rate', 0),
            "safety_effectiveness": safety_analysis.get('safety_effectiveness', 0),
            "stability_score_mean": safety_analysis.get('stability_score_stats', {}).get('mean', 0)
        },
        "performance_impact": {
            "total_structure_changes": len(performance_impact.get('structure_change_impacts', [])),
            "average_accuracy_impact": performance_impact.get('impact_summary', {}).get('average_accuracy_impact', 0),
            "positive_changes": performance_impact.get('impact_summary', {}).get('positive_accuracy_changes', 0),
            "negative_changes": performance_impact.get('impact_summary', {}).get('negative_accuracy_changes', 0),
            "overall_assessment": performance_impact.get('impact_summary', {}).get('overall_impact_assessment', 'neutral')
        }
    }
