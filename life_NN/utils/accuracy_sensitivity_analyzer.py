"""
准确率敏感性分析器

提供高级的准确率敏感性分析功能，包括：
- 网络级别的敏感性分析
- 多目标优化评估
- 预测性结构调整建议
- 详细的分析报告生成
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple, Any, Union
import time
import json
from pathlib import Path
from dataclasses import dataclass, asdict
from collections import defaultdict
import warnings

import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader, Subset

from ..models.layers.accuracy_guided_life_linear import AccuracyGuidedLifeLinear
from ..models.layers.accuracy_guided_life_sequential import AccuracyGuidedLifeSequential


@dataclass
class SensitivityAnalysisResult:
    """敏感性分析结果数据类"""
    layer_name: str
    layer_index: int
    neuron_sensitivities: List[float]
    mean_sensitivity: float
    std_sensitivity: float
    max_sensitivity: float
    min_sensitivity: float
    analysis_time: float
    sample_count: int
    baseline_accuracy: float
    success: bool
    error_message: Optional[str] = None


@dataclass
class NetworkAnalysisReport:
    """网络分析报告数据类"""
    timestamp: str
    global_step: int
    baseline_accuracy: float
    total_analysis_time: float
    layer_results: List[SensitivityAnalysisResult]
    network_stats: Dict[str, Any]
    recommendations: List[str]
    config: Dict[str, Any]


class AccuracySensitivityAnalyzer:
    """
    准确率敏感性分析器
    
    提供全面的准确率敏感性分析功能，包括：
    1. 网络级别的敏感性分析
    2. 智能采样策略
    3. 多目标优化评估
    4. 预测性结构调整建议
    5. 详细的分析报告
    """
    
    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        # 分析配置
        default_max_samples: int = 100,
        min_samples_per_batch: int = 32,
        max_analysis_time: float = 300.0,  # 5分钟
        enable_smart_sampling: bool = True,
        # 报告配置
        save_detailed_reports: bool = True,
        report_save_dir: Optional[str] = None,
        # 优化配置
        enable_multi_objective_analysis: bool = True,
        efficiency_weight: float = 0.3,
        generalization_weight: float = 0.2,
    ):
        """
        初始化准确率敏感性分析器
        
        参数:
            model: 要分析的神经网络模型
            device: 计算设备
            default_max_samples: 默认最大样本数
            min_samples_per_batch: 每批次最小样本数
            max_analysis_time: 最大分析时间（秒）
            enable_smart_sampling: 是否启用智能采样
            save_detailed_reports: 是否保存详细报告
            report_save_dir: 报告保存目录
            enable_multi_objective_analysis: 是否启用多目标分析
            efficiency_weight: 效率权重
            generalization_weight: 泛化权重
        """
        self.model = model
        self.device = device
        self.default_max_samples = default_max_samples
        self.min_samples_per_batch = min_samples_per_batch
        self.max_analysis_time = max_analysis_time
        self.enable_smart_sampling = enable_smart_sampling
        self.save_detailed_reports = save_detailed_reports
        self.report_save_dir = Path(report_save_dir) if report_save_dir else Path("./accuracy_analysis_reports")
        self.enable_multi_objective_analysis = enable_multi_objective_analysis
        self.efficiency_weight = efficiency_weight
        self.generalization_weight = generalization_weight
        
        # 确保报告目录存在
        if self.save_detailed_reports:
            self.report_save_dir.mkdir(parents=True, exist_ok=True)
        
        # 识别准确率指导层
        self.accuracy_guided_layers = self._find_accuracy_guided_layers()
        
        # 分析历史
        self.analysis_history = []
        
        print(f"AccuracySensitivityAnalyzer initialized with {len(self.accuracy_guided_layers)} "
              f"accuracy-guided layers")

    def _find_accuracy_guided_layers(self) -> List[Tuple[str, int, AccuracyGuidedLifeLinear]]:
        """查找模型中的准确率指导层"""
        layers = []
        
        def _recursive_find(module, prefix=""):
            for name, child in module.named_children():
                full_name = f"{prefix}.{name}" if prefix else name
                
                if isinstance(child, AccuracyGuidedLifeLinear):
                    # 尝试获取层索引
                    layer_idx = len(layers)
                    layers.append((full_name, layer_idx, child))
                elif isinstance(child, AccuracyGuidedLifeSequential):
                    # 处理AccuracyGuidedLifeSequential中的层
                    for i, layer in enumerate(child._accuracy_guided_layers):
                        layer_idx, layer_obj = layer
                        layer_name = f"{full_name}.layers.{layer_idx}"
                        layers.append((layer_name, layer_idx, layer_obj))
                else:
                    # 递归搜索
                    _recursive_find(child, full_name)
        
        _recursive_find(self.model)
        return layers

    def analyze_network_sensitivity(
        self,
        val_loader: DataLoader,
        global_step: int = 0,
        max_samples: Optional[int] = None,
        force_full_analysis: bool = False,
        save_report: bool = True
    ) -> NetworkAnalysisReport:
        """
        执行网络级别的敏感性分析
        
        参数:
            val_loader: 验证数据加载器
            global_step: 当前全局训练步数
            max_samples: 最大样本数
            force_full_analysis: 是否强制执行完整分析
            save_report: 是否保存分析报告
            
        返回:
            网络分析报告
        """
        start_time = time.time()
        
        if max_samples is None:
            max_samples = self.default_max_samples
        
        # 智能采样
        if self.enable_smart_sampling and not force_full_analysis:
            val_loader = self._create_smart_sample_loader(val_loader, max_samples)
        
        # 计算基线准确率
        baseline_accuracy = self._compute_network_accuracy(val_loader)
        
        # 分析各层
        layer_results = []
        for layer_name, layer_idx, layer in self.accuracy_guided_layers:
            try:
                result = self._analyze_single_layer(
                    layer_name, layer_idx, layer, val_loader, baseline_accuracy
                )
                layer_results.append(result)
            except Exception as e:
                error_result = SensitivityAnalysisResult(
                    layer_name=layer_name,
                    layer_index=layer_idx,
                    neuron_sensitivities=[],
                    mean_sensitivity=0.0,
                    std_sensitivity=0.0,
                    max_sensitivity=0.0,
                    min_sensitivity=0.0,
                    analysis_time=0.0,
                    sample_count=0,
                    baseline_accuracy=baseline_accuracy,
                    success=False,
                    error_message=str(e)
                )
                layer_results.append(error_result)
                print(f"Error analyzing layer {layer_name}: {e}")
        
        # 生成网络统计信息
        network_stats = self._compute_network_stats(layer_results)
        
        # 生成建议
        recommendations = self._generate_recommendations(layer_results, network_stats)
        
        # 创建报告
        total_time = time.time() - start_time
        report = NetworkAnalysisReport(
            timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
            global_step=global_step,
            baseline_accuracy=baseline_accuracy,
            total_analysis_time=total_time,
            layer_results=layer_results,
            network_stats=network_stats,
            recommendations=recommendations,
            config=self._get_analyzer_config()
        )
        
        # 保存报告
        if save_report and self.save_detailed_reports:
            self._save_report(report)
        
        # 添加到历史
        self.analysis_history.append(report)
        
        return report

    def _analyze_single_layer(
        self,
        layer_name: str,
        layer_idx: int,
        layer: AccuracyGuidedLifeLinear,
        val_loader: DataLoader,
        baseline_accuracy: float
    ) -> SensitivityAnalysisResult:
        """分析单个层的敏感性"""
        start_time = time.time()
        
        # 获取活跃神经元，确保设备一致性
        device = layer.weight.device
        alive_mask = layer.alive_mask.to(device) if layer.alive_mask.device != device else layer.alive_mask
        alive_indices = torch.where(alive_mask)[0]
        
        if len(alive_indices) == 0:
            return SensitivityAnalysisResult(
                layer_name=layer_name,
                layer_index=layer_idx,
                neuron_sensitivities=[],
                mean_sensitivity=0.0,
                std_sensitivity=0.0,
                max_sensitivity=0.0,
                min_sensitivity=0.0,
                analysis_time=0.0,
                sample_count=0,
                baseline_accuracy=baseline_accuracy,
                success=False,
                error_message="No alive neurons found"
            )
        
        # 计算每个神经元的敏感性
        neuron_sensitivities = torch.zeros(layer.out_features)
        sample_count = 0
        
        for neuron_idx in alive_indices:
            # 临时屏蔽神经元，确保设备一致性
            neuron_idx_item = neuron_idx.item() if isinstance(neuron_idx, torch.Tensor) else neuron_idx
            
            # 直接操作层的alive_mask，避免设备不匹配
            with torch.no_grad():
                original_state = layer.alive_mask[neuron_idx_item].clone()
                layer.alive_mask[neuron_idx_item] = False
            
            try:
                # 计算屏蔽后的准确率
                masked_accuracy = self._compute_network_accuracy(val_loader)
                sensitivity = max(0.0, baseline_accuracy - masked_accuracy)
                neuron_sensitivities[neuron_idx_item] = sensitivity
                sample_count += 1
                
            except Exception as e:
                print(f"Error computing sensitivity for neuron {neuron_idx_item} in {layer_name}: {e}")
                neuron_sensitivities[neuron_idx_item] = 0.0
            finally:
                # 恢复神经元状态
                with torch.no_grad():
                    layer.alive_mask[neuron_idx_item] = original_state
        
        # 计算统计信息
        # 确保索引在正确的设备上
        alive_indices_cpu = alive_indices.cpu() if isinstance(alive_indices, torch.Tensor) else alive_indices
        alive_sensitivities = neuron_sensitivities[alive_indices_cpu]
        
        analysis_time = time.time() - start_time
        
        return SensitivityAnalysisResult(
            layer_name=layer_name,
            layer_index=layer_idx,
            neuron_sensitivities=neuron_sensitivities.tolist(),
            mean_sensitivity=alive_sensitivities.mean().item() if len(alive_sensitivities) > 0 else 0.0,
            std_sensitivity=alive_sensitivities.std().item() if len(alive_sensitivities) > 0 else 0.0,
            max_sensitivity=alive_sensitivities.max().item() if len(alive_sensitivities) > 0 else 0.0,
            min_sensitivity=alive_sensitivities.min().item() if len(alive_sensitivities) > 0 else 0.0,
            analysis_time=analysis_time,
            sample_count=sample_count,
            baseline_accuracy=baseline_accuracy,
            success=True
        )

    def _compute_network_accuracy(self, val_loader: DataLoader) -> float:
        """计算网络准确率"""
        self.model.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for batch in val_loader:
                if isinstance(batch, (list, tuple)) and len(batch) >= 2:
                    inputs, targets = batch[0], batch[1]
                else:
                    continue
                
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                
                try:
                    outputs = self.model(inputs)
                    _, predicted = torch.max(outputs, 1)
                    total += targets.size(0)
                    correct += (predicted == targets).sum().item()
                except Exception as e:
                    print(f"Error in forward pass during accuracy computation: {e}")
                    continue
        
        self.model.train()
        return correct / max(total, 1)

    def _create_smart_sample_loader(self, val_loader: DataLoader, max_samples: int) -> DataLoader:
        """创建智能采样的数据加载器"""
        # 获取数据集大小
        dataset_size = len(val_loader.dataset)
        
        if dataset_size <= max_samples:
            return val_loader
        
        # 创建随机采样的子集
        indices = torch.randperm(dataset_size)[:max_samples].tolist()
        subset = Subset(val_loader.dataset, indices)
        
        return DataLoader(
            subset,
            batch_size=val_loader.batch_size,
            shuffle=False,
            num_workers=0,  # 避免多进程问题
            pin_memory=val_loader.pin_memory
        )

    def _compute_network_stats(self, layer_results: List[SensitivityAnalysisResult]) -> Dict[str, Any]:
        """计算网络级统计信息"""
        successful_results = [r for r in layer_results if r.success]
        
        if not successful_results:
            return {'error': 'No successful layer analysis'}
        
        # 基本统计
        total_neurons = sum(len(r.neuron_sensitivities) for r in successful_results)
        total_alive_neurons = sum(
            sum(1 for s in r.neuron_sensitivities if s > 0) for r in successful_results
        )
        
        # 敏感性统计
        all_sensitivities = []
        for result in successful_results:
            all_sensitivities.extend([s for s in result.neuron_sensitivities if s > 0])
        
        if all_sensitivities:
            sensitivity_array = np.array(all_sensitivities)
            sensitivity_stats = {
                'mean': float(np.mean(sensitivity_array)),
                'std': float(np.std(sensitivity_array)),
                'median': float(np.median(sensitivity_array)),
                'q25': float(np.percentile(sensitivity_array, 25)),
                'q75': float(np.percentile(sensitivity_array, 75)),
                'min': float(np.min(sensitivity_array)),
                'max': float(np.max(sensitivity_array))
            }
        else:
            sensitivity_stats = {k: 0.0 for k in ['mean', 'std', 'median', 'q25', 'q75', 'min', 'max']}
        
        return {
            'total_layers_analyzed': len(successful_results),
            'total_neurons': total_neurons,
            'total_alive_neurons': total_alive_neurons,
            'alive_neuron_ratio': total_alive_neurons / max(total_neurons, 1),
            'sensitivity_stats': sensitivity_stats,
            'total_analysis_time': sum(r.analysis_time for r in successful_results),
            'avg_layer_analysis_time': np.mean([r.analysis_time for r in successful_results]),
        }

    def _generate_recommendations(
        self, 
        layer_results: List[SensitivityAnalysisResult],
        network_stats: Dict[str, Any]
    ) -> List[str]:
        """生成优化建议"""
        recommendations = []
        
        successful_results = [r for r in layer_results if r.success]
        if not successful_results:
            recommendations.append("❌ 无法生成建议：所有层分析都失败了")
            return recommendations
        
        # 分析敏感性分布
        sensitivity_stats = network_stats.get('sensitivity_stats', {})
        mean_sensitivity = sensitivity_stats.get('mean', 0)
        std_sensitivity = sensitivity_stats.get('std', 0)
        
        # 建议1：基于整体敏感性
        if mean_sensitivity < 0.01:
            recommendations.append(
                "🔍 整体敏感性较低，建议增加准确率指导权重或降低敏感性分析间隔"
            )
        elif mean_sensitivity > 0.05:
            recommendations.append(
                "⚡ 整体敏感性较高，网络对神经元变化敏感，建议谨慎进行剪枝"
            )
        
        # 建议2：基于层级差异
        layer_sensitivities = [r.mean_sensitivity for r in successful_results]
        if len(layer_sensitivities) > 1:
            sensitivity_cv = np.std(layer_sensitivities) / (np.mean(layer_sensitivities) + 1e-8)
            if sensitivity_cv > 0.5:
                recommendations.append(
                    "📊 层间敏感性差异较大，建议对不同层使用不同的剪枝策略"
                )
        
        # 建议3：基于存活率
        alive_ratio = network_stats.get('alive_neuron_ratio', 1.0)
        if alive_ratio < 0.5:
            recommendations.append(
                "⚠️  神经元存活率较低（{:.1%}），建议降低剪枝强度或增加再生频率".format(alive_ratio)
            )
        elif alive_ratio > 0.9:
            recommendations.append(
                "💪 神经元存活率较高（{:.1%}），可以考虑增加剪枝强度".format(alive_ratio)
            )
        
        # 建议4：基于分析时间
        avg_analysis_time = network_stats.get('avg_layer_analysis_time', 0)
        if avg_analysis_time > 30:  # 30秒
            recommendations.append(
                "⏱️  分析时间较长（平均{:.1f}秒/层），建议减少样本数或启用批量分析".format(avg_analysis_time)
            )
        
        # 建议5：基于失败的分析
        failed_count = len(layer_results) - len(successful_results)
        if failed_count > 0:
            recommendations.append(
                f"❌ {failed_count}个层分析失败，建议检查模型状态和数据加载器"
            )
        
        return recommendations

    def _get_analyzer_config(self) -> Dict[str, Any]:
        """获取分析器配置"""
        return {
            'default_max_samples': self.default_max_samples,
            'min_samples_per_batch': self.min_samples_per_batch,
            'max_analysis_time': self.max_analysis_time,
            'enable_smart_sampling': self.enable_smart_sampling,
            'enable_multi_objective_analysis': self.enable_multi_objective_analysis,
            'efficiency_weight': self.efficiency_weight,
            'generalization_weight': self.generalization_weight,
        }

    def _save_report(self, report: NetworkAnalysisReport):
        """保存分析报告"""
        timestamp = report.timestamp.replace(" ", "_").replace(":", "-")
        filename = f"sensitivity_analysis_{timestamp}_step_{report.global_step}.json"
        filepath = self.report_save_dir / filename
        
        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(asdict(report), f, indent=2, ensure_ascii=False)
            print(f"Analysis report saved to: {filepath}")
        except Exception as e:
            print(f"Error saving report: {e}")

    def get_analysis_summary(self, last_n_reports: int = 5) -> Dict[str, Any]:
        """获取最近几次分析的摘要"""
        if not self.analysis_history:
            return {'message': 'No analysis history available'}
        
        recent_reports = self.analysis_history[-last_n_reports:]
        
        # 计算趋势
        accuracies = [r.baseline_accuracy for r in recent_reports]
        analysis_times = [r.total_analysis_time for r in recent_reports]
        
        summary = {
            'total_analyses': len(self.analysis_history),
            'recent_analyses': len(recent_reports),
            'accuracy_trend': {
                'current': accuracies[-1] if accuracies else 0,
                'mean': np.mean(accuracies) if accuracies else 0,
                'std': np.std(accuracies) if accuracies else 0,
                'trend': 'improving' if len(accuracies) > 1 and accuracies[-1] > accuracies[0] else 'stable'
            },
            'analysis_time_trend': {
                'current': analysis_times[-1] if analysis_times else 0,
                'mean': np.mean(analysis_times) if analysis_times else 0,
                'std': np.std(analysis_times) if analysis_times else 0,
            },
            'latest_recommendations': recent_reports[-1].recommendations if recent_reports else []
        }
        
        return summary

    def export_sensitivity_data(self, output_path: str, format: str = 'json'):
        """
        导出敏感性数据
        
        参数:
            output_path: 输出路径
            format: 输出格式 ('json', 'csv')
        """
        if not self.analysis_history:
            print("No analysis data to export")
            return
        
        output_path = Path(output_path)
        
        if format == 'json':
            data = [asdict(report) for report in self.analysis_history]
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
        elif format == 'csv':
            # 导出为CSV格式的摘要数据
            import pandas as pd
            
            rows = []
            for report in self.analysis_history:
                for layer_result in report.layer_results:
                    if layer_result.success:
                        rows.append({
                            'timestamp': report.timestamp,
                            'global_step': report.global_step,
                            'baseline_accuracy': report.baseline_accuracy,
                            'layer_name': layer_result.layer_name,
                            'layer_index': layer_result.layer_index,
                            'mean_sensitivity': layer_result.mean_sensitivity,
                            'std_sensitivity': layer_result.std_sensitivity,
                            'max_sensitivity': layer_result.max_sensitivity,
                            'analysis_time': layer_result.analysis_time,
                            'sample_count': layer_result.sample_count,
                        })
            
            df = pd.DataFrame(rows)
            df.to_csv(output_path, index=False)
        else:
            raise ValueError(f"Unsupported format: {format}")
        
        print(f"Sensitivity data exported to: {output_path}")
