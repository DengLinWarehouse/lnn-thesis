"""
任务复杂度分析器

自动分析任务特征并建议初始架构配置，减少人工设置依赖。
实现基于任务复杂度的自适应初始化。

作者：DengLinWarehouse
"""

from typing import Dict, List, Optional, Any, Tuple
import numpy as np
import torch
import math
from enum import Enum


class TaskComplexity(Enum):
    """任务复杂度等级"""
    SIMPLE = "simple"         # 简单任务 (复杂度 < 0.3)
    MODERATE = "moderate"     # 中等任务 (复杂度 0.3-0.7)
    COMPLEX = "complex"       # 复杂任务 (复杂度 > 0.7)


class TaskComplexityAnalyzer:
    """任务复杂度分析器"""
    
    def __init__(self):
        """初始化任务复杂度分析器"""
        self.complexity_weights = {
            'data_complexity': 0.3,        # 数据复杂度权重
            'class_complexity': 0.2,       # 类别复杂度权重
            'performance_complexity': 0.3, # 性能复杂度权重
            'convergence_complexity': 0.2  # 收敛复杂度权重
        }
        
        self.analysis_history = []  # 分析历史记录
    
    def analyze_task_complexity(self, 
                               dataset_info: Dict[str, Any],
                               initial_performance: Optional[Dict[str, float]] = None) -> Dict[str, float]:
        """
        分析任务复杂度
        
        参数:
            dataset_info: 数据集信息字典
                - input_shape: 输入形状 (tuple)
                - num_classes: 类别数量 (int)
                - dataset_size: 数据集大小 (int)
                - data_type: 数据类型 ('image', 'text', 'tabular')
                - class_distribution: 类别分布 (optional, list)
            initial_performance: 初始性能字典
                - initial_accuracy: 初始准确率 (float)
                - convergence_rate: 收敛速度 (float)
                - baseline_performance: 基线性能 (float)
        
        返回:
            复杂度指标字典
        """
        complexity_indicators = {}
        
        # 1. 数据复杂度分析
        data_complexity = self._analyze_data_complexity(dataset_info)
        complexity_indicators['data_complexity'] = data_complexity
        
        # 2. 类别复杂度分析
        class_complexity = self._analyze_class_complexity(dataset_info)
        complexity_indicators['class_complexity'] = class_complexity
        
        # 3. 性能复杂度分析
        performance_complexity = self._analyze_performance_complexity(initial_performance)
        complexity_indicators['performance_complexity'] = performance_complexity
        
        # 4. 收敛复杂度分析
        convergence_complexity = self._analyze_convergence_complexity(initial_performance)
        complexity_indicators['convergence_complexity'] = convergence_complexity
        
        # 5. 计算综合复杂度
        overall_complexity = self._calculate_overall_complexity(complexity_indicators)
        complexity_indicators['overall_complexity'] = overall_complexity
        
        # 6. 确定复杂度等级
        complexity_level = self._determine_complexity_level(overall_complexity)
        complexity_indicators['complexity_level'] = complexity_level.value
        
        # 记录分析历史
        self.analysis_history.append({
            'dataset_info': dataset_info.copy(),
            'initial_performance': initial_performance.copy() if initial_performance else None,
            'complexity_indicators': complexity_indicators.copy()
        })
        
        return complexity_indicators
    
    def _analyze_data_complexity(self, dataset_info: Dict[str, Any]) -> float:
        """分析数据复杂度"""
        complexity_score = 0.0
        
        # 输入维度复杂度
        if 'input_shape' in dataset_info:
            input_shape = dataset_info['input_shape']
            if isinstance(input_shape, (tuple, list)):
                input_size = np.prod(input_shape)
                
                # 根据数据类型调整评估标准
                data_type = dataset_info.get('data_type', 'unknown')
                if data_type == 'image':
                    # 图像数据：考虑分辨率和通道数
                    if len(input_shape) >= 3:  # (C, H, W) 或 (H, W, C)
                        resolution_complexity = min(input_size / (224 * 224 * 3), 1.0)
                    else:
                        resolution_complexity = min(input_size / (28 * 28), 1.0)
                    complexity_score += resolution_complexity * 0.6
                    
                elif data_type == 'text':
                    # 文本数据：考虑序列长度和词汇表大小
                    seq_complexity = min(input_size / 512, 1.0)  # 以512为基准
                    complexity_score += seq_complexity * 0.5
                    
                elif data_type == 'tabular':
                    # 表格数据：考虑特征数量
                    feature_complexity = min(input_size / 100, 1.0)  # 以100特征为基准
                    complexity_score += feature_complexity * 0.4
                    
                else:
                    # 未知类型，使用通用评估
                    general_complexity = min(input_size / 1000, 1.0)
                    complexity_score += general_complexity * 0.5
        
        # 数据集大小影响
        if 'dataset_size' in dataset_info:
            dataset_size = dataset_info['dataset_size']
            # 数据集越大，通常任务越复杂
            size_complexity = min(math.log10(dataset_size) / 6.0, 1.0)  # 以100万为基准
            complexity_score += size_complexity * 0.2
        
        # 类别分布复杂度
        if 'class_distribution' in dataset_info:
            class_dist = dataset_info['class_distribution']
            if isinstance(class_dist, (list, np.ndarray)) and len(class_dist) > 1:
                # 计算类别分布的熵
                dist_array = np.array(class_dist)
                dist_array = dist_array / np.sum(dist_array)  # 归一化
                entropy = -np.sum(dist_array * np.log2(dist_array + 1e-8))
                max_entropy = math.log2(len(class_dist))
                dist_complexity = entropy / max_entropy if max_entropy > 0 else 0
                complexity_score += dist_complexity * 0.2
        
        return min(complexity_score, 1.0)
    
    def _analyze_class_complexity(self, dataset_info: Dict[str, Any]) -> float:
        """分析类别复杂度"""
        complexity_score = 0.0
        
        if 'num_classes' in dataset_info:
            num_classes = dataset_info['num_classes']
            
            # 类别数量复杂度（对数尺度）
            if num_classes <= 2:
                class_complexity = 0.1  # 二分类相对简单
            elif num_classes <= 10:
                class_complexity = 0.3  # 小多分类
            elif num_classes <= 100:
                class_complexity = 0.6  # 中等多分类
            else:
                class_complexity = 1.0  # 大规模分类
            
            complexity_score = class_complexity
        
        return complexity_score
    
    def _analyze_performance_complexity(self, initial_performance: Optional[Dict[str, float]]) -> float:
        """分析性能复杂度"""
        if initial_performance is None:
            return 0.5  # 默认中等复杂度
        
        complexity_score = 0.0
        weight_sum = 0.0
        
        # 初始准确率指标
        if 'initial_accuracy' in initial_performance:
            initial_acc = initial_performance['initial_accuracy']
            # 初始准确率越低，说明任务越复杂
            acc_complexity = 1.0 - min(initial_acc, 1.0)
            complexity_score += acc_complexity * 0.6
            weight_sum += 0.6
        
        # 基线性能指标
        if 'baseline_performance' in initial_performance:
            baseline_perf = initial_performance['baseline_performance']
            baseline_complexity = 1.0 - min(baseline_perf, 1.0)
            complexity_score += baseline_complexity * 0.4
            weight_sum += 0.4
        
        # 随机猜测性能对比
        if 'random_performance' in initial_performance:
            random_perf = initial_performance['random_performance']
            if 'initial_accuracy' in initial_performance:
                initial_acc = initial_performance['initial_accuracy']
                improvement_over_random = initial_acc - random_perf
                # 相对于随机猜测的提升越小，任务越复杂
                random_complexity = 1.0 - min(improvement_over_random * 2, 1.0)
                complexity_score += random_complexity * 0.3
                weight_sum += 0.3
        
        if weight_sum > 0:
            complexity_score = complexity_score / weight_sum
        else:
            complexity_score = 0.5
        
        return min(complexity_score, 1.0)
    
    def _analyze_convergence_complexity(self, initial_performance: Optional[Dict[str, float]]) -> float:
        """分析收敛复杂度"""
        if initial_performance is None:
            return 0.5
        
        complexity_score = 0.5
        
        # 收敛速度指标
        if 'convergence_rate' in initial_performance:
            convergence_rate = initial_performance['convergence_rate']
            # 收敛速度越慢，复杂度越高
            conv_complexity = 1.0 - min(convergence_rate, 1.0)
            complexity_score = conv_complexity
        
        # 训练稳定性指标
        if 'training_stability' in initial_performance:
            stability = initial_performance['training_stability']
            # 训练越不稳定，复杂度越高
            stability_complexity = 1.0 - min(stability, 1.0)
            complexity_score = (complexity_score + stability_complexity) / 2
        
        return min(complexity_score, 1.0)
    
    def _calculate_overall_complexity(self, complexity_indicators: Dict[str, float]) -> float:
        """计算综合复杂度"""
        total_weight = 0.0
        weighted_score = 0.0
        
        for indicator_name, weight in self.complexity_weights.items():
            if indicator_name in complexity_indicators:
                weighted_score += complexity_indicators[indicator_name] * weight
                total_weight += weight
        
        if total_weight == 0:
            return 0.5  # 默认中等复杂度
        
        overall_complexity = weighted_score / total_weight
        return min(max(overall_complexity, 0.0), 1.0)  # 限制在[0,1]范围内
    
    def _determine_complexity_level(self, overall_complexity: float) -> TaskComplexity:
        """确定复杂度等级"""
        if overall_complexity < 0.3:
            return TaskComplexity.SIMPLE
        elif overall_complexity < 0.7:
            return TaskComplexity.MODERATE
        else:
            return TaskComplexity.COMPLEX
    
    def suggest_initial_architecture(self, 
                                   complexity_indicators: Dict[str, float],
                                   base_architecture: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        基于复杂度建议初始架构
        
        参数:
            complexity_indicators: 复杂度指标字典
            base_architecture: 基础架构配置
        
        返回:
            建议的架构配置
        """
        overall_complexity = complexity_indicators.get('overall_complexity', 0.5)
        complexity_level = complexity_indicators.get('complexity_level', 'moderate')
        
        suggestions = {}
        
        # 根据复杂度调整初始深度
        if complexity_level == 'simple':
            suggestions['initial_depth'] = 3
            suggestions['initial_width_multiplier'] = 0.8
            suggestions['depth_growth_rate'] = 'conservative'
        elif complexity_level == 'moderate':
            suggestions['initial_depth'] = 4
            suggestions['initial_width_multiplier'] = 1.0
            suggestions['depth_growth_rate'] = 'balanced'
        else:  # complex
            suggestions['initial_depth'] = 5
            suggestions['initial_width_multiplier'] = 1.2
            suggestions['depth_growth_rate'] = 'aggressive'
        
        # 调整层级动态变化参数
        suggestions['layer_dynamics_config'] = {
            'enabled': True,
            'safety_mode': 'conservative' if overall_complexity > 0.7 else 'balanced',
            'initial_patience': max(int(100 / (overall_complexity + 0.1)), 50),
            'adaptation_speed': overall_complexity,
            'insertion_probability': 0.2 + overall_complexity * 0.5,
            'death_threshold_adjustment': 1.5 - overall_complexity * 0.5
        }
        
        # 训练相关建议
        suggestions['training_config'] = {
            'learning_rate_multiplier': 1.0 - overall_complexity * 0.3,  # 复杂任务用较小学习率
            'weight_decay_multiplier': 1.0 + overall_complexity * 0.5,    # 复杂任务用更强正则化
            'dropout_rate': 0.1 + overall_complexity * 0.3,               # 复杂任务用更高dropout
            'early_stopping_patience': max(int(20 * (1 + overall_complexity)), 10)
        }
        
        # 结合基础架构配置
        if base_architecture:
            # 保留基础架构的核心设置，仅调整建议的参数
            for key, value in base_architecture.items():
                if key not in suggestions:
                    suggestions[key] = value
                elif isinstance(value, dict) and isinstance(suggestions[key], dict):
                    # 合并字典配置
                    merged_config = value.copy()
                    merged_config.update(suggestions[key])
                    suggestions[key] = merged_config
        
        return suggestions
    
    def get_complexity_report(self, complexity_indicators: Dict[str, float]) -> str:
        """
        生成复杂度分析报告
        
        参数:
            complexity_indicators: 复杂度指标字典
        
        返回:
            格式化的复杂度报告字符串
        """
        overall_complexity = complexity_indicators.get('overall_complexity', 0.5)
        complexity_level = complexity_indicators.get('complexity_level', 'moderate')
        
        report = f"""
📊 任务复杂度分析报告
{'='*50}
综合复杂度: {overall_complexity:.3f}
复杂度等级: {complexity_level.upper()}

详细指标:
"""
        
        for indicator, value in complexity_indicators.items():
            if indicator not in ['overall_complexity', 'complexity_level']:
                report += f"  • {indicator}: {value:.3f}\n"
        
        # 添加建议
        report += f"\n💡 建议配置:\n"
        suggestions = self.suggest_initial_architecture(complexity_indicators)
        
        report += f"  • 初始网络深度: {suggestions.get('initial_depth', 4)}层\n"
        report += f"  • 宽度调整系数: {suggestions.get('initial_width_multiplier', 1.0):.1f}\n"
        report += f"  • 深度增长策略: {suggestions.get('depth_growth_rate', 'balanced')}\n"
        
        if 'layer_dynamics_config' in suggestions:
            config = suggestions['layer_dynamics_config']
            report += f"  • 安全模式: {config.get('safety_mode', 'balanced')}\n"
            report += f"  • 插入概率: {config.get('insertion_probability', 0.5):.2f}\n"
        
        return report
    
    def compare_tasks(self, task1_indicators: Dict[str, float], 
                     task2_indicators: Dict[str, float]) -> Dict[str, Any]:
        """
        比较两个任务的复杂度
        
        参数:
            task1_indicators: 任务1的复杂度指标
            task2_indicators: 任务2的复杂度指标
        
        返回:
            比较结果字典
        """
        complexity1 = task1_indicators.get('overall_complexity', 0.5)
        complexity2 = task2_indicators.get('overall_complexity', 0.5)
        
        comparison = {
            'complexity_difference': complexity2 - complexity1,
            'more_complex_task': 'task2' if complexity2 > complexity1 else 'task1',
            'complexity_ratio': complexity2 / (complexity1 + 1e-8),
            'indicator_differences': {}
        }
        
        # 计算各指标差异
        common_indicators = set(task1_indicators.keys()) & set(task2_indicators.keys())
        for indicator in common_indicators:
            if indicator not in ['complexity_level']:
                comparison['indicator_differences'][indicator] = (
                    task2_indicators[indicator] - task1_indicators[indicator]
                )
        
        return comparison
    
    def get_analysis_history(self) -> List[Dict[str, Any]]:
        """获取分析历史记录"""
        return self.analysis_history.copy()
    
    def reset_history(self) -> None:
        """重置分析历史"""
        self.analysis_history.clear()
