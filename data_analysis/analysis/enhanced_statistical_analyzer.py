"""
增强统计分析器 - 解决历史数据分析缺乏统计显著性检验的问题
参考文档：生命神经网络技术文档2.0.md 第4.1节 - 技术对比分析

功能：
1. 统计显著性检验（t检验、Wilcoxon检验、Mann-Whitney U检验）
2. 效应量计算（Cohen's d、Hedges' g、Cliff's delta）
3. 多重比较校正（Bonferroni、Holm、FDR）
4. 置信区间估计和功效分析
5. 详细的统计报告生成

作者：Aether Code
创建日期：2025年9月12日
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any, Union
from scipy import stats
from scipy.stats import ttest_ind, ttest_rel, wilcoxon, mannwhitneyu
from scipy.stats import shapiro, levene, bartlett, kruskal
import warnings
from collections import defaultdict
import logging

class EnhancedStatisticalAnalyzer:
    """
    增强统计分析器
    
    核心功能：
    - 全面的统计显著性检验
    - 多种效应量计算方法
    - 自动选择合适的统计检验
    - 多重比较校正
    - 详细的统计报告生成
    
    输入参数：
    - alpha (float): 显著性水平，默认0.05
    - correction_method (str): 多重比较校正方法，默认'holm'
    - effect_size_methods (list): 效应量计算方法列表
    - auto_test_selection (bool): 是否自动选择检验方法，默认True
    - verbose (bool): 是否输出详细信息，默认True
    
    输出结果：
    - 统计检验结果（p值、统计量、效应量）
    - 置信区间和功效分析
    - 详细的统计报告
    - 可视化建议
    
    异常情况：
    - 数据不足时：提供最小样本量建议
    - 假设违反时：推荐非参数检验
    - 异常值检测：提供数据清洗建议
    """
    
    def __init__(self,
                 alpha: float = 0.05,
                 correction_method: str = 'holm',
                 effect_size_methods: Optional[List[str]] = None,
                 auto_test_selection: bool = True,
                 verbose: bool = True):
        
        self.alpha = alpha
        self.correction_method = correction_method
        self.auto_test_selection = auto_test_selection
        self.verbose = verbose
        
        # 效应量计算方法
        self.effect_size_methods = effect_size_methods or ['cohens_d', 'hedges_g', 'cliffs_delta']
        
        # 支持的统计检验方法
        self.supported_tests = {
            'ttest_ind': '独立样本t检验',
            'ttest_rel': '配对样本t检验',
            'wilcoxon': 'Wilcoxon符号秩检验',
            'mannwhitneyu': 'Mann-Whitney U检验',
            'kruskal': 'Kruskal-Wallis检验',
            'anova': '方差分析'
        }
        
        # 支持的多重比较校正方法
        self.correction_methods = {
            'bonferroni': 'Bonferroni校正',
            'holm': 'Holm校正',
            'fdr_bh': 'Benjamini-Hochberg FDR校正',
            'fdr_by': 'Benjamini-Yekutieli FDR校正'
        }
        
        self.logger = logging.getLogger(__name__)
        
        if self.verbose:
            self._print_initialization_info()
    
    def _print_initialization_info(self) -> None:
        """打印初始化信息"""
        print("\n" + "="*60)
        print("📊 增强统计分析器初始化")
        print("="*60)
        print(f"显著性水平: α = {self.alpha}")
        print(f"多重比较校正: {self.correction_methods.get(self.correction_method, self.correction_method)}")
        print(f"效应量方法: {', '.join(self.effect_size_methods)}")
        print(f"自动检验选择: {'启用' if self.auto_test_selection else '禁用'}")
        print("="*60 + "\n")
    
    def compare_groups(self, 
                      data: Dict[str, List[float]], 
                      metric_name: str = "性能指标",
                      paired: bool = False) -> Dict[str, Any]:
        """
        比较多个组的统计差异
        
        参数：
        - data: 数据字典，键为组名，值为数据列表
        - metric_name: 指标名称
        - paired: 是否为配对数据
        
        返回：
        - 完整的统计比较结果
        """
        if len(data) < 2:
            raise ValueError("至少需要两个组进行比较")
        
        # 数据预处理和验证
        processed_data = self._preprocess_data(data)
        data_summary = self._summarize_data(processed_data, metric_name)
        
        # 假设检验
        assumptions = self._test_assumptions(processed_data)
        
        # 选择合适的统计检验
        test_method = self._select_test_method(processed_data, assumptions, paired)
        
        # 执行统计检验
        if len(processed_data) == 2:
            # 两组比较
            results = self._compare_two_groups(processed_data, test_method, paired)
        else:
            # 多组比较
            results = self._compare_multiple_groups(processed_data, test_method)
        
        # 计算效应量
        effect_sizes = self._calculate_effect_sizes(processed_data)
        
        # 生成综合报告
        comprehensive_report = {
            'metric_name': metric_name,
            'data_summary': data_summary,
            'assumptions': assumptions,
            'test_method': test_method,
            'statistical_results': results,
            'effect_sizes': effect_sizes,
            'interpretation': self._interpret_results(results, effect_sizes),
            'recommendations': self._generate_recommendations(results, assumptions, effect_sizes)
        }
        
        if self.verbose:
            self._print_comparison_report(comprehensive_report)
        
        return comprehensive_report
    
    def _preprocess_data(self, data: Dict[str, List[float]]) -> Dict[str, np.ndarray]:
        """预处理数据"""
        processed = {}
        
        for group_name, values in data.items():
            # 转换为numpy数组
            arr = np.array(values, dtype=float)
            
            # 移除NaN值
            arr = arr[~np.isnan(arr)]
            
            if len(arr) == 0:
                self.logger.warning(f"组 '{group_name}' 没有有效数据")
                continue
                
            # 异常值检测（使用IQR方法）
            q1, q3 = np.percentile(arr, [25, 75])
            iqr = q3 - q1
            lower_bound = q1 - 1.5 * iqr
            upper_bound = q3 + 1.5 * iqr
            
            outliers = (arr < lower_bound) | (arr > upper_bound)
            outlier_count = np.sum(outliers)
            
            if outlier_count > 0:
                self.logger.info(f"组 '{group_name}' 检测到 {outlier_count} 个异常值")
                
            processed[group_name] = arr
            
        return processed
    
    def _summarize_data(self, data: Dict[str, np.ndarray], metric_name: str) -> Dict[str, Any]:
        """生成数据摘要"""
        summary = {
            'metric_name': metric_name,
            'groups': {},
            'overall': {}
        }
        
        all_values = []
        
        for group_name, values in data.items():
            group_summary = {
                'n': len(values),
                'mean': np.mean(values),
                'std': np.std(values, ddof=1),
                'median': np.median(values),
                'min': np.min(values),
                'max': np.max(values),
                'q25': np.percentile(values, 25),
                'q75': np.percentile(values, 75),
                'skewness': stats.skew(values),
                'kurtosis': stats.kurtosis(values)
            }
            
            # 计算置信区间
            if len(values) > 1:
                ci = stats.t.interval(
                    1 - self.alpha, 
                    len(values) - 1,
                    loc=group_summary['mean'],
                    scale=stats.sem(values)
                )
                group_summary['ci_lower'] = ci[0]
                group_summary['ci_upper'] = ci[1]
            else:
                group_summary['ci_lower'] = group_summary['mean']
                group_summary['ci_upper'] = group_summary['mean']
            
            summary['groups'][group_name] = group_summary
            all_values.extend(values)
        
        # 整体统计
        if all_values:
            all_values = np.array(all_values)
            summary['overall'] = {
                'total_n': len(all_values),
                'overall_mean': np.mean(all_values),
                'overall_std': np.std(all_values, ddof=1),
                'between_group_variance': self._calculate_between_group_variance(data),
                'within_group_variance': self._calculate_within_group_variance(data)
            }
        
        return summary
    
    def _calculate_between_group_variance(self, data: Dict[str, np.ndarray]) -> float:
        """计算组间方差"""
        group_means = [np.mean(values) for values in data.values()]
        group_sizes = [len(values) for values in data.values()]
        
        overall_mean = np.mean([val for values in data.values() for val in values])
        
        between_var = sum(
            n * (mean - overall_mean) ** 2 
            for n, mean in zip(group_sizes, group_means)
        ) / (len(data) - 1)
        
        return between_var
    
    def _calculate_within_group_variance(self, data: Dict[str, np.ndarray]) -> float:
        """计算组内方差"""
        total_ss = 0
        total_df = 0
        
        for values in data.values():
            if len(values) > 1:
                ss = np.sum((values - np.mean(values)) ** 2)
                df = len(values) - 1
                total_ss += ss
                total_df += df
        
        return total_ss / total_df if total_df > 0 else 0
    
    def _test_assumptions(self, data: Dict[str, np.ndarray]) -> Dict[str, Any]:
        """检验统计假设"""
        assumptions = {
            'normality': {},
            'homogeneity': {},
            'independence': True,  # 假设数据独立
            'sample_sizes': {}
        }
        
        # 正态性检验
        for group_name, values in data.items():
            if len(values) >= 3:  # Shapiro-Wilk检验至少需要3个样本
                stat, p_value = shapiro(values)
                assumptions['normality'][group_name] = {
                    'statistic': stat,
                    'p_value': p_value,
                    'is_normal': p_value > self.alpha
                }
            else:
                assumptions['normality'][group_name] = {
                    'statistic': None,
                    'p_value': None,
                    'is_normal': None,
                    'note': '样本量不足，无法进行正态性检验'
                }
        
        # 方差齐性检验（Levene检验）
        if len(data) >= 2:
            values_list = [values for values in data.values() if len(values) >= 2]
            if len(values_list) >= 2:
                try:
                    stat, p_value = levene(*values_list)
                    assumptions['homogeneity'] = {
                        'test': 'Levene',
                        'statistic': stat,
                        'p_value': p_value,
                        'homogeneous': p_value > self.alpha
                    }
                except Exception as e:
                    assumptions['homogeneity'] = {
                        'test': 'Levene',
                        'error': str(e),
                        'homogeneous': None
                    }
        
        # 样本量检查
        for group_name, values in data.items():
            assumptions['sample_sizes'][group_name] = {
                'n': len(values),
                'adequate': len(values) >= 5,  # 最小样本量建议
                'power_adequate': len(values) >= 20  # 足够功效的样本量
            }
        
        return assumptions
    
    def _select_test_method(self, 
                           data: Dict[str, np.ndarray], 
                           assumptions: Dict[str, Any],
                           paired: bool) -> str:
        """选择合适的统计检验方法"""
        if not self.auto_test_selection:
            # 如果不自动选择，使用默认方法
            if len(data) == 2:
                return 'ttest_rel' if paired else 'ttest_ind'
            else:
                return 'anova'
        
        # 检查样本量
        min_sample_size = min(len(values) for values in data.values())
        
        # 检查正态性
        all_normal = all(
            result.get('is_normal', False) 
            for result in assumptions['normality'].values()
            if result.get('is_normal') is not None
        )
        
        # 检查方差齐性
        homogeneous = assumptions['homogeneity'].get('homogeneous', True)
        
        if len(data) == 2:
            # 两组比较
            if paired:
                if all_normal and min_sample_size >= 5:
                    return 'ttest_rel'
                else:
                    return 'wilcoxon'
            else:
                if all_normal and homogeneous and min_sample_size >= 5:
                    return 'ttest_ind'
                else:
                    return 'mannwhitneyu'
        else:
            # 多组比较
            if all_normal and homogeneous and min_sample_size >= 5:
                return 'anova'
            else:
                return 'kruskal'
    
    def _compare_two_groups(self, 
                           data: Dict[str, np.ndarray], 
                           test_method: str,
                           paired: bool) -> Dict[str, Any]:
        """比较两个组"""
        group_names = list(data.keys())
        group1_data = data[group_names[0]]
        group2_data = data[group_names[1]]
        
        results = {
            'test_method': test_method,
            'test_description': self.supported_tests.get(test_method, test_method),
            'groups': group_names,
            'paired': paired
        }
        
        try:
            if test_method == 'ttest_ind':
                stat, p_value = ttest_ind(group1_data, group2_data)
                results.update({
                    'statistic': stat,
                    'p_value': p_value,
                    'degrees_of_freedom': len(group1_data) + len(group2_data) - 2
                })
                
            elif test_method == 'ttest_rel':
                if len(group1_data) != len(group2_data):
                    raise ValueError("配对t检验要求两组数据长度相同")
                stat, p_value = ttest_rel(group1_data, group2_data)
                results.update({
                    'statistic': stat,
                    'p_value': p_value,
                    'degrees_of_freedom': len(group1_data) - 1
                })
                
            elif test_method == 'wilcoxon':
                if len(group1_data) != len(group2_data):
                    raise ValueError("Wilcoxon检验要求两组数据长度相同")
                stat, p_value = wilcoxon(group1_data, group2_data)
                results.update({
                    'statistic': stat,
                    'p_value': p_value
                })
                
            elif test_method == 'mannwhitneyu':
                stat, p_value = mannwhitneyu(group1_data, group2_data, alternative='two-sided')
                results.update({
                    'statistic': stat,
                    'p_value': p_value
                })
            
            # 添加显著性判断
            results['significant'] = p_value < self.alpha
            results['significance_level'] = self._get_significance_level(p_value)
            
        except Exception as e:
            results['error'] = str(e)
            results['significant'] = None
            
        return results
    
    def _compare_multiple_groups(self, 
                                data: Dict[str, np.ndarray], 
                                test_method: str) -> Dict[str, Any]:
        """比较多个组"""
        group_names = list(data.keys())
        values_list = [data[name] for name in group_names]
        
        results = {
            'test_method': test_method,
            'test_description': self.supported_tests.get(test_method, test_method),
            'groups': group_names,
            'num_groups': len(group_names)
        }
        
        try:
            if test_method == 'anova':
                stat, p_value = stats.f_oneway(*values_list)
                results.update({
                    'f_statistic': stat,
                    'p_value': p_value,
                    'degrees_of_freedom_between': len(group_names) - 1,
                    'degrees_of_freedom_within': sum(len(v) for v in values_list) - len(group_names)
                })
                
            elif test_method == 'kruskal':
                stat, p_value = kruskal(*values_list)
                results.update({
                    'h_statistic': stat,
                    'p_value': p_value,
                    'degrees_of_freedom': len(group_names) - 1
                })
            
            # 添加显著性判断
            results['significant'] = p_value < self.alpha
            results['significance_level'] = self._get_significance_level(p_value)
            
            # 如果显著，进行事后检验
            if results['significant']:
                results['post_hoc'] = self._perform_post_hoc_tests(data, test_method)
                
        except Exception as e:
            results['error'] = str(e)
            results['significant'] = None
            
        return results
    
    def _perform_post_hoc_tests(self, 
                               data: Dict[str, np.ndarray], 
                               omnibus_test: str) -> Dict[str, Any]:
        """执行事后检验"""
        group_names = list(data.keys())
        pairwise_results = {}
        p_values = []
        
        # 执行所有两两比较
        for i, group1 in enumerate(group_names):
            for j, group2 in enumerate(group_names[i+1:], i+1):
                pair_key = f"{group1} vs {group2}"
                
                # 选择合适的两两比较方法
                if omnibus_test == 'anova':
                    stat, p_val = ttest_ind(data[group1], data[group2])
                else:  # kruskal
                    stat, p_val = mannwhitneyu(data[group1], data[group2], alternative='two-sided')
                
                pairwise_results[pair_key] = {
                    'statistic': stat,
                    'p_value': p_val,
                    'significant_uncorrected': p_val < self.alpha
                }
                p_values.append(p_val)
        
        # 多重比较校正
        corrected_p_values = self._apply_multiple_comparison_correction(p_values)
        
        # 更新结果
        for i, (pair_key, result) in enumerate(pairwise_results.items()):
            result['p_value_corrected'] = corrected_p_values[i]
            result['significant_corrected'] = corrected_p_values[i] < self.alpha
        
        return {
            'method': f"两两比较 + {self.correction_methods.get(self.correction_method, self.correction_method)}",
            'pairwise_comparisons': pairwise_results,
            'correction_method': self.correction_method,
            'family_wise_error_rate': self.alpha
        }
    
    def _apply_multiple_comparison_correction(self, p_values: List[float]) -> List[float]:
        """应用多重比较校正"""
        p_array = np.array(p_values)
        
        if self.correction_method == 'bonferroni':
            return np.minimum(p_array * len(p_values), 1.0).tolist()
            
        elif self.correction_method == 'holm':
            # Holm校正
            sorted_indices = np.argsort(p_array)
            sorted_p = p_array[sorted_indices]
            n = len(p_values)
            
            corrected = np.zeros_like(p_array)
            for i, idx in enumerate(sorted_indices):
                corrected[idx] = min(sorted_p[i] * (n - i), 1.0)
                
            # 确保单调性
            for i in range(1, len(sorted_indices)):
                idx = sorted_indices[i]
                prev_idx = sorted_indices[i-1]
                corrected[idx] = max(corrected[idx], corrected[prev_idx])
                
            return corrected.tolist()
            
        elif self.correction_method in ['fdr_bh', 'fdr_by']:
            # FDR校正
            from statsmodels.stats.multitest import multipletests
            method = 'fdr_bh' if self.correction_method == 'fdr_bh' else 'fdr_by'
            _, corrected_p, _, _ = multipletests(p_values, alpha=self.alpha, method=method)
            return corrected_p.tolist()
            
        else:
            # 不校正
            return p_values
    
    def _calculate_effect_sizes(self, data: Dict[str, np.ndarray]) -> Dict[str, Any]:
        """计算效应量"""
        effect_sizes = {}
        group_names = list(data.keys())
        
        if len(data) == 2:
            # 两组比较的效应量
            group1_data = data[group_names[0]]
            group2_data = data[group_names[1]]
            
            for method in self.effect_size_methods:
                if method == 'cohens_d':
                    effect_sizes['cohens_d'] = self._calculate_cohens_d(group1_data, group2_data)
                elif method == 'hedges_g':
                    effect_sizes['hedges_g'] = self._calculate_hedges_g(group1_data, group2_data)
                elif method == 'cliffs_delta':
                    effect_sizes['cliffs_delta'] = self._calculate_cliffs_delta(group1_data, group2_data)
        
        else:
            # 多组比较的效应量
            if 'eta_squared' in self.effect_size_methods:
                effect_sizes['eta_squared'] = self._calculate_eta_squared(data)
            if 'omega_squared' in self.effect_size_methods:
                effect_sizes['omega_squared'] = self._calculate_omega_squared(data)
        
        return effect_sizes
    
    def _calculate_cohens_d(self, group1: np.ndarray, group2: np.ndarray) -> Dict[str, float]:
        """计算Cohen's d"""
        mean1, mean2 = np.mean(group1), np.mean(group2)
        std1, std2 = np.std(group1, ddof=1), np.std(group2, ddof=1)
        n1, n2 = len(group1), len(group2)
        
        # 合并标准差
        pooled_std = np.sqrt(((n1 - 1) * std1**2 + (n2 - 1) * std2**2) / (n1 + n2 - 2))
        
        d = (mean1 - mean2) / pooled_std
        
        return {
            'value': d,
            'magnitude': self._interpret_cohens_d(abs(d)),
            'interpretation': f"{'大' if abs(d) >= 0.8 else '中' if abs(d) >= 0.5 else '小'}效应量"
        }
    
    def _calculate_hedges_g(self, group1: np.ndarray, group2: np.ndarray) -> Dict[str, float]:
        """计算Hedges' g（偏差校正的Cohen's d）"""
        cohens_d = self._calculate_cohens_d(group1, group2)['value']
        n1, n2 = len(group1), len(group2)
        
        # 偏差校正因子
        correction_factor = 1 - (3 / (4 * (n1 + n2) - 9))
        g = cohens_d * correction_factor
        
        return {
            'value': g,
            'magnitude': self._interpret_cohens_d(abs(g)),  # 使用相同的解释标准
            'interpretation': f"{'大' if abs(g) >= 0.8 else '中' if abs(g) >= 0.5 else '小'}效应量（偏差校正）"
        }
    
    def _calculate_cliffs_delta(self, group1: np.ndarray, group2: np.ndarray) -> Dict[str, float]:
        """计算Cliff's delta（非参数效应量）"""
        n1, n2 = len(group1), len(group2)
        
        # 计算所有配对比较
        greater = 0
        less = 0
        
        for x1 in group1:
            for x2 in group2:
                if x1 > x2:
                    greater += 1
                elif x1 < x2:
                    less += 1
        
        delta = (greater - less) / (n1 * n2)
        
        return {
            'value': delta,
            'magnitude': self._interpret_cliffs_delta(abs(delta)),
            'interpretation': f"{'大' if abs(delta) >= 0.474 else '中' if abs(delta) >= 0.33 else '小'}效应量（非参数）"
        }
    
    def _interpret_cohens_d(self, d: float) -> str:
        """解释Cohen's d的大小"""
        if d < 0.2:
            return "微小"
        elif d < 0.5:
            return "小"
        elif d < 0.8:
            return "中等"
        else:
            return "大"
    
    def _interpret_cliffs_delta(self, delta: float) -> str:
        """解释Cliff's delta的大小"""
        if delta < 0.147:
            return "微小"
        elif delta < 0.33:
            return "小"
        elif delta < 0.474:
            return "中等"
        else:
            return "大"
    
    def _get_significance_level(self, p_value: float) -> str:
        """获取显著性水平描述"""
        if p_value < 0.001:
            return "极显著 (p < 0.001)"
        elif p_value < 0.01:
            return "非常显著 (p < 0.01)"
        elif p_value < 0.05:
            return "显著 (p < 0.05)"
        elif p_value < 0.1:
            return "边缘显著 (p < 0.1)"
        else:
            return "不显著 (p ≥ 0.1)"
    
    def _interpret_results(self, 
                          results: Dict[str, Any], 
                          effect_sizes: Dict[str, Any]) -> Dict[str, str]:
        """解释统计结果"""
        interpretation = {}
        
        # 显著性解释
        if results.get('significant'):
            interpretation['significance'] = f"结果在α = {self.alpha}水平下显著"
        else:
            interpretation['significance'] = f"结果在α = {self.alpha}水平下不显著"
        
        # 效应量解释
        if effect_sizes:
            effect_interpretations = []
            for effect_name, effect_data in effect_sizes.items():
                if isinstance(effect_data, dict) and 'interpretation' in effect_data:
                    effect_interpretations.append(f"{effect_name}: {effect_data['interpretation']}")
            
            if effect_interpretations:
                interpretation['effect_size'] = "; ".join(effect_interpretations)
        
        # 实际意义解释
        if results.get('significant') and effect_sizes:
            # 检查是否有大效应量
            has_large_effect = any(
                isinstance(effect_data, dict) and 
                effect_data.get('magnitude') in ['大', '中等']
                for effect_data in effect_sizes.values()
            )
            
            if has_large_effect:
                interpretation['practical_significance'] = "结果具有统计显著性和实际意义"
            else:
                interpretation['practical_significance'] = "结果具有统计显著性但实际意义有限"
        elif results.get('significant'):
            interpretation['practical_significance'] = "结果具有统计显著性，但需要考虑效应量"
        else:
            interpretation['practical_significance'] = "结果无统计显著性"
        
        return interpretation
    
    def _generate_recommendations(self, 
                                 results: Dict[str, Any], 
                                 assumptions: Dict[str, Any],
                                 effect_sizes: Dict[str, Any]) -> List[str]:
        """生成建议"""
        recommendations = []
        
        # 样本量建议
        min_n = min(
            size_info['n'] 
            for size_info in assumptions['sample_sizes'].values()
        )
        
        if min_n < 20:
            recommendations.append(f"样本量较小(最小n={min_n})，建议增加样本量以提高检验功效")
        
        # 假设违反建议
        normality_violated = any(
            not result.get('is_normal', True)
            for result in assumptions['normality'].values()
            if result.get('is_normal') is not None
        )
        
        if normality_violated:
            recommendations.append("正态性假设违反，建议使用非参数检验或数据变换")
        
        homogeneity_violated = not assumptions['homogeneity'].get('homogeneous', True)
        if homogeneity_violated:
            recommendations.append("方差齐性假设违反，建议使用Welch's t检验或非参数检验")
        
        # 效应量建议
        if effect_sizes:
            small_effects = [
                name for name, data in effect_sizes.items()
                if isinstance(data, dict) and data.get('magnitude') in ['微小', '小']
            ]
            
            if small_effects:
                recommendations.append("检测到小效应量，建议增加样本量或考虑实际意义")
        
        # 多重比较建议
        if results.get('post_hoc'):
            recommendations.append(f"已应用{self.correction_method}多重比较校正，注意解释校正后的p值")
        
        if len(recommendations) == 0:
            recommendations.append("统计分析结果可靠，无特殊建议")
        
        return recommendations
    
    def _print_comparison_report(self, report: Dict[str, Any]) -> None:
        """打印比较报告"""
        print("\n" + "="*80)
        print(f"📊 {report['metric_name']} 统计比较报告")
        print("="*80)
        
        # 数据摘要
        print("\n📈 数据摘要:")
        for group_name, summary in report['data_summary']['groups'].items():
            print(f"  {group_name}: n={summary['n']}, "
                  f"M={summary['mean']:.4f}, SD={summary['std']:.4f}, "
                  f"95%CI=[{summary['ci_lower']:.4f}, {summary['ci_upper']:.4f}]")
        
        # 统计检验结果
        print(f"\n🔬 统计检验: {report['statistical_results']['test_description']}")
        results = report['statistical_results']
        
        if 'error' not in results:
            if 'statistic' in results:
                print(f"  统计量: {results['statistic']:.4f}")
            if 'f_statistic' in results:
                print(f"  F统计量: {results['f_statistic']:.4f}")
            if 'h_statistic' in results:
                print(f"  H统计量: {results['h_statistic']:.4f}")
            
            print(f"  p值: {results['p_value']:.6f}")
            print(f"  显著性: {results['significance_level']}")
        else:
            print(f"  错误: {results['error']}")
        
        # 效应量
        if report['effect_sizes']:
            print("\n📏 效应量:")
            for effect_name, effect_data in report['effect_sizes'].items():
                if isinstance(effect_data, dict):
                    print(f"  {effect_name}: {effect_data['value']:.4f} ({effect_data['interpretation']})")
        
        # 解释
        print("\n💡 结果解释:")
        for key, interpretation in report['interpretation'].items():
            print(f"  {key}: {interpretation}")
        
        # 建议
        print("\n🎯 建议:")
        for i, recommendation in enumerate(report['recommendations'], 1):
            print(f"  {i}. {recommendation}")
        
        print("="*80 + "\n")


def create_enhanced_statistical_analyzer(config: Dict[str, Any]) -> EnhancedStatisticalAnalyzer:
    """
    便捷函数：创建增强统计分析器
    
    参数：
    - config: 配置字典
    
    返回：
    - 配置好的EnhancedStatisticalAnalyzer实例
    """
    # 提取统计分析配置
    stats_config = config.get('statistical_analysis', {})
    
    analyzer = EnhancedStatisticalAnalyzer(
        alpha=stats_config.get('alpha', 0.05),
        correction_method=stats_config.get('correction_method', 'holm'),
        effect_size_methods=stats_config.get('effect_size_methods', ['cohens_d', 'hedges_g']),
        auto_test_selection=stats_config.get('auto_test_selection', True),
        verbose=stats_config.get('verbose', True)
    )
    
    return analyzer
