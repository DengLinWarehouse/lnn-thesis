"""
增强再生管理器 - 集成自适应控制和内存安全机制
参考文档：生命神经网络技术文档2.0.md 第3.2节 - 准确率指导的智能进化

功能：
1. 集成AdaptiveRegenerationController和MemorySafeRegrowth
2. 为现有LNN系统提供增强的再生管理
3. 支持多层协调的再生策略
4. 提供训练过程中的实时监控和调整

作者：Aether Code
创建日期：2025年9月12日
"""

import torch
import torch.nn as nn
from typing import Dict, List, Tuple, Optional, Any
import logging
import time
from collections import defaultdict

from .adaptive_regeneration_controller import AdaptiveRegenerationController, MemorySafeRegrowth

class EnhancedRegenerationManager:
    """
    增强再生管理器
    
    核心功能：
    - 集成自适应再生控制和内存安全机制
    - 为多个LNN层提供协调的再生管理
    - 实时监控训练稳定性和内存使用
    - 提供详细的再生统计和建议
    
    输入参数：
    - base_config (dict): 基础再生配置
    - memory_threshold_gb (float): 内存阈值，默认8.0GB
    - enable_adaptive_control (bool): 是否启用自适应控制，默认True
    - enable_memory_safety (bool): 是否启用内存安全，默认True
    
    输出结果：
    - 优化的再生参数
    - 训练稳定性报告
    - 内存使用统计
    - 性能优化建议
    
    异常情况：
    - 训练不稳定时：自动降低再生比例
    - 内存不足时：减少再生数量
    - 系统异常时：触发保护模式
    """
    
    def __init__(self,
                 base_config: Dict = None,
                 memory_threshold_gb: float = 8.0,
                 enable_adaptive_control: bool = True,
                 enable_memory_safety: bool = True):
        
        # 基础配置
        self.base_config = base_config or self._get_default_config()
        self.enable_adaptive_control = enable_adaptive_control
        self.enable_memory_safety = enable_memory_safety
        
        # 初始化控制器
        if enable_adaptive_control:
            self.adaptive_controller = AdaptiveRegenerationController(
                base_fraction=self.base_config.get('per_layer_fraction', 0.05),
                max_fraction=self.base_config.get('max_fraction', 0.15),
                min_fraction=self.base_config.get('min_fraction', 0.01)
            )
        else:
            self.adaptive_controller = None
            
        if enable_memory_safety:
            self.memory_manager = MemorySafeRegrowth(
                memory_threshold_gb=memory_threshold_gb,
                safety_margin=0.2
            )
        else:
            self.memory_manager = None
            
        # 状态跟踪
        self.layer_stats = defaultdict(dict)
        self.global_stats = {
            'total_regenerations': 0,
            'total_neurons_added': 0,
            'total_neurons_removed': 0,
            'stability_alerts': 0,
            'memory_alerts': 0
        }
        
        # 历史记录
        self.regeneration_history = []
        self.performance_history = []
        
        self.logger = logging.getLogger(__name__)
        
    def _get_default_config(self) -> Dict:
        """获取默认配置"""
        return {
            'per_layer_fraction': 0.05,
            'max_fraction': 0.15,
            'min_fraction': 0.01,
            'strategy': 'targeted',
            'input_bias_gamma': 1.5,
            'init_scale': 1.0,
            'birth_life': 'auto'
        }
    
    def update_training_metrics(self, metrics: Dict) -> None:
        """
        更新训练指标
        
        参数：
        - metrics: 训练指标字典，包含loss, accuracy, gradient_norm等
        """
        if self.adaptive_controller:
            self.adaptive_controller.update_metrics(metrics)
            
        # 记录性能历史
        self.performance_history.append({
            'timestamp': time.time(),
            'metrics': metrics.copy()
        })
        
        # 保持历史记录长度
        if len(self.performance_history) > 1000:
            self.performance_history = self.performance_history[-500:]
    
    def get_regeneration_config(self, layer_name: str, current_alive_count: int) -> Dict:
        """
        获取指定层的再生配置
        
        参数：
        - layer_name: 层名称
        - current_alive_count: 当前存活神经元数量
        
        返回：
        - 优化后的再生配置字典
        """
        config = self.base_config.copy()
        
        # 自适应调整再生比例
        if self.adaptive_controller:
            adaptive_fraction = self.adaptive_controller.adjust_regeneration_fraction()
            config['per_layer_fraction'] = adaptive_fraction
            
        # 计算目标再生数量
        target_regrow_count = max(1, int(current_alive_count * config['per_layer_fraction']))
        
        # 内存安全检查
        if self.memory_manager:
            safe_count, reason = self.memory_manager.safe_regrow_neurons(
                layer_name, target_regrow_count
            )
            if safe_count != target_regrow_count:
                config['actual_regrow_count'] = safe_count
                config['adjustment_reason'] = reason
                self.global_stats['memory_alerts'] += 1
            else:
                config['actual_regrow_count'] = target_regrow_count
                config['adjustment_reason'] = "正常再生"
        else:
            config['actual_regrow_count'] = target_regrow_count
            config['adjustment_reason'] = "未启用内存安全检查"
            
        # 更新层统计
        self.layer_stats[layer_name].update({
            'last_regrow_count': config['actual_regrow_count'],
            'last_update_time': time.time(),
            'total_regenerations': self.layer_stats[layer_name].get('total_regenerations', 0) + 1
        })
        
        return config
    
    def execute_regeneration(self, 
                           layer: nn.Module, 
                           layer_name: str,
                           alive_indices: torch.Tensor,
                           dead_indices: torch.Tensor) -> Dict:
        """
        执行增强的再生操作
        
        参数：
        - layer: 要进行再生的层
        - layer_name: 层名称
        - alive_indices: 存活神经元索引
        - dead_indices: 死亡神经元索引
        
        返回：
        - 再生操作结果统计
        """
        start_time = time.time()
        
        # 获取再生配置
        config = self.get_regeneration_config(layer_name, len(alive_indices))
        regrow_count = config['actual_regrow_count']
        
        # 执行再生（调用原有的再生方法）
        if hasattr(layer, 'grow_out'):
            try:
                # 使用增强配置执行再生
                growth_result = layer.grow_out(
                    regrow_count,
                    strategy=config.get('strategy', 'targeted'),
                    input_bias_gamma=config.get('input_bias_gamma', 1.5),
                    init_scale=config.get('init_scale', 1.0),
                    birth_life=config.get('birth_life', 'auto')
                )
                
                success = True
                error_msg = None
                
            except Exception as e:
                self.logger.error(f"层 {layer_name} 再生失败: {e}")
                growth_result = {'actual_added': 0}
                success = False
                error_msg = str(e)
        else:
            self.logger.warning(f"层 {layer_name} 不支持再生操作")
            growth_result = {'actual_added': 0}
            success = False
            error_msg = "层不支持再生操作"
        
        # 统计结果
        execution_time = time.time() - start_time
        actual_added = growth_result.get('actual_added', 0)
        
        result = {
            'layer_name': layer_name,
            'target_regrow_count': regrow_count,
            'actual_added': actual_added,
            'dead_count': len(dead_indices),
            'alive_count_before': len(alive_indices),
            'alive_count_after': len(alive_indices) + actual_added,
            'execution_time': execution_time,
            'success': success,
            'error_message': error_msg,
            'adjustment_reason': config['adjustment_reason'],
            'timestamp': time.time()
        }
        
        # 更新全局统计
        self.global_stats['total_regenerations'] += 1
        self.global_stats['total_neurons_added'] += actual_added
        self.global_stats['total_neurons_removed'] += len(dead_indices)
        
        # 记录再生历史
        self.regeneration_history.append(result)
        
        # 保持历史记录长度
        if len(self.regeneration_history) > 500:
            self.regeneration_history = self.regeneration_history[-250:]
            
        # 日志记录
        if success:
            self.logger.info(
                f"层 {layer_name} 再生完成: 目标{regrow_count}, 实际{actual_added}, "
                f"原因: {config['adjustment_reason']}, 耗时: {execution_time:.3f}s"
            )
        else:
            self.logger.error(
                f"层 {layer_name} 再生失败: {error_msg}"
            )
            
        return result
    
    def get_comprehensive_report(self) -> Dict:
        """
        获取综合状态报告
        
        返回：
        - 包含自适应控制、内存管理、再生统计等的综合报告
        """
        report = {
            'timestamp': time.time(),
            'global_stats': self.global_stats.copy(),
            'layer_stats': dict(self.layer_stats),
            'recent_regenerations': self.regeneration_history[-10:] if self.regeneration_history else [],
        }
        
        # 自适应控制状态
        if self.adaptive_controller:
            report['adaptive_control'] = self.adaptive_controller.get_status_report()
        
        # 内存管理状态
        if self.memory_manager:
            report['memory_management'] = self.memory_manager.get_memory_report()
            
        # 性能分析
        report['performance_analysis'] = self._analyze_performance()
        
        # 优化建议
        report['recommendations'] = self._generate_comprehensive_recommendations()
        
        return report
    
    def _analyze_performance(self) -> Dict:
        """分析再生性能"""
        if not self.regeneration_history:
            return {'status': '暂无数据'}
            
        recent_regenerations = self.regeneration_history[-20:]
        
        # 成功率统计
        success_count = sum(1 for r in recent_regenerations if r['success'])
        success_rate = success_count / len(recent_regenerations)
        
        # 平均执行时间
        execution_times = [r['execution_time'] for r in recent_regenerations if r['success']]
        avg_execution_time = sum(execution_times) / len(execution_times) if execution_times else 0
        
        # 再生效率（实际添加/目标添加）
        efficiency_ratios = []
        for r in recent_regenerations:
            if r['success'] and r['target_regrow_count'] > 0:
                efficiency = r['actual_added'] / r['target_regrow_count']
                efficiency_ratios.append(efficiency)
        
        avg_efficiency = sum(efficiency_ratios) / len(efficiency_ratios) if efficiency_ratios else 0
        
        return {
            'success_rate': success_rate,
            'avg_execution_time': avg_execution_time,
            'avg_efficiency': avg_efficiency,
            'total_operations': len(recent_regenerations),
            'recent_trend': self._get_regeneration_trend()
        }
    
    def _get_regeneration_trend(self) -> str:
        """获取再生趋势"""
        if len(self.regeneration_history) < 5:
            return "数据不足"
            
        recent_success = [r['success'] for r in self.regeneration_history[-5:]]
        success_rate = sum(recent_success) / len(recent_success)
        
        if success_rate >= 0.8:
            return "良好"
        elif success_rate >= 0.6:
            return "一般"
        else:
            return "需要关注"
    
    def _generate_comprehensive_recommendations(self) -> List[str]:
        """生成综合优化建议"""
        recommendations = []
        
        # 自适应控制建议
        if self.adaptive_controller:
            adaptive_recs = self.adaptive_controller.get_status_report().get('recommendations', [])
            recommendations.extend(adaptive_recs)
        
        # 内存管理建议
        if self.memory_manager:
            memory_recs = self.memory_manager.get_memory_report().get('recommendations', [])
            recommendations.extend(memory_recs)
        
        # 再生性能建议
        performance = self._analyze_performance()
        if performance.get('success_rate', 1.0) < 0.8:
            recommendations.append("再生成功率较低，建议检查层配置和内存使用")
            
        if performance.get('avg_efficiency', 1.0) < 0.7:
            recommendations.append("再生效率较低，建议优化再生策略参数")
            
        # 全局统计建议
        if self.global_stats['memory_alerts'] > self.global_stats['total_regenerations'] * 0.3:
            recommendations.append("内存警告频繁，建议增加系统内存或降低模型复杂度")
            
        if len(recommendations) == 0:
            recommendations.append("✅ 增强再生管理运行正常")
            
        return recommendations
    
    def cleanup(self) -> None:
        """清理资源"""
        if self.memory_manager:
            self.memory_manager.cleanup_memory()
            
        # 清理历史记录
        self.regeneration_history.clear()
        self.performance_history.clear()
        self.layer_stats.clear()
        
        self.logger.info("增强再生管理器资源清理完成")
    
    def export_statistics(self, filepath: str) -> None:
        """导出统计数据到文件"""
        import json
        
        export_data = {
            'global_stats': self.global_stats,
            'layer_stats': dict(self.layer_stats),
            'regeneration_history': self.regeneration_history,
            'comprehensive_report': self.get_comprehensive_report()
        }
        
        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(export_data, f, indent=2, ensure_ascii=False, default=str)
            self.logger.info(f"统计数据已导出到: {filepath}")
        except Exception as e:
            self.logger.error(f"导出统计数据失败: {e}")


def create_enhanced_regeneration_manager(config: Dict) -> EnhancedRegenerationManager:
    """
    便捷函数：创建增强再生管理器
    
    参数：
    - config: 配置字典，包含再生相关配置
    
    返回：
    - 配置好的EnhancedRegenerationManager实例
    """
    # 提取相关配置
    base_config = config.get('lnn', {}).get('regrow', {})
    memory_threshold = config.get('system', {}).get('memory_threshold_gb', 8.0)
    
    # 检查是否启用增强功能
    enable_adaptive = config.get('lnn', {}).get('enhanced_regeneration', {}).get('adaptive_control', True)
    enable_memory_safety = config.get('lnn', {}).get('enhanced_regeneration', {}).get('memory_safety', True)
    
    manager = EnhancedRegenerationManager(
        base_config=base_config,
        memory_threshold_gb=memory_threshold,
        enable_adaptive_control=enable_adaptive,
        enable_memory_safety=enable_memory_safety
    )
    
    return manager
