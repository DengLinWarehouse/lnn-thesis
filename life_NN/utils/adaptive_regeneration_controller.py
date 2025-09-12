"""
自适应再生控制器 - 解决极端再生比例下的训练稳定性问题
参考文档：生命神经网络技术文档2.0.md 第3.1节 - 两阶段进化策略

功能：
1. 动态调整再生比例，防止训练震荡
2. 内存安全的再生策略，防止OOM
3. 基于训练稳定性的自适应控制
4. 异常检测和自动恢复机制

作者：Aether Code
创建日期：2025年9月12日
"""

import torch
import numpy as np
import psutil
import time
from typing import Dict, List, Tuple, Optional
from collections import deque
import logging

class AdaptiveRegenerationController:
    """
    自适应再生控制器
    
    核心功能：
    - 基于训练稳定性动态调整再生比例
    - 防止极端再生比例导致的训练震荡
    - 提供多种稳定性评估指标
    
    输入参数：
    - base_fraction (float): 基础再生比例，默认0.05
    - max_fraction (float): 最大再生比例，默认0.15
    - stability_window (int): 稳定性评估窗口大小，默认10
    - min_fraction (float): 最小再生比例，默认0.01
    
    输出结果：
    - 动态调整的再生比例
    - 训练稳定性评分
    - 调整建议和警告信息
    
    异常情况：
    - 训练极不稳定时：降低再生比例至最小值
    - 内存不足时：减少再生数量
    - 连续异常时：触发紧急保护模式
    """
    
    def __init__(self, 
                 base_fraction: float = 0.05,
                 max_fraction: float = 0.15,
                 min_fraction: float = 0.01,
                 stability_window: int = 10):
        self.base_fraction = base_fraction
        self.max_fraction = max_fraction
        self.min_fraction = min_fraction
        self.stability_window = stability_window
        
        # 历史记录
        self.performance_history = deque(maxlen=stability_window)
        self.stability_scores = deque(maxlen=stability_window)
        self.adjustment_history = []
        
        # 状态跟踪
        self.current_fraction = base_fraction
        self.emergency_mode = False
        self.consecutive_unstable = 0
        self.last_adjustment_time = time.time()
        
        # 阈值配置
        self.stability_thresholds = {
            'excellent': 0.95,    # 优秀稳定性，可以增加再生比例
            'good': 0.85,         # 良好稳定性，保持当前比例
            'fair': 0.70,         # 一般稳定性，轻微降低比例
            'poor': 0.50,         # 较差稳定性，显著降低比例
            'critical': 0.30      # 危险稳定性，触发紧急模式
        }
        
        self.logger = logging.getLogger(__name__)
        
    def update_metrics(self, metrics: Dict) -> None:
        """
        更新训练指标
        
        参数：
        - metrics: 包含损失、准确率、梯度范数等训练指标的字典
        """
        # 验证必要指标
        required_keys = ['loss', 'accuracy', 'gradient_norm']
        missing_keys = [key for key in required_keys if key not in metrics]
        if missing_keys:
            self.logger.warning(f"缺少必要指标: {missing_keys}")
            return
            
        # 添加到历史记录
        self.performance_history.append(metrics.copy())
        
        # 计算稳定性评分
        if len(self.performance_history) >= 3:  # 至少需要3个数据点
            stability_score = self._calculate_stability_score()
            self.stability_scores.append(stability_score)
            
    def adjust_regeneration_fraction(self, force_update: bool = False) -> float:
        """
        动态调整再生比例
        
        参数：
        - force_update: 是否强制更新，忽略时间间隔限制
        
        返回：
        - 调整后的再生比例
        """
        # 检查是否需要调整（避免过于频繁的调整）
        time_since_last = time.time() - self.last_adjustment_time
        if not force_update and time_since_last < 60:  # 至少间隔1分钟
            return self.current_fraction
            
        if len(self.stability_scores) == 0:
            return self.current_fraction
            
        # 获取最新稳定性评分
        current_stability = self.stability_scores[-1]
        
        # 根据稳定性调整再生比例
        new_fraction = self._determine_new_fraction(current_stability)
        
        # 记录调整
        if new_fraction != self.current_fraction:
            adjustment_info = {
                'timestamp': time.time(),
                'old_fraction': self.current_fraction,
                'new_fraction': new_fraction,
                'stability_score': current_stability,
                'reason': self._get_adjustment_reason(current_stability)
            }
            self.adjustment_history.append(adjustment_info)
            
            self.logger.info(
                f"再生比例调整: {self.current_fraction:.4f} → {new_fraction:.4f} "
                f"(稳定性: {current_stability:.3f}, 原因: {adjustment_info['reason']})"
            )
            
        self.current_fraction = new_fraction
        self.last_adjustment_time = time.time()
        
        return self.current_fraction
    
    def _calculate_stability_score(self) -> float:
        """
        计算训练稳定性评分
        
        综合考虑：
        1. 损失方差（越小越稳定）
        2. 准确率趋势（上升趋势更稳定）
        3. 梯度范数稳定性（避免梯度爆炸/消失）
        4. 指标波动性（平滑变化更稳定）
        
        返回：
        - 稳定性评分 (0-1，越高越稳定)
        """
        if len(self.performance_history) < 3:
            return 0.5  # 数据不足时返回中等评分
            
        # 提取指标序列
        losses = [m['loss'] for m in self.performance_history]
        accuracies = [m['accuracy'] for m in self.performance_history]
        grad_norms = [m['gradient_norm'] for m in self.performance_history]
        
        # 1. 损失稳定性 (损失方差越小越好)
        loss_variance = np.var(losses)
        loss_stability = 1.0 / (1.0 + loss_variance)
        
        # 2. 准确率趋势 (上升趋势加分)
        if len(accuracies) >= 3:
            acc_trend = np.polyfit(range(len(accuracies)), accuracies, 1)[0]
            accuracy_trend_score = max(0, min(1, acc_trend * 10 + 0.5))
        else:
            accuracy_trend_score = 0.5
            
        # 3. 梯度范数稳定性
        grad_mean = np.mean(grad_norms)
        grad_std = np.std(grad_norms)
        if grad_mean > 0:
            grad_cv = grad_std / grad_mean  # 变异系数
            grad_stability = 1.0 / (1.0 + grad_cv)
        else:
            grad_stability = 0.0
            
        # 4. 整体波动性评估
        recent_losses = losses[-5:] if len(losses) >= 5 else losses
        if len(recent_losses) >= 2:
            loss_changes = [abs(recent_losses[i] - recent_losses[i-1]) 
                           for i in range(1, len(recent_losses))]
            avg_change = np.mean(loss_changes)
            volatility_score = 1.0 / (1.0 + avg_change * 10)
        else:
            volatility_score = 0.5
            
        # 综合评分 (加权平均)
        weights = {
            'loss_stability': 0.3,
            'accuracy_trend': 0.25,
            'grad_stability': 0.25,
            'volatility': 0.2
        }
        
        stability_score = (
            weights['loss_stability'] * loss_stability +
            weights['accuracy_trend'] * accuracy_trend_score +
            weights['grad_stability'] * grad_stability +
            weights['volatility'] * volatility_score
        )
        
        return min(1.0, max(0.0, stability_score))
    
    def _determine_new_fraction(self, stability_score: float) -> float:
        """
        根据稳定性评分确定新的再生比例
        
        参数：
        - stability_score: 当前稳定性评分
        
        返回：
        - 新的再生比例
        """
        if stability_score >= self.stability_thresholds['excellent']:
            # 优秀稳定性：可以适度增加再生比例
            new_fraction = min(self.current_fraction * 1.2, self.max_fraction)
            self.consecutive_unstable = 0
            
        elif stability_score >= self.stability_thresholds['good']:
            # 良好稳定性：保持当前比例或轻微增加
            new_fraction = min(self.current_fraction * 1.05, self.max_fraction)
            self.consecutive_unstable = 0
            
        elif stability_score >= self.stability_thresholds['fair']:
            # 一般稳定性：保持当前比例
            new_fraction = self.current_fraction
            self.consecutive_unstable = 0
            
        elif stability_score >= self.stability_thresholds['poor']:
            # 较差稳定性：降低再生比例
            new_fraction = max(self.current_fraction * 0.8, self.min_fraction)
            self.consecutive_unstable += 1
            
        else:
            # 危险稳定性：大幅降低再生比例或触发紧急模式
            new_fraction = max(self.current_fraction * 0.5, self.min_fraction)
            self.consecutive_unstable += 1
            
            # 连续不稳定时触发紧急模式
            if self.consecutive_unstable >= 3:
                self.emergency_mode = True
                new_fraction = self.min_fraction
                self.logger.warning("触发紧急模式：连续训练不稳定，再生比例降至最小值")
                
        return new_fraction
    
    def _get_adjustment_reason(self, stability_score: float) -> str:
        """获取调整原因的文字描述"""
        if stability_score >= self.stability_thresholds['excellent']:
            return "训练非常稳定，增加再生比例"
        elif stability_score >= self.stability_thresholds['good']:
            return "训练稳定，轻微增加再生比例"
        elif stability_score >= self.stability_thresholds['fair']:
            return "训练一般稳定，保持当前比例"
        elif stability_score >= self.stability_thresholds['poor']:
            return "训练不够稳定，降低再生比例"
        else:
            return "训练不稳定，大幅降低再生比例"
    
    def get_status_report(self) -> Dict:
        """
        获取控制器状态报告
        
        返回：
        - 包含当前状态、历史统计、建议等信息的字典
        """
        current_stability = self.stability_scores[-1] if self.stability_scores else 0.0
        
        report = {
            'current_fraction': self.current_fraction,
            'current_stability': current_stability,
            'emergency_mode': self.emergency_mode,
            'consecutive_unstable': self.consecutive_unstable,
            'total_adjustments': len(self.adjustment_history),
            'stability_trend': self._get_stability_trend(),
            'recommendations': self._generate_recommendations()
        }
        
        return report
    
    def _get_stability_trend(self) -> str:
        """获取稳定性趋势"""
        if len(self.stability_scores) < 3:
            return "数据不足"
            
        recent_scores = list(self.stability_scores)[-3:]
        if recent_scores[-1] > recent_scores[0]:
            return "改善中"
        elif recent_scores[-1] < recent_scores[0]:
            return "恶化中"
        else:
            return "稳定"
    
    def _generate_recommendations(self) -> List[str]:
        """生成优化建议"""
        recommendations = []
        
        if self.emergency_mode:
            recommendations.append("⚠️ 紧急模式激活，建议检查训练配置和数据质量")
            
        if self.consecutive_unstable > 0:
            recommendations.append(f"连续{self.consecutive_unstable}次不稳定，建议降低学习率或增加批次大小")
            
        current_stability = self.stability_scores[-1] if self.stability_scores else 0.0
        if current_stability < 0.5:
            recommendations.append("训练稳定性较差，建议检查梯度裁剪和权重初始化")
            
        if len(recommendations) == 0:
            recommendations.append("✅ 训练状态良好，继续当前配置")
            
        return recommendations
    
    def reset_emergency_mode(self) -> None:
        """重置紧急模式（当训练恢复稳定时调用）"""
        if self.emergency_mode:
            self.emergency_mode = False
            self.consecutive_unstable = 0
            self.current_fraction = self.base_fraction
            self.logger.info("紧急模式已重置，恢复正常再生控制")


class MemorySafeRegrowth:
    """
    内存安全的再生策略
    
    核心功能：
    - 监控内存使用情况
    - 动态调整再生数量防止OOM
    - 提供内存使用预测和警告
    
    输入参数：
    - memory_threshold_gb (float): 内存使用阈值（GB），默认8.0
    - safety_margin (float): 安全边际比例，默认0.2
    - min_regrow_count (int): 最小再生数量，默认1
    
    输出结果：
    - 内存安全的再生数量
    - 内存使用统计和预警
    - 优化建议
    
    异常情况：
    - 内存不足时：减少再生数量至安全范围
    - 内存泄漏检测：提供内存泄漏警告
    - 系统内存不足：触发保护机制
    """
    
    def __init__(self, 
                 memory_threshold_gb: float = 8.0,
                 safety_margin: float = 0.2,
                 min_regrow_count: int = 1):
        self.memory_threshold = memory_threshold_gb * 1024**3  # 转换为字节
        self.safety_margin = safety_margin
        self.min_regrow_count = min_regrow_count
        
        # 内存使用历史
        self.memory_history = deque(maxlen=50)
        self.peak_memory = 0
        
        self.logger = logging.getLogger(__name__)
        
    def get_memory_usage(self) -> Dict[str, float]:
        """
        获取当前内存使用情况
        
        返回：
        - GPU和CPU内存使用统计（GB）
        """
        memory_info = {}
        
        # GPU内存
        if torch.cuda.is_available():
            memory_info['gpu_allocated'] = torch.cuda.memory_allocated() / 1024**3
            memory_info['gpu_reserved'] = torch.cuda.memory_reserved() / 1024**3
            memory_info['gpu_max_allocated'] = torch.cuda.max_memory_allocated() / 1024**3
        else:
            memory_info['gpu_allocated'] = 0
            memory_info['gpu_reserved'] = 0
            memory_info['gpu_max_allocated'] = 0
            
        # CPU内存
        cpu_memory = psutil.virtual_memory()
        memory_info['cpu_used'] = cpu_memory.used / 1024**3
        memory_info['cpu_available'] = cpu_memory.available / 1024**3
        memory_info['cpu_percent'] = cpu_memory.percent
        
        # 更新历史记录
        self.memory_history.append(memory_info.copy())
        self.peak_memory = max(self.peak_memory, memory_info['gpu_allocated'])
        
        return memory_info
    
    def safe_regrow_neurons(self, 
                           layer_name: str,
                           target_regrow_count: int,
                           neuron_size_estimate: int = 1024) -> Tuple[int, str]:
        """
        内存安全的神经元再生
        
        参数：
        - layer_name: 层名称
        - target_regrow_count: 目标再生数量
        - neuron_size_estimate: 单个神经元内存估计（字节）
        
        返回：
        - (安全再生数量, 调整原因)
        """
        # 获取当前内存使用
        memory_info = self.get_memory_usage()
        current_gpu_memory = memory_info['gpu_allocated']
        
        # 计算安全阈值
        safe_threshold = self.memory_threshold * (1 - self.safety_margin)
        
        # 检查当前内存使用是否安全
        if current_gpu_memory > safe_threshold:
            # 内存使用过高，减少再生数量
            memory_usage_ratio = current_gpu_memory / safe_threshold
            reduction_factor = min(0.5, 1.0 / memory_usage_ratio)
            safe_regrow_count = max(
                self.min_regrow_count,
                int(target_regrow_count * reduction_factor)
            )
            
            reason = f"内存使用过高({current_gpu_memory:.2f}GB > {safe_threshold/1024**3:.2f}GB)，" \
                    f"再生数量从{target_regrow_count}减少到{safe_regrow_count}"
            
            self.logger.warning(f"[{layer_name}] {reason}")
            return safe_regrow_count, reason
        
        # 预测再生后的内存使用
        estimated_additional_memory = target_regrow_count * neuron_size_estimate
        predicted_memory = current_gpu_memory + estimated_additional_memory / 1024**3
        
        if predicted_memory > safe_threshold:
            # 预测内存会超限，调整再生数量
            available_memory = safe_threshold - current_gpu_memory
            max_safe_neurons = int(available_memory * 1024**3 / neuron_size_estimate)
            safe_regrow_count = max(self.min_regrow_count, max_safe_neurons)
            
            reason = f"预测内存超限({predicted_memory:.2f}GB)，" \
                    f"再生数量调整为{safe_regrow_count}"
            
            self.logger.info(f"[{layer_name}] {reason}")
            return safe_regrow_count, reason
        
        # 内存使用安全，使用目标再生数量
        return target_regrow_count, "内存使用正常"
    
    def detect_memory_leak(self) -> Optional[str]:
        """
        检测潜在的内存泄漏
        
        返回：
        - 内存泄漏警告信息，如果没有检测到则返回None
        """
        if len(self.memory_history) < 10:
            return None
            
        # 分析内存使用趋势
        recent_memory = [info['gpu_allocated'] for info in list(self.memory_history)[-10:]]
        
        # 计算内存增长趋势
        if len(recent_memory) >= 5:
            trend = np.polyfit(range(len(recent_memory)), recent_memory, 1)[0]
            
            # 如果内存持续增长且增长率较高，可能存在内存泄漏
            if trend > 0.1:  # 每步增长超过0.1GB
                return f"⚠️ 检测到潜在内存泄漏：内存持续增长 {trend:.3f}GB/步"
                
        return None
    
    def get_memory_report(self) -> Dict:
        """
        生成内存使用报告
        
        返回：
        - 详细的内存使用统计和建议
        """
        current_memory = self.get_memory_usage()
        leak_warning = self.detect_memory_leak()
        
        report = {
            'current_usage': current_memory,
            'peak_usage_gb': self.peak_memory,
            'threshold_gb': self.memory_threshold / 1024**3,
            'safety_margin': self.safety_margin,
            'memory_leak_warning': leak_warning,
            'recommendations': self._generate_memory_recommendations(current_memory)
        }
        
        return report
    
    def _generate_memory_recommendations(self, memory_info: Dict) -> List[str]:
        """生成内存优化建议"""
        recommendations = []
        
        gpu_usage = memory_info['gpu_allocated']
        threshold_gb = self.memory_threshold / 1024**3
        
        if gpu_usage > threshold_gb * 0.9:
            recommendations.append("GPU内存使用接近阈值，建议减少批次大小或模型复杂度")
            
        if memory_info['cpu_percent'] > 90:
            recommendations.append("CPU内存使用过高，建议减少数据预加载或增加系统内存")
            
        if self.detect_memory_leak():
            recommendations.append("检测到内存泄漏，建议检查代码中的内存管理")
            
        if len(recommendations) == 0:
            recommendations.append("✅ 内存使用正常")
            
        return recommendations
    
    def cleanup_memory(self) -> None:
        """清理内存（强制垃圾回收）"""
        import gc
        
        # Python垃圾回收
        gc.collect()
        
        # PyTorch GPU内存清理
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            
        self.logger.info("执行内存清理")
