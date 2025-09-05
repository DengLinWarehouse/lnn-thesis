"""
准确率指导的生命层序列容器实现

基于准确率敏感性分析的生命神经网络顺序容器，实现了：
- 统一的准确率敏感性分析管理
- 协调的多层准确率指导进化
- 智能的分析调度和资源管理
- 与现有LifeSequential完全兼容的接口
"""
from __future__ import annotations

from typing import List, Optional, Tuple, Dict, Any
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import torch
import torch.nn as nn

from .life_sequential import LifeSequential
from .accuracy_guided_life_linear import AccuracyGuidedLifeLinear

# 导入生命层类型
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from .life_linear import LifeLinear
    from .life_conv import LifeConv2d


class AccuracyGuidedLifeSequential(LifeSequential):
    """
    准确率指导的生命神经网络顺序容器
    
    扩展了LifeSequential，增加了准确率敏感性分析的统一管理功能：
    
    主要功能：
    1. 统一管理所有AccuracyGuidedLifeLinear层的敏感性分析
    2. 智能调度敏感性分析，避免计算资源浪费
    3. 提供网络级别的准确率指导统计信息
    4. 支持并行和串行敏感性分析模式
    """

    def __init__(
        self, 
        layers: List[nn.Module],
        # 准确率指导的新参数
        enable_parallel_analysis: bool = True,     # 是否启用并行敏感性分析
        max_analysis_workers: int = 2,             # 最大并行分析工作线程数
        analysis_timeout: float = 60.0,            # 单次分析超时时间（秒）
        skip_analysis_on_timeout: bool = True,     # 超时时是否跳过分析
        adaptive_analysis_interval: bool = True,   # 是否启用自适应分析间隔
        min_analysis_interval: int = 100,          # 最小分析间隔
        max_analysis_interval: int = 500,          # 最大分析间隔
    ):
        """
        初始化准确率指导的生命顺序容器
        
        参数:
            layers: 神经网络层的列表
            enable_parallel_analysis: 是否启用并行敏感性分析
            max_analysis_workers: 最大并行分析工作线程数
            analysis_timeout: 单次分析超时时间
            skip_analysis_on_timeout: 超时时是否跳过分析
            adaptive_analysis_interval: 是否启用自适应分析间隔
            min_analysis_interval: 最小分析间隔
            max_analysis_interval: 最大分析间隔
        """
        super().__init__(layers)
        
        # 准确率指导的配置
        self.enable_parallel_analysis = enable_parallel_analysis
        self.max_analysis_workers = max_analysis_workers
        self.analysis_timeout = analysis_timeout
        self.skip_analysis_on_timeout = skip_analysis_on_timeout
        self.adaptive_analysis_interval = adaptive_analysis_interval
        self.min_analysis_interval = min_analysis_interval
        self.max_analysis_interval = max_analysis_interval
        
        # 统计信息
        self.total_analysis_time = 0.0
        self.total_analysis_count = 0
        self.timeout_count = 0
        self.last_analysis_step = 0
        
        # 线程池（用于并行分析）
        self._analysis_executor = None
        if self.enable_parallel_analysis:
            self._analysis_executor = ThreadPoolExecutor(
                max_workers=self.max_analysis_workers,
                thread_name_prefix="AccuracyAnalysis"
            )
        
        # 识别准确率指导层
        self._accuracy_guided_layers = []
        for i, layer in enumerate(self.layers):
            if isinstance(layer, AccuracyGuidedLifeLinear):
                self._accuracy_guided_layers.append((i, layer))
        
        print(f"AccuracyGuidedLifeSequential initialized with {len(self._accuracy_guided_layers)} "
              f"accuracy-guided layers out of {len(self.layers)} total layers")

    def __del__(self):
        """析构函数：清理线程池"""
        if self._analysis_executor is not None:
            self._analysis_executor.shutdown(wait=False)

    def run_accuracy_sensitivity_analysis(
        self,
        model: nn.Module,
        val_loader,
        device: torch.device,
        global_step: int,
        current_accuracy: Optional[float] = None,
        force_analysis: bool = False
    ) -> Dict[str, Any]:
        """
        运行网络级别的准确率敏感性分析
        
        参数:
            model: 完整的神经网络模型
            val_loader: 验证数据加载器
            device: 计算设备
            global_step: 当前全局训练步数
            current_accuracy: 当前准确率
            force_analysis: 是否强制执行分析（忽略间隔检查）
            
        返回:
            分析结果和统计信息
        """
        if not self._accuracy_guided_layers:
            return {'message': 'No accuracy-guided layers found'}
        
        # 检查是否需要执行分析
        if not force_analysis and not self._should_run_analysis(global_step, current_accuracy):
            return {'message': 'Analysis skipped due to interval check'}
        
        start_time = time.time()
        results = {}
        
        try:
            if self.enable_parallel_analysis and len(self._accuracy_guided_layers) > 1:
                # 并行分析
                results = self._run_parallel_analysis(model, val_loader, device)
            else:
                # 串行分析
                results = self._run_serial_analysis(model, val_loader, device)
            
            # 更新统计信息
            analysis_time = time.time() - start_time
            self.total_analysis_time += analysis_time
            self.total_analysis_count += 1
            self.last_analysis_step = global_step
            
            results.update({
                'analysis_time': analysis_time,
                'global_step': global_step,
                'success': True,
                'layers_analyzed': len(self._accuracy_guided_layers)
            })
            
        except Exception as e:
            results = {
                'error': str(e),
                'success': False,
                'global_step': global_step
            }
            print(f"Error in accuracy sensitivity analysis: {e}")
        
        return results

    def _should_run_analysis(self, global_step: int, current_accuracy: Optional[float]) -> bool:
        """判断是否应该运行敏感性分析"""
        if not self._accuracy_guided_layers:
            return False
        
        # 检查基本间隔
        base_interval = self._accuracy_guided_layers[0][1].sensitivity_analysis_interval
        
        if self.adaptive_analysis_interval and current_accuracy is not None:
            # 自适应间隔：准确率越高，分析越频繁
            accuracy_factor = min(2.0, max(0.5, current_accuracy / 0.8))
            adaptive_interval = int(base_interval / accuracy_factor)
            adaptive_interval = max(self.min_analysis_interval, 
                                  min(self.max_analysis_interval, adaptive_interval))
            
            return global_step - self.last_analysis_step >= adaptive_interval
        else:
            return global_step % base_interval == 0

    def _run_serial_analysis(
        self, 
        model: nn.Module, 
        val_loader, 
        device: torch.device
    ) -> Dict[str, Any]:
        """串行执行敏感性分析"""
        results = {'layer_results': {}}
        
        for layer_idx, layer in self._accuracy_guided_layers:
            layer_name = layer.name or f"layer_{layer_idx}"
            
            try:
                sensitivity_scores = layer.compute_accuracy_sensitivity(
                    model, val_loader, device
                )
                
                results['layer_results'][layer_name] = {
                    'sensitivity_mean': sensitivity_scores.mean().item(),
                    'sensitivity_std': sensitivity_scores.std().item(),
                    'sensitivity_max': sensitivity_scores.max().item(),
                    'analysis_time': layer.last_sensitivity_analysis_time,
                    'success': True
                }
                
            except Exception as e:
                results['layer_results'][layer_name] = {
                    'error': str(e),
                    'success': False
                }
                print(f"Error analyzing layer {layer_name}: {e}")
        
        return results

    def _run_parallel_analysis(
        self, 
        model: nn.Module, 
        val_loader, 
        device: torch.device
    ) -> Dict[str, Any]:
        """并行执行敏感性分析"""
        results = {'layer_results': {}}
        
        if self._analysis_executor is None:
            return self._run_serial_analysis(model, val_loader, device)
        
        # 提交分析任务
        future_to_layer = {}
        for layer_idx, layer in self._accuracy_guided_layers:
            future = self._analysis_executor.submit(
                self._analyze_single_layer,
                layer, model, val_loader, device, layer_idx
            )
            future_to_layer[future] = (layer_idx, layer)
        
        # 收集结果
        for future in as_completed(future_to_layer, timeout=self.analysis_timeout):
            layer_idx, layer = future_to_layer[future]
            layer_name = layer.name or f"layer_{layer_idx}"
            
            try:
                result = future.result(timeout=5.0)  # 额外的超时保护
                results['layer_results'][layer_name] = result
            except Exception as e:
                results['layer_results'][layer_name] = {
                    'error': str(e),
                    'success': False
                }
                if 'timeout' in str(e).lower():
                    self.timeout_count += 1
                print(f"Error in parallel analysis for layer {layer_name}: {e}")
        
        return results

    def _analyze_single_layer(
        self,
        layer: AccuracyGuidedLifeLinear,
        model: nn.Module,
        val_loader,
        device: torch.device,
        layer_idx: int
    ) -> Dict[str, Any]:
        """分析单个层的敏感性（用于并行执行）"""
        try:
            sensitivity_scores = layer.compute_accuracy_sensitivity(
                model, val_loader, device
            )
            
            return {
                'sensitivity_mean': sensitivity_scores.mean().item(),
                'sensitivity_std': sensitivity_scores.std().item(),
                'sensitivity_max': sensitivity_scores.max().item(),
                'analysis_time': layer.last_sensitivity_analysis_time,
                'success': True
            }
            
        except Exception as e:
            return {
                'error': str(e),
                'success': False
            }

    def step_life_with_accuracy(
        self,
        current_accuracy: Optional[float] = None,
        training_progress: Optional[float] = None
    ) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
        """
        对所有准确率指导层执行生命值更新
        
        参数:
            current_accuracy: 当前准确率
            training_progress: 训练进度 (0.0 - 1.0)
            
        返回:
            每层的存活和死亡神经元索引
        """
        results = {}
        
        for layer_idx, layer in self._accuracy_guided_layers:
            layer_name = layer.name or f"layer_{layer_idx}"
            
            try:
                alive_indices, dead_indices = layer.step_life_with_accuracy(
                    current_accuracy, training_progress
                )
                results[layer_name] = (alive_indices, dead_indices)
            except Exception as e:
                print(f"Error in step_life_with_accuracy for layer {layer_name}: {e}")
                # 回退到标准的step_life
                alive_indices, dead_indices = layer.step_life()
                results[layer_name] = (alive_indices, dead_indices)
        
        return results

    def get_network_accuracy_guidance_stats(self) -> Dict[str, Any]:
        """
        获取网络级别的准确率指导统计信息
        
        返回:
            包含网络级统计信息的字典
        """
        if not self._accuracy_guided_layers:
            return {'message': 'No accuracy-guided layers found'}
        
        # 收集各层统计信息
        layer_stats = {}
        total_neurons = 0
        total_alive_neurons = 0
        total_sensitivity_updates = 0
        
        for layer_idx, layer in self._accuracy_guided_layers:
            layer_name = layer.name or f"layer_{layer_idx}"
            stats = layer.get_accuracy_guidance_stats()
            layer_stats[layer_name] = stats
            
            total_neurons += layer.out_features
            total_alive_neurons += layer.alive_mask.sum().item()
            total_sensitivity_updates += stats['sensitivity_update_count']
        
        # 网络级统计
        network_stats = {
            'total_layers': len(self._accuracy_guided_layers),
            'total_neurons': total_neurons,
            'total_alive_neurons': total_alive_neurons,
            'alive_ratio': total_alive_neurons / max(1, total_neurons),
            'total_sensitivity_updates': total_sensitivity_updates,
            'total_analysis_time': self.total_analysis_time,
            'total_analysis_count': self.total_analysis_count,
            'timeout_count': self.timeout_count,
            'avg_analysis_time': (
                self.total_analysis_time / max(1, self.total_analysis_count)
            ),
            'last_analysis_step': self.last_analysis_step,
        }
        
        return {
            'network_stats': network_stats,
            'layer_stats': layer_stats,
            'config': {
                'enable_parallel_analysis': self.enable_parallel_analysis,
                'max_analysis_workers': self.max_analysis_workers,
                'analysis_timeout': self.analysis_timeout,
                'adaptive_analysis_interval': self.adaptive_analysis_interval,
                'min_analysis_interval': self.min_analysis_interval,
                'max_analysis_interval': self.max_analysis_interval,
            }
        }

    def set_accuracy_guidance_config(self, **kwargs):
        """
        动态设置准确率指导配置
        
        支持的参数：
        - accuracy_weight: 准确率权重
        - gradient_weight: 梯度权重
        - sensitivity_analysis_interval: 敏感性分析间隔
        - max_sensitivity_samples: 最大敏感性分析样本数
        - adaptive_weights: 是否启用自适应权重
        """
        updated_layers = 0
        
        for layer_idx, layer in self._accuracy_guided_layers:
            for key, value in kwargs.items():
                if hasattr(layer, key):
                    setattr(layer, key, value)
                    updated_layers += 1
        
        print(f"Updated accuracy guidance config for {updated_layers} layer-parameter pairs")

    def get_accuracy_guided_layers_info(self) -> List[Dict[str, Any]]:
        """
        获取所有准确率指导层的信息
        
        返回:
            包含每层信息的列表
        """
        layers_info = []
        
        for layer_idx, layer in self._accuracy_guided_layers:
            layer_info = {
                'layer_index': layer_idx,
                'layer_name': layer.name or f"layer_{layer_idx}",
                'layer_type': type(layer).__name__,
                'in_features': layer.in_features,
                'out_features': layer.out_features,
                'alive_neurons': layer.alive_mask.sum().item(),
                'alive_ratio': layer.alive_mask.float().mean().item(),
                'accuracy_weight': layer.accuracy_weight,
                'gradient_weight': layer.gradient_weight,
                'sensitivity_analysis_interval': layer.sensitivity_analysis_interval,
                'max_sensitivity_samples': layer.max_sensitivity_samples,
                'adaptive_weights': layer.adaptive_weights,
            }
            layers_info.append(layer_info)
        
        return layers_info

    def extra_repr(self) -> str:
        """返回容器的额外表示信息"""
        base_repr = super().extra_repr()
        accuracy_repr = (
            f", accuracy_guided_layers={len(self._accuracy_guided_layers)}"
            f", parallel_analysis={self.enable_parallel_analysis}"
            f", max_workers={self.max_analysis_workers}"
            f", adaptive_interval={self.adaptive_analysis_interval}"
        )
        return base_repr + accuracy_repr
