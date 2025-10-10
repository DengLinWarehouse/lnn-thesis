"""
层健康监控器(LayerHealthMonitor)

监控网络每一层的健康状况，用于分支生长决策：
- 梯度健康度（梯度消失/爆炸检测）
- 容量饱和度（神经元存活率）
- 信息瓶颈检测
- 激活统计

作者：DengLinWarehouse
创建日期：2025-10-09
版本：3.0 - 基于生命神经网络技术文档3.0 §7.2.3-B
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Any
from collections import deque
import numpy as np


class LayerHealthMonitor:
    """
    层健康监控器
    
    功能：
    1. 监控每层的梯度健康度
    2. 检测信息瓶颈
    3. 评估容量饱和度
    4. 收集激活统计
    
    使用方式：
        >>> monitor = LayerHealthMonitor(model, window_size=10)
        >>> # 训练循环中
        >>> for x, y in dataloader:
        ...     output = model(x)
        ...     loss = criterion(output, y)
        ...     loss.backward()
        ...     
        ...     # 更新监控数据
        ...     monitor.update(model)
        ...     
        ...     # 获取层健康报告
        ...     health_report = monitor.get_layer_health_report()
        ...     
        ...     optimizer.step()
        ...     optimizer.zero_grad()
    
    参数：
        model (nn.Module): 要监控的模型
        window_size (int): 滑动窗口大小，用于平滑统计
        gradient_vanishing_threshold (float): 梯度消失阈值
        gradient_exploding_threshold (float): 梯度爆炸阈值
        bottleneck_threshold (float): 信息瓶颈阈值
        saturation_threshold (float): 容量饱和阈值
    """
    
    def __init__(self,
                 model: nn.Module,
                 window_size: int = 10,
                 gradient_vanishing_threshold: float = 1e-5,
                 gradient_exploding_threshold: float = 10.0,
                 bottleneck_threshold: float = 0.3,
                 saturation_threshold: float = 0.95):
        
        self.model = model
        self.window_size = window_size
        
        # 阈值配置
        self.gradient_vanishing_threshold = gradient_vanishing_threshold
        self.gradient_exploding_threshold = gradient_exploding_threshold
        self.bottleneck_threshold = bottleneck_threshold
        self.saturation_threshold = saturation_threshold
        
        # 统计信息（使用deque实现滑动窗口）
        self.gradient_norms: Dict[int, deque] = {}
        self.activation_norms: Dict[int, deque] = {}
        self.activation_sparsity: Dict[int, deque] = {}
        
        # 层索引映射
        self.layer_indices: List[int] = []
        self._build_layer_index()
        
        # Hook句柄
        self.forward_hooks = []
        self.backward_hooks = []
        self._register_hooks()
    
    def _build_layer_index(self) -> None:
        """构建层索引映射"""
        layer_idx = 0
        for name, module in self.model.named_modules():
            if isinstance(module, (nn.Linear, nn.Conv2d)):
                self.layer_indices.append(layer_idx)
                self.gradient_norms[layer_idx] = deque(maxlen=self.window_size)
                self.activation_norms[layer_idx] = deque(maxlen=self.window_size)
                self.activation_sparsity[layer_idx] = deque(maxlen=self.window_size)
                layer_idx += 1
    
    def _register_hooks(self) -> None:
        """注册前向和反向Hook"""
        layer_idx = 0
        
        for name, module in self.model.named_modules():
            if isinstance(module, (nn.Linear, nn.Conv2d)):
                # 前向Hook：记录激活统计
                def forward_hook_fn(module, input, output, idx=layer_idx):
                    self._record_activation_stats(output, idx)
                
                # 反向Hook：记录梯度统计
                def backward_hook_fn(module, grad_input, grad_output, idx=layer_idx):
                    if grad_output[0] is not None:
                        self._record_gradient_stats(grad_output[0], idx)
                
                fh = module.register_forward_hook(forward_hook_fn)
                bh = module.register_full_backward_hook(backward_hook_fn)
                
                self.forward_hooks.append(fh)
                self.backward_hooks.append(bh)
                
                layer_idx += 1
    
    def _record_activation_stats(self, activation: torch.Tensor, layer_idx: int) -> None:
        """
        记录激活统计
        
        参数：
            activation: 激活张量
            layer_idx: 层索引
        """
        with torch.no_grad():
            # 激活范数
            act_norm = activation.norm().item()
            self.activation_norms[layer_idx].append(act_norm)
            
            # 激活稀疏度（接近0的比例）
            sparsity = (activation.abs() < 1e-3).float().mean().item()
            self.activation_sparsity[layer_idx].append(sparsity)
    
    def _record_gradient_stats(self, gradient: torch.Tensor, layer_idx: int) -> None:
        """
        记录梯度统计
        
        参数：
            gradient: 梯度张量
            layer_idx: 层索引
        """
        with torch.no_grad():
            grad_norm = gradient.norm().item()
            self.gradient_norms[layer_idx].append(grad_norm)
    
    def update(self, model: Optional[nn.Module] = None) -> None:
        """
        更新监控数据（由Hook自动调用，此方法用于兼容）
        
        参数：
            model: 模型（可选，用于未来扩展）
        """
        # Hook会自动记录数据，此方法保留用于手动更新或扩展
        pass
    
    def get_layer_health_report(self) -> Dict[int, Dict[str, Any]]:
        """
        获取层健康报告
        
        返回：
            Dict[int, Dict]: 每层的健康信息
                - gradient_health: 梯度健康度 [0, 1]
                - information_bottleneck: 是否存在信息瓶颈
                - neuron_survival_rate: 神经元存活率（模拟）
                - layer_type: 层类型
                - gradient_norm_mean: 平均梯度范数
                - activation_norm_mean: 平均激活范数
                - sparsity_mean: 平均稀疏度
        """
        report = {}
        
        layer_idx = 0
        for name, module in self.model.named_modules():
            if isinstance(module, (nn.Linear, nn.Conv2d)):
                health_info = self._compute_layer_health(layer_idx, module)
                report[layer_idx] = health_info
                layer_idx += 1
        
        return report
    
    def _compute_layer_health(self, layer_idx: int, module: nn.Module) -> Dict[str, Any]:
        """
        计算单层健康指标
        
        参数：
            layer_idx: 层索引
            module: 层模块
        
        返回：
            Dict: 健康指标
        """
        # 获取统计数据
        grad_norms = list(self.gradient_norms[layer_idx])
        act_norms = list(self.activation_norms[layer_idx])
        sparsities = list(self.activation_sparsity[layer_idx])
        
        # 如果数据不足，返回默认值
        if len(grad_norms) == 0:
            return {
                'gradient_health': 1.0,
                'information_bottleneck': False,
                'neuron_survival_rate': 1.0,
                'layer_type': self._get_layer_type(module),
                'gradient_norm_mean': 0.0,
                'activation_norm_mean': 0.0,
                'sparsity_mean': 0.0
            }
        
        # 计算均值
        grad_norm_mean = np.mean(grad_norms)
        act_norm_mean = np.mean(act_norms) if len(act_norms) > 0 else 0.0
        sparsity_mean = np.mean(sparsities) if len(sparsities) > 0 else 0.0
        
        # 1. 梯度健康度
        gradient_health = self._compute_gradient_health(grad_norm_mean)
        
        # 2. 信息瓶颈检测
        information_bottleneck = self._detect_information_bottleneck(
            act_norm_mean, sparsity_mean
        )
        
        # 3. 神经元存活率（简化估计）
        neuron_survival_rate = self._estimate_neuron_survival_rate(module, sparsity_mean)
        
        return {
            'gradient_health': gradient_health,
            'information_bottleneck': information_bottleneck,
            'neuron_survival_rate': neuron_survival_rate,
            'layer_type': self._get_layer_type(module),
            'gradient_norm_mean': grad_norm_mean,
            'activation_norm_mean': act_norm_mean,
            'sparsity_mean': sparsity_mean
        }
    
    def _compute_gradient_health(self, grad_norm: float) -> float:
        """
        计算梯度健康度
        
        梯度健康度定义：
        - 梯度过小（< vanishing_threshold）: 0.0 (梯度消失)
        - 梯度过大（> exploding_threshold）: 0.0 (梯度爆炸)
        - 正常范围: 1.0
        - 过渡区: 线性插值
        
        参数：
            grad_norm: 梯度范数
        
        返回：
            float: 健康度 [0, 1]
        """
        if grad_norm < self.gradient_vanishing_threshold:
            # 梯度消失
            return 0.0
        elif grad_norm > self.gradient_exploding_threshold:
            # 梯度爆炸
            return 0.0
        elif grad_norm < self.gradient_vanishing_threshold * 10:
            # 接近消失，线性衰减
            return (grad_norm - self.gradient_vanishing_threshold) / (self.gradient_vanishing_threshold * 9)
        elif grad_norm > self.gradient_exploding_threshold / 2:
            # 接近爆炸，线性衰减
            return (self.gradient_exploding_threshold - grad_norm) / (self.gradient_exploding_threshold / 2)
        else:
            # 健康范围
            return 1.0
    
    def _detect_information_bottleneck(self, act_norm: float, sparsity: float) -> bool:
        """
        检测信息瓶颈
        
        信息瓶颈指标：
        - 激活范数过小
        - 稀疏度过高（大部分神经元不活跃）
        
        参数：
            act_norm: 激活范数
            sparsity: 稀疏度
        
        返回：
            bool: 是否存在信息瓶颈
        """
        # 激活范数过小
        if act_norm < self.bottleneck_threshold:
            return True
        
        # 稀疏度过高（>80%神经元不活跃）
        if sparsity > 0.8:
            return True
        
        return False
    
    def _estimate_neuron_survival_rate(self, module: nn.Module, sparsity: float) -> float:
        """
        估计神经元存活率
        
        对于标准层，估计为 1 - sparsity
        对于生命层，直接读取存活率
        
        参数：
            module: 层模块
            sparsity: 激活稀疏度
        
        返回：
            float: 存活率 [0, 1]
        """
        # 如果是生命层，直接读取
        if hasattr(module, 'alive_mask'):
            try:
                survival_rate = module.alive_mask.float().mean().item()
                return survival_rate
            except:
                pass
        
        # 否则基于稀疏度估计
        return max(0.0, 1.0 - sparsity)
    
    def _get_layer_type(self, module: nn.Module) -> str:
        """
        获取层类型
        
        参数：
            module: 层模块
        
        返回：
            str: 类型字符串 ('linear' | 'conv' | 'unknown')
        """
        if isinstance(module, nn.Linear):
            return 'linear'
        elif isinstance(module, nn.Conv2d):
            return 'conv'
        else:
            return 'unknown'
    
    def reset(self) -> None:
        """重置所有统计数据"""
        for layer_idx in self.layer_indices:
            self.gradient_norms[layer_idx].clear()
            self.activation_norms[layer_idx].clear()
            self.activation_sparsity[layer_idx].clear()
    
    def remove_hooks(self) -> None:
        """移除所有Hook（清理资源）"""
        for hook in self.forward_hooks:
            hook.remove()
        for hook in self.backward_hooks:
            hook.remove()
        
        self.forward_hooks.clear()
        self.backward_hooks.clear()
    
    def __del__(self):
        """析构函数：自动清理Hook"""
        self.remove_hooks()


__all__ = ['LayerHealthMonitor']

