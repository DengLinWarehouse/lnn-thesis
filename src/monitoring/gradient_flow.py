"""
梯度流监控器 (Gradient Flow Monitor)

监控各层的梯度流强度，检测梯度消失/爆炸。

参考文档：《LNN 高级优化策略 v2.4》第 2.2 节（度量 III）
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple, Union
from collections import defaultdict
import numpy as np


class GradientFlowMonitor:
    """
    梯度流监控器
    
    核心功能：
    1. 监控每层的梯度范数
    2. 检测梯度消失/爆炸
    3. 计算最小梯度流（用于 THS）
    4. 提供梯度流历史统计
    """
    
    def __init__(
        self, 
        model: Union[nn.Module, List[nn.Module]],
        gradient_vanish_threshold: float = 1e-6,
        gradient_explode_threshold: float = 100.0,
        ema_beta: float = 0.95
    ):
        """
        Args:
            model: 神经网络模型 或 模块列表
            gradient_vanish_threshold: 梯度消失阈值
            gradient_explode_threshold: 梯度爆炸阈值
            ema_beta: EMA 平滑因子
        """
        self.model = model
        self.vanish_threshold = gradient_vanish_threshold
        self.explode_threshold = gradient_explode_threshold
        self.ema_beta = ema_beta
        
        # 存储梯度流历史
        self.gradient_flow_history: Dict[str, List[float]] = defaultdict(list)
        self.gradient_flow_ema: Dict[str, float] = {}
        
        # 统计信息
        self.vanish_count: Dict[str, int] = defaultdict(int)
        self.explode_count: Dict[str, int] = defaultdict(int)
        self.total_updates = 0
    
    @torch.no_grad()
    def update(self, step: int = None):
        """Update method alias for compute_gradient_flow to match API"""
        self.compute_gradient_flow()

    @torch.no_grad()
    def compute_gradient_flow(self) -> Dict[str, float]:
        """
        计算当前的梯度流强度
        
        GFS(L_i) = ||∂L/∂W_i||_F
        
        Returns:
            Dict[layer_name, gradient_norm]
        """
        gradient_flow = {}
        
        # Determine iterator based on model type
        if isinstance(self.model, list):
            # If list of layers, iterate through them
            # We need names for tracking, so we'll use index or try to find name if possible
            iterator = []
            for i, layer in enumerate(self.model):
                # Try to get parameters of this layer
                for name, param in layer.named_parameters():
                    iterator.append((f"layer_{i}.{name}", param))
        else:
            # If nn.Module, use named_parameters
            iterator = self.model.named_parameters()

        for name, param in iterator:
            if param.grad is not None:
                grad_norm = param.grad.norm().item()
                gradient_flow[name] = grad_norm
                
                # 更新历史
                self.gradient_flow_history[name].append(grad_norm)
                
                # 更新 EMA
                if name in self.gradient_flow_ema:
                    self.gradient_flow_ema[name] = (
                        self.ema_beta * self.gradient_flow_ema[name] + 
                        (1 - self.ema_beta) * grad_norm
                    )
                else:
                    self.gradient_flow_ema[name] = grad_norm
                
                # 检测异常
                if grad_norm < self.vanish_threshold:
                    self.vanish_count[name] += 1
                elif grad_norm > self.explode_threshold:
                    self.explode_count[name] += 1
        
        self.total_updates += 1
        # Also store layer gradients for THS calculation if needed
        self.layer_grads = self.gradient_flow_ema
        
        return gradient_flow
    
    @torch.no_grad()
    def get_min_gradient_flow(self, use_ema: bool = True) -> float:
        """
        获取最小梯度流强度
        
        用于计算 THS（拓扑健康分数）
        
        Args:
            use_ema: 是否使用 EMA 平滑值
        
        Returns:
            float: 最小梯度流强度
        """
        if use_ema and self.gradient_flow_ema:
            return min(self.gradient_flow_ema.values())
        elif self.gradient_flow_history:
            # 使用最近一次的记录
            latest_flows = [
                history[-1] for history in self.gradient_flow_history.values() 
                if len(history) > 0
            ]
            return min(latest_flows) if latest_flows else 0.0
        else:
            return 0.0
    
    @torch.no_grad()
    def get_avg_gradient_flow(self, use_ema: bool = True) -> float:
        """
        获取平均梯度流强度
        
        Args:
            use_ema: 是否使用 EMA 平滑值
        
        Returns:
            float: 平均梯度流强度
        """
        if use_ema and self.gradient_flow_ema:
            return np.mean(list(self.gradient_flow_ema.values()))
        elif self.gradient_flow_history:
            latest_flows = [
                history[-1] for history in self.gradient_flow_history.values() 
                if len(history) > 0
            ]
            return np.mean(latest_flows) if latest_flows else 0.0
        else:
            return 0.0
    
    @torch.no_grad()
    def detect_gradient_anomalies(self) -> Dict[str, List[str]]:
        """
        检测梯度异常（消失/爆炸）
        
        Returns:
            Dict with keys 'vanishing', 'exploding'
        """
        anomalies = {
            'vanishing': [],
            'exploding': []
        }
        
        for name, ema_value in self.gradient_flow_ema.items():
            if ema_value < self.vanish_threshold:
                anomalies['vanishing'].append(name)
            elif ema_value > self.explode_threshold:
                anomalies['exploding'].append(name)
        
        return anomalies
    
    @torch.no_grad()
    def get_gradient_flow_stats(self, layer_name: str) -> Dict[str, float]:
        """
        获取某层的梯度流统计信息
        
        Args:
            layer_name: 层名称
        
        Returns:
            Dict with keys: 'current', 'ema', 'mean', 'std', 'min', 'max', 'vanish_rate', 'explode_rate'
        """
        if layer_name not in self.gradient_flow_history:
            return {}
        
        history = self.gradient_flow_history[layer_name]
        
        stats = {
            'current': history[-1] if history else 0.0,
            'ema': self.gradient_flow_ema.get(layer_name, 0.0),
            'mean': np.mean(history) if history else 0.0,
            'std': np.std(history) if history else 0.0,
            'min': np.min(history) if history else 0.0,
            'max': np.max(history) if history else 0.0,
            'vanish_rate': self.vanish_count[layer_name] / max(self.total_updates, 1),
            'explode_rate': self.explode_count[layer_name] / max(self.total_updates, 1)
        }
        
        return stats
    
    @torch.no_grad()
    def get_layer_gradient_distribution(self) -> Dict[str, float]:
        """
        获取各层梯度流的分布（归一化）
        
        Returns:
            Dict[layer_name, normalized_gradient_ratio]
        """
        if not self.gradient_flow_ema:
            return {}
        
        total_grad = sum(self.gradient_flow_ema.values()) + 1e-10
        
        distribution = {
            name: grad / total_grad 
            for name, grad in self.gradient_flow_ema.items()
        }
        
        return distribution
    
    def get_summary(self) -> Dict[str, any]:
        """
        获取梯度流监控的摘要信息
        
        Returns:
            Dict with keys: 'min_flow', 'avg_flow', 'max_flow', 'vanishing_layers', 'exploding_layers'
        """
        anomalies = self.detect_gradient_anomalies()
        
        summary = {
            'min_flow': self.get_min_gradient_flow(),
            'avg_flow': self.get_avg_gradient_flow(),
            'max_flow': max(self.gradient_flow_ema.values()) if self.gradient_flow_ema else 0.0,
            'vanishing_layers': len(anomalies['vanishing']),
            'exploding_layers': len(anomalies['exploding']),
            'vanishing_layer_names': anomalies['vanishing'],
            'exploding_layer_names': anomalies['exploding'],
            'total_layers_monitored': len(self.gradient_flow_ema),
            'total_updates': self.total_updates
        }
        
        return summary
    
    def plot_gradient_flow(
        self, 
        figsize: Tuple[int, int] = (12, 6),
        save_path: Optional[str] = None
    ):
        """
        绘制梯度流演化曲线
        
        Args:
            figsize: 图像大小
            save_path: 保存路径（如果提供）
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            print("Warning: matplotlib not installed. Cannot plot gradient flow.")
            return
        
        if not self.gradient_flow_history:
            print("No gradient flow history to plot.")
            return
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
        
        # 左图：各层梯度流演化
        for name, history in self.gradient_flow_history.items():
            if len(history) > 0:
                # 只显示前几层避免过于拥挤
                if 'weight' in name:  # 只显示权重层
                    ax1.plot(history, label=name, alpha=0.7)
        
        ax1.set_xlabel('Update Step')
        ax1.set_ylabel('Gradient Norm')
        ax1.set_title('Gradient Flow Evolution')
        ax1.set_yscale('log')
        ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize='small')
        ax1.grid(True, alpha=0.3)
        
        # 右图：当前梯度流分布（柱状图）
        current_flows = {
            name: history[-1] 
            for name, history in self.gradient_flow_history.items() 
            if len(history) > 0 and 'weight' in name
        }
        
        if current_flows:
            names = list(current_flows.keys())
            values = list(current_flows.values())
            
            ax2.barh(range(len(names)), values)
            ax2.set_yticks(range(len(names)))
            ax2.set_yticklabels([n.split('.')[-1] for n in names], fontsize='small')
            ax2.set_xlabel('Gradient Norm')
            ax2.set_title('Current Gradient Flow Distribution')
            ax2.set_xscale('log')
            ax2.grid(True, alpha=0.3, axis='x')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Gradient flow plot saved to {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    def reset(self):
        """重置所有统计信息"""
        self.gradient_flow_history.clear()
        self.gradient_flow_ema.clear()
        self.vanish_count.clear()
        self.explode_count.clear()
        self.total_updates = 0
    
    def print_report(self):
        """打印梯度流监控报告"""
        summary = self.get_summary()
        
        print("\n" + "="*60)
        print("梯度流监控报告 (Gradient Flow Monitor Report)")
        print("="*60)
        print(f"监控层数: {summary['total_layers_monitored']}")
        print(f"更新次数: {summary['total_updates']}")
        print(f"\n梯度流统计:")
        print(f"  最小值: {summary['min_flow']:.6e}")
        print(f"  平均值: {summary['avg_flow']:.6e}")
        print(f"  最大值: {summary['max_flow']:.6e}")
        
        if summary['vanishing_layers'] > 0:
            print(f"\n⚠️  梯度消失层数: {summary['vanishing_layers']}")
            for name in summary['vanishing_layer_names'][:5]:  # 只显示前5个
                print(f"  - {name}")
        
        if summary['exploding_layers'] > 0:
            print(f"\n⚠️  梯度爆炸层数: {summary['exploding_layers']}")
            for name in summary['exploding_layer_names'][:5]:
                print(f"  - {name}")
        
        if summary['vanishing_layers'] == 0 and summary['exploding_layers'] == 0:
            print("\n✅ 梯度流健康，无异常检测")
        
        print("="*60 + "\n")

