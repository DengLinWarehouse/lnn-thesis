"""
LNN 可视化工具 (LNN Visualizer)

生成训练过程中的各种图表。

参考文档：《LNN 架构重构白皮书》§5.2 高级验证
"""

import numpy as np
import pandas as pd
from typing import Optional, List, Dict
from pathlib import Path


class LNNVisualizer:
    """
    LNN 可视化工具
    
    核心功能：
    1. Entropy-Loss-Accuracy 三联图
    2. 参数量演化曲线
    3. 梯度流热力图
    4. DHI 演化追踪
    5. 多实验对比图
    """
    
    def __init__(self, figsize: tuple = (15, 10), dpi: int = 150):
        """
        Args:
            figsize: 默认图像大小
            dpi: 图像分辨率
        """
        self.figsize = figsize
        self.dpi = dpi
        
        try:
            import matplotlib.pyplot as plt
            import seaborn as sns
            self.plt = plt
            self.sns = sns
            sns.set_style("whitegrid")
        except ImportError:
            print("Warning: matplotlib/seaborn not installed. Visualization disabled.")
            self.plt = None
            self.sns = None
    
    def plot_triple_metrics(
        self,
        log_file: str,
        save_path: Optional[str] = None
    ):
        """
        绘制 Entropy-Loss-Accuracy 三联图
        
        Args:
            log_file: 训练日志 CSV 文件路径
            save_path: 保存路径（如果提供）
        """
        if self.plt is None:
            return
        
        # 读取日志
        df = pd.read_csv(log_file)
        
        fig, axes = self.plt.subplots(3, 1, figsize=(12, 12), sharex=True)
        
        # 子图 1: Fisher 熵
        if 'fisher_entropy' in df.columns:
            axes[0].plot(df['Epoch'], df['fisher_entropy'], 
                        linewidth=2, color='purple', label='Fisher Entropy')
            axes[0].set_ylabel('Fisher Entropy', fontsize=12)
            axes[0].set_title('Topology Evolution: Entropy-Loss-Accuracy', fontsize=14, fontweight='bold')
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)
        
        # 子图 2: Loss
        if 'train_loss' in df.columns and 'val_loss' in df.columns:
            axes[1].plot(df['Epoch'], df['train_loss'], 
                        linewidth=2, label='Train Loss', alpha=0.8)
            axes[1].plot(df['Epoch'], df['val_loss'], 
                        linewidth=2, label='Val Loss', alpha=0.8)
            axes[1].set_ylabel('Loss', fontsize=12)
            axes[1].set_yscale('log')
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)
        
        # 子图 3: Accuracy
        if 'train_acc' in df.columns and 'val_acc' in df.columns:
            axes[2].plot(df['Epoch'], df['train_acc'], 
                        linewidth=2, label='Train Acc', alpha=0.8)
            axes[2].plot(df['Epoch'], df['val_acc'], 
                        linewidth=2, label='Val Acc', alpha=0.8)
            axes[2].set_ylabel('Accuracy (%)', fontsize=12)
            axes[2].set_xlabel('Epoch', fontsize=12)
            axes[2].legend()
            axes[2].grid(True, alpha=0.3)
        
        # 标记手术点（如果有）
        if 'Pruned' in df.columns and 'Grown' in df.columns:
            surgery_epochs = df[df['Pruned'] + df['Grown'] > 0]['Epoch']
            for epoch in surgery_epochs:
                for ax in axes:
                    ax.axvline(epoch, color='red', alpha=0.2, linestyle='--', linewidth=0.5)
        
        self.plt.tight_layout()
        
        if save_path:
            self.plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            print(f"[Visualizer] Triple metrics plot saved to {save_path}")
        else:
            self.plt.show()
        
        self.plt.close()
    
    def plot_parameter_evolution(
        self,
        log_file: str,
        save_path: Optional[str] = None
    ):
        """
        绘制参数量演化曲线
        
        Args:
            log_file: 训练日志 CSV 文件路径
            save_path: 保存路径（如果提供）
        """
        if self.plt is None:
            return
        
        df = pd.read_csv(log_file)
        
        fig, (ax1, ax2) = self.plt.subplots(2, 1, figsize=(12, 8), sharex=True)
        
        # 子图 1: 总参数量
        if 'Params' in df.columns:
            ax1.plot(df['Epoch'], df['Params'] / 1e6, linewidth=2, color='blue')
            ax1.set_ylabel('Parameters (M)', fontsize=12)
            ax1.set_title('Parameter Evolution & Surgery Activity', fontsize=14, fontweight='bold')
            ax1.grid(True, alpha=0.3)
            
            # 标注初始和最终参数量
            init_params = df['Params'].iloc[0] / 1e6
            final_params = df['Params'].iloc[-1] / 1e6
            compression_ratio = init_params / final_params if final_params > 0 else 1.0
            
            ax1.text(0.02, 0.98, 
                    f'Initial: {init_params:.2f}M\nFinal: {final_params:.2f}M\nCompression: {compression_ratio:.2f}x',
                    transform=ax1.transAxes, va='top', fontsize=10,
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        # 子图 2: 剪枝和生长数量
        if 'Pruned' in df.columns and 'Grown' in df.columns:
            ax2.bar(df['Epoch'], df['Pruned'], width=0.4, 
                   label='Pruned', color='red', alpha=0.7)
            ax2.bar(df['Epoch'], -df['Grown'], width=0.4, 
                   label='Grown', color='green', alpha=0.7)
            ax2.axhline(0, color='black', linewidth=0.8)
            ax2.set_ylabel('Neuron Count', fontsize=12)
            ax2.set_xlabel('Epoch', fontsize=12)
            ax2.legend()
            ax2.grid(True, alpha=0.3, axis='y')
        
        self.plt.tight_layout()
        
        if save_path:
            self.plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            print(f"[Visualizer] Parameter evolution plot saved to {save_path}")
        else:
            self.plt.show()
        
        self.plt.close()
    
    def plot_dhi_evolution(
        self,
        dhi_history: Dict[tuple, List[float]],
        save_path: Optional[str] = None
    ):
        """
        绘制 DHI 演化曲线（分化健康指数）
        
        Args:
            dhi_history: {(layer_idx, parent_idx, child_idx): [dhi_values]}
            save_path: 保存路径（如果提供）
        """
        if self.plt is None or not dhi_history:
            return
        
        fig, ax = self.plt.subplots(figsize=(12, 6))
        
        for pair_id, dhi_values in dhi_history.items():
            layer_idx, parent_idx, child_idx = pair_id
            label = f'L{layer_idx}:N{parent_idx}-N{child_idx}'
            ax.plot(dhi_values, label=label, alpha=0.7, linewidth=2)
        
        # 标记阈值线
        ax.axhline(0.7, color='green', linestyle='--', alpha=0.5, label='Success Threshold')
        ax.axhline(0.4, color='red', linestyle='--', alpha=0.5, label='Failure Threshold')
        
        ax.set_xlabel('Steps After Mitosis', fontsize=12)
        ax.set_ylabel('DHI (Differentiation Health Index)', fontsize=12)
        ax.set_title('Neuron Differentiation Tracking', fontsize=14, fontweight='bold')
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize='small')
        ax.grid(True, alpha=0.3)
        
        self.plt.tight_layout()
        
        if save_path:
            self.plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            print(f"[Visualizer] DHI evolution plot saved to {save_path}")
        else:
            self.plt.show()
        
        self.plt.close()
    
    def plot_comparison(
        self,
        log_files: Dict[str, str],
        metric: str = 'val_acc',
        save_path: Optional[str] = None
    ):
        """
        多实验对比图
        
        Args:
            log_files: {实验名称: 日志文件路径}
            metric: 要对比的指标
            save_path: 保存路径（如果提供）
        """
        if self.plt is None:
            return
        
        fig, ax = self.plt.subplots(figsize=(12, 6))
        
        for name, log_file in log_files.items():
            df = pd.read_csv(log_file)
            if metric in df.columns:
                ax.plot(df['Epoch'], df[metric], label=name, linewidth=2, alpha=0.8)
        
        ax.set_xlabel('Epoch', fontsize=12)
        ax.set_ylabel(metric, fontsize=12)
        ax.set_title(f'Experiment Comparison: {metric}', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        self.plt.tight_layout()
        
        if save_path:
            self.plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            print(f"[Visualizer] Comparison plot saved to {save_path}")
        else:
            self.plt.show()
        
        self.plt.close()
    
    def plot_topology_health_dashboard(
        self,
        log_file: str,
        save_path: Optional[str] = None
    ):
        """
        拓扑健康度仪表板（综合视图）
        
        Args:
            log_file: 训练日志 CSV 文件路径
            save_path: 保存路径（如果提供）
        """
        if self.plt is None:
            return
        
        df = pd.read_csv(log_file)
        
        fig = self.plt.figure(figsize=(16, 10))
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
        
        # 1. Fisher 熵
        ax1 = fig.add_subplot(gs[0, :2])
        if 'fisher_entropy' in df.columns:
            ax1.plot(df['Epoch'], df['fisher_entropy'], linewidth=2, color='purple')
            ax1.set_ylabel('Fisher Entropy')
            ax1.set_title('Topology Health Dashboard', fontsize=16, fontweight='bold')
            ax1.grid(True, alpha=0.3)
        
        # 2. THS
        ax2 = fig.add_subplot(gs[0, 2])
        if 'ths' in df.columns:
            current_ths = df['ths'].iloc[-1]
            colors = ['red' if current_ths < 0.4 else 'orange' if current_ths < 0.7 else 'green']
            ax2.barh([0], [current_ths], color=colors)
            ax2.set_xlim(0, 1)
            ax2.set_yticks([])
            ax2.set_xlabel('THS Score')
            ax2.set_title(f'Current THS: {current_ths:.3f}')
        
        # 3. 参数量
        ax3 = fig.add_subplot(gs[1, :])
        if 'Params' in df.columns:
            ax3.fill_between(df['Epoch'], df['Params'] / 1e6, alpha=0.3)
            ax3.plot(df['Epoch'], df['Params'] / 1e6, linewidth=2)
            ax3.set_ylabel('Parameters (M)')
            ax3.grid(True, alpha=0.3)
        
        # 4. 精度
        ax4 = fig.add_subplot(gs[2, :2])
        if 'val_acc' in df.columns:
            ax4.plot(df['Epoch'], df['val_acc'], linewidth=2, label='Val Acc')
            if 'train_acc' in df.columns:
                ax4.plot(df['Epoch'], df['train_acc'], linewidth=2, 
                        alpha=0.5, linestyle='--', label='Train Acc')
            ax4.set_ylabel('Accuracy (%)')
            ax4.set_xlabel('Epoch')
            ax4.legend()
            ax4.grid(True, alpha=0.3)
        
        # 5. 手术统计
        ax5 = fig.add_subplot(gs[2, 2])
        if 'Pruned' in df.columns and 'Grown' in df.columns:
            total_pruned = df['Pruned'].sum()
            total_grown = df['Grown'].sum()
            ax5.bar(['Pruned', 'Grown'], [total_pruned, total_grown], 
                   color=['red', 'green'], alpha=0.7)
            ax5.set_ylabel('Total Count')
            ax5.set_title('Surgery Statistics')
            ax5.grid(True, alpha=0.3, axis='y')
        
        if save_path:
            self.plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            print(f"[Visualizer] Dashboard saved to {save_path}")
        else:
            self.plt.show()
        
        self.plt.close()

