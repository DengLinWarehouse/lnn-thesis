# -*- coding: utf-8 -*-
"""
增强可视化工具

功能：
1. 训练曲线可视化
2. Base vs LNN 对比图表
3. LNN进化过程可视化
4. 层级神经元变化热力图
5. 手术事件分布图
6. 论文级图表输出
"""

import os
import json
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Union
from pathlib import Path

try:
    import matplotlib
    matplotlib.use('Agg')  # 无头模式
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from matplotlib.gridspec import GridSpec
    from matplotlib.ticker import MaxNLocator
    HAS_MPL = True
except ImportError:
    HAS_MPL = False
    print("Warning: matplotlib not installed. Visualization disabled.")

try:
    import seaborn as sns
    HAS_SNS = True
except ImportError:
    HAS_SNS = False


# 设置中文字体和样式
def setup_chinese_font():
    """配置中文字体"""
    if not HAS_MPL:
        return
    
    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial Unicode MS']
    plt.rcParams['axes.unicode_minus'] = False
    
    if HAS_SNS:
        sns.set_style("whitegrid")
        sns.set_palette("husl")


# 颜色方案
COLORS = {
    'base': '#E74C3C',       # 红色 - Base模型
    'lnn': '#3498DB',        # 蓝色 - LNN模型
    'train': '#2ECC71',      # 绿色 - 训练
    'test': '#E67E22',       # 橙色 - 测试
    'prune': '#E74C3C',      # 红色 - 剪枝
    'grow': '#27AE60',       # 绿色 - 生长
    'explore': '#9B59B6',    # 紫色 - 探索期
    'converge': '#3498DB',   # 蓝色 - 收敛期
    'finetune': '#1ABC9C',   # 青色 - 精调期
    'entropy': '#8E44AD',    # 深紫 - Fisher熵
    'params': '#16A085',     # 深青 - 参数量
}


def plot_training_curves(history: Dict[str, List], save_path: Optional[str] = None):
    """
    绘制训练曲线 (基础版本 - 向后兼容)
    
    Args:
        history: 包含 train_loss, test_loss, train_acc, test_acc, params 等
        save_path: 保存路径
    """
    if not HAS_MPL:
        return
    
    setup_chinese_font()
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    epochs = range(len(history['train_loss']))
    
    # Loss
    axes[0, 0].plot(epochs, history['train_loss'], color=COLORS['train'], 
                    label='Train', linewidth=2)
    axes[0, 0].plot(epochs, history['test_loss'], color=COLORS['test'], 
                    label='Test', linewidth=2)
    axes[0, 0].set_xlabel('Epoch', fontsize=12)
    axes[0, 0].set_ylabel('Loss', fontsize=12)
    axes[0, 0].set_title('Loss Curve', fontsize=14, fontweight='bold')
    axes[0, 0].legend(fontsize=10)
    axes[0, 0].grid(True, alpha=0.3)
    
    # Accuracy
    axes[0, 1].plot(epochs, history['train_acc'], color=COLORS['train'], 
                    label='Train', linewidth=2)
    axes[0, 1].plot(epochs, history['test_acc'], color=COLORS['test'], 
                    label='Test', linewidth=2)
    axes[0, 1].set_xlabel('Epoch', fontsize=12)
    axes[0, 1].set_ylabel('Accuracy (%)', fontsize=12)
    axes[0, 1].set_title('Accuracy Curve', fontsize=14, fontweight='bold')
    axes[0, 1].legend(fontsize=10)
    axes[0, 1].grid(True, alpha=0.3)
    
    # Parameters (if available)
    if 'params' in history and history['params']:
        params_m = [p / 1e6 for p in history['params']]
        axes[1, 0].plot(epochs, params_m, color=COLORS['params'], linewidth=2)
        axes[1, 0].fill_between(epochs, params_m, alpha=0.3, color=COLORS['params'])
        axes[1, 0].set_xlabel('Epoch', fontsize=12)
        axes[1, 0].set_ylabel('Parameters (M)', fontsize=12)
        axes[1, 0].set_title('Parameter Evolution', fontsize=14, fontweight='bold')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 标注初始和最终
        axes[1, 0].annotate(f'Initial: {params_m[0]:.2f}M', 
                           xy=(0, params_m[0]), fontsize=9,
                           xytext=(5, params_m[0] + 0.5))
        axes[1, 0].annotate(f'Final: {params_m[-1]:.2f}M', 
                           xy=(len(params_m)-1, params_m[-1]), fontsize=9,
                           xytext=(len(params_m)-10, params_m[-1] - 0.5))
        
        # Compression
        initial = history['params'][0]
        compression = [initial / p if p > 0 else 1 for p in history['params']]
        axes[1, 1].plot(epochs, compression, color='#8E44AD', linewidth=2)
        axes[1, 1].fill_between(epochs, 1, compression, alpha=0.3, color='#8E44AD')
        axes[1, 1].axhline(y=1, color='gray', linestyle='--', alpha=0.5)
        axes[1, 1].set_xlabel('Epoch', fontsize=12)
        axes[1, 1].set_ylabel('Compression Ratio', fontsize=12)
        axes[1, 1].set_title('Compression Ratio', fontsize=14, fontweight='bold')
        axes[1, 1].grid(True, alpha=0.3)
        
        # 标注最终压缩比
        axes[1, 1].annotate(f'Final: {compression[-1]:.2f}x', 
                           xy=(len(compression)-1, compression[-1]), fontsize=11,
                           xytext=(len(compression)-15, compression[-1] + 0.1),
                           fontweight='bold', color='#8E44AD')
    else:
        axes[1, 0].text(0.5, 0.5, 'No parameter data', ha='center', va='center', 
                        fontsize=12, color='gray')
        axes[1, 1].text(0.5, 0.5, 'No compression data', ha='center', va='center',
                        fontsize=12, color='gray')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        print(f"Training curves saved to: {save_path}")
    else:
        plt.show()
    plt.close()


def plot_confusion_matrix(cm: np.ndarray, class_names: List[str], 
                         save_path: Optional[str] = None,
                         title: str = 'Confusion Matrix'):
    """绘制混淆矩阵"""
    if not HAS_MPL:
        return
    
    setup_chinese_font()
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    if HAS_SNS:
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=class_names, yticklabels=class_names, ax=ax)
    else:
        im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
        ax.figure.colorbar(im, ax=ax)
        ax.set(xticks=np.arange(cm.shape[1]),
               yticks=np.arange(cm.shape[0]),
               xticklabels=class_names,
               yticklabels=class_names)
        
        thresh = cm.max() / 2.
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, format(cm[i, j], 'd'),
                       ha="center", va="center",
                       color="white" if cm[i, j] > thresh else "black",
                       fontsize=12)
    
    ax.set_ylabel('True Label', fontsize=12)
    ax.set_xlabel('Predicted Label', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    
    fig.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        print(f"Confusion matrix saved to: {save_path}")
    else:
        plt.show()
    plt.close()


class ExperimentVisualizer:
    """
    实验可视化器
    
    用于生成 Base vs LNN 的完整对比图表
    """
    
    def __init__(self, output_dir: str = "./visualizations"):
        """
        Args:
            output_dir: 图表输出目录
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        setup_chinese_font()
    
    def load_training_log(self, log_path: str) -> pd.DataFrame:
        """加载训练日志CSV"""
        return pd.read_csv(log_path)
    
    def load_experiment_report(self, report_path: str) -> Dict:
        """加载实验报告JSON"""
        with open(report_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    def plot_accuracy_comparison(
        self, 
        base_log: pd.DataFrame, 
        lnn_log: pd.DataFrame,
        save_name: str = "accuracy_comparison.png"
    ) -> str:
        """
        绘制准确率对比图
        
        Args:
            base_log: Base训练日志
            lnn_log: LNN训练日志
            save_name: 保存文件名
        
        Returns:
            str: 保存路径
        """
        if not HAS_MPL:
            return ""
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        # 测试准确率对比
        ax1.plot(base_log['Epoch'], base_log['TestAcc'], 
                color=COLORS['base'], label='Base ResNet', linewidth=2.5)
        ax1.plot(lnn_log['Epoch'], lnn_log['TestAcc'], 
                color=COLORS['lnn'], label='LNN', linewidth=2.5)
        ax1.set_xlabel('Epoch', fontsize=12)
        ax1.set_ylabel('Test Accuracy (%)', fontsize=12)
        ax1.set_title('Test Accuracy Comparison', fontsize=14, fontweight='bold')
        ax1.legend(fontsize=11)
        ax1.grid(True, alpha=0.3)
        
        # 标注最终准确率
        base_final = base_log['TestAcc'].iloc[-1]
        lnn_final = lnn_log['TestAcc'].iloc[-1]
        ax1.axhline(y=base_final, color=COLORS['base'], linestyle='--', alpha=0.5)
        ax1.axhline(y=lnn_final, color=COLORS['lnn'], linestyle='--', alpha=0.5)
        ax1.annotate(f'{base_final:.2f}%', xy=(len(base_log)-1, base_final),
                    fontsize=10, color=COLORS['base'], fontweight='bold')
        ax1.annotate(f'{lnn_final:.2f}%', xy=(len(lnn_log)-1, lnn_final),
                    fontsize=10, color=COLORS['lnn'], fontweight='bold')
        
        # 训练准确率对比
        ax2.plot(base_log['Epoch'], base_log['TrainAcc'], 
                color=COLORS['base'], label='Base ResNet', linewidth=2.5)
        ax2.plot(lnn_log['Epoch'], lnn_log['TrainAcc'], 
                color=COLORS['lnn'], label='LNN', linewidth=2.5)
        ax2.set_xlabel('Epoch', fontsize=12)
        ax2.set_ylabel('Train Accuracy (%)', fontsize=12)
        ax2.set_title('Train Accuracy Comparison', fontsize=14, fontweight='bold')
        ax2.legend(fontsize=11)
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        save_path = self.output_dir / save_name
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        
        print(f"[Visualizer] Accuracy comparison saved: {save_path}")
        return str(save_path)
    
    def plot_loss_comparison(
        self, 
        base_log: pd.DataFrame, 
        lnn_log: pd.DataFrame,
        save_name: str = "loss_comparison.png"
    ) -> str:
        """绘制Loss对比图"""
        if not HAS_MPL:
            return ""
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        # 训练Loss
        ax1.plot(base_log['Epoch'], base_log['TrainLoss'], 
                color=COLORS['base'], label='Base ResNet', linewidth=2)
        ax1.plot(lnn_log['Epoch'], lnn_log['TrainLoss'], 
                color=COLORS['lnn'], label='LNN', linewidth=2)
        ax1.set_xlabel('Epoch', fontsize=12)
        ax1.set_ylabel('Train Loss', fontsize=12)
        ax1.set_title('Training Loss Comparison', fontsize=14, fontweight='bold')
        ax1.legend(fontsize=11)
        ax1.grid(True, alpha=0.3)
        ax1.set_yscale('log')
        
        # 测试Loss
        ax2.plot(base_log['Epoch'], base_log['TestLoss'], 
                color=COLORS['base'], label='Base ResNet', linewidth=2)
        ax2.plot(lnn_log['Epoch'], lnn_log['TestLoss'], 
                color=COLORS['lnn'], label='LNN', linewidth=2)
        ax2.set_xlabel('Epoch', fontsize=12)
        ax2.set_ylabel('Test Loss', fontsize=12)
        ax2.set_title('Test Loss Comparison', fontsize=14, fontweight='bold')
        ax2.legend(fontsize=11)
        ax2.grid(True, alpha=0.3)
        ax2.set_yscale('log')
        
        plt.tight_layout()
        
        save_path = self.output_dir / save_name
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        
        print(f"[Visualizer] Loss comparison saved: {save_path}")
        return str(save_path)
    
    def plot_parameter_evolution(
        self, 
        base_log: pd.DataFrame, 
        lnn_log: pd.DataFrame,
        save_name: str = "parameter_evolution.png"
    ) -> str:
        """绘制参数量演化对比图"""
        if not HAS_MPL:
            return ""
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        # 参数量演化
        base_params = base_log['Params'] / 1e6
        lnn_params = lnn_log['Params'] / 1e6
        
        ax1.plot(base_log['Epoch'], base_params, 
                color=COLORS['base'], label='Base ResNet', linewidth=2.5)
        ax1.plot(lnn_log['Epoch'], lnn_params, 
                color=COLORS['lnn'], label='LNN', linewidth=2.5)
        ax1.fill_between(lnn_log['Epoch'], lnn_params, alpha=0.2, color=COLORS['lnn'])
        
        ax1.set_xlabel('Epoch', fontsize=12)
        ax1.set_ylabel('Parameters (M)', fontsize=12)
        ax1.set_title('Parameter Count Evolution', fontsize=14, fontweight='bold')
        ax1.legend(fontsize=11)
        ax1.grid(True, alpha=0.3)
        
        # 标注
        ax1.annotate(f'Base: {base_params.iloc[0]:.2f}M (fixed)', 
                    xy=(0, base_params.iloc[0]), fontsize=10, color=COLORS['base'])
        ax1.annotate(f'LNN Final: {lnn_params.iloc[-1]:.2f}M', 
                    xy=(len(lnn_params)-1, lnn_params.iloc[-1]), fontsize=10, color=COLORS['lnn'])
        
        # 压缩比演化
        initial_params = lnn_log['Params'].iloc[0]
        compression = [initial_params / p if p > 0 else 1 for p in lnn_log['Params']]
        
        ax2.plot(lnn_log['Epoch'], compression, color=COLORS['params'], linewidth=2.5)
        ax2.fill_between(lnn_log['Epoch'], 1, compression, alpha=0.3, color=COLORS['params'])
        ax2.axhline(y=1, color='gray', linestyle='--', alpha=0.5, label='No compression')
        
        ax2.set_xlabel('Epoch', fontsize=12)
        ax2.set_ylabel('Compression Ratio', fontsize=12)
        ax2.set_title('LNN Compression Ratio', fontsize=14, fontweight='bold')
        ax2.legend(fontsize=11)
        ax2.grid(True, alpha=0.3)
        
        # 标注最终压缩比
        final_compression = compression[-1]
        ax2.annotate(f'Final: {final_compression:.2f}x', 
                    xy=(len(compression)-1, final_compression),
                    xytext=(len(compression)-10, final_compression + 0.1),
                    fontsize=12, fontweight='bold', color=COLORS['params'],
                    arrowprops=dict(arrowstyle='->', color=COLORS['params']))
        
        plt.tight_layout()
        
        save_path = self.output_dir / save_name
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        
        print(f"[Visualizer] Parameter evolution saved: {save_path}")
        return str(save_path)
    
    def plot_lnn_evolution_details(
        self, 
        lnn_log: pd.DataFrame,
        surgery_log: Optional[pd.DataFrame] = None,
        save_name: str = "lnn_evolution_details.png"
    ) -> str:
        """
        绘制LNN进化详情图（Fisher熵、手术事件等）
        """
        if not HAS_MPL:
            return ""
        
        fig = plt.figure(figsize=(16, 10))
        gs = GridSpec(2, 2, figure=fig, hspace=0.3, wspace=0.25)
        
        # 1. Fisher熵演化
        ax1 = fig.add_subplot(gs[0, 0])
        if 'FisherEntropy' in lnn_log.columns:
            ax1.plot(lnn_log['Epoch'], lnn_log['FisherEntropy'], 
                    color=COLORS['entropy'], linewidth=2)
            ax1.fill_between(lnn_log['Epoch'], lnn_log['FisherEntropy'], 
                           alpha=0.3, color=COLORS['entropy'])
        ax1.set_xlabel('Epoch', fontsize=12)
        ax1.set_ylabel('Fisher Entropy', fontsize=12)
        ax1.set_title('Fisher Information Entropy', fontsize=14, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        
        # 2. 进化阶段标注
        ax2 = fig.add_subplot(gs[0, 1])
        if 'Phase' in lnn_log.columns:
            phase_colors = {'exploration': COLORS['explore'], 
                          'convergence': COLORS['converge'], 
                          'finetuning': COLORS['finetune']}
            
            # 准确率曲线 + 阶段背景
            current_phase = lnn_log['Phase'].iloc[0]
            start_epoch = 0
            
            for i, row in lnn_log.iterrows():
                if row['Phase'] != current_phase or i == len(lnn_log) - 1:
                    end_epoch = row['Epoch'] if i == len(lnn_log) - 1 else row['Epoch'] - 1
                    color = phase_colors.get(current_phase, 'gray')
                    ax2.axvspan(start_epoch, end_epoch + 0.5, alpha=0.2, color=color)
                    start_epoch = row['Epoch']
                    current_phase = row['Phase']
            
            ax2.plot(lnn_log['Epoch'], lnn_log['TestAcc'], 
                    color=COLORS['lnn'], linewidth=2, label='Test Accuracy')
            
            # 图例
            patches = [mpatches.Patch(color=c, alpha=0.3, label=n.capitalize()) 
                      for n, c in phase_colors.items()]
            ax2.legend(handles=patches, loc='lower right', fontsize=9)
        
        ax2.set_xlabel('Epoch', fontsize=12)
        ax2.set_ylabel('Test Accuracy (%)', fontsize=12)
        ax2.set_title('Accuracy with Evolution Phases', fontsize=14, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        
        # 3. 手术事件分布
        ax3 = fig.add_subplot(gs[1, 0])
        if surgery_log is not None and len(surgery_log) > 0:
            epochs = surgery_log['Epoch']
            pruned = surgery_log['TotalPruned']
            grown = surgery_log['TotalGrown']
            
            width = 0.35
            x = np.arange(len(epochs))
            
            ax3.bar(x - width/2, pruned, width, label='Pruned', color=COLORS['prune'], alpha=0.8)
            ax3.bar(x + width/2, grown, width, label='Grown', color=COLORS['grow'], alpha=0.8)
            
            ax3.set_xlabel('Surgery Event', fontsize=12)
            ax3.set_ylabel('Neuron Count', fontsize=12)
            ax3.set_title('Surgery Events Distribution', fontsize=14, fontweight='bold')
            ax3.legend(fontsize=10)
            ax3.grid(True, alpha=0.3, axis='y')
            
            if len(epochs) <= 20:
                ax3.set_xticks(x)
                ax3.set_xticklabels([f'E{e}' for e in epochs], rotation=45, ha='right')
        else:
            ax3.text(0.5, 0.5, 'No surgery data available', ha='center', va='center', fontsize=12)
        
        # 4. 累计剪枝/生长统计
        ax4 = fig.add_subplot(gs[1, 1])
        if surgery_log is not None and len(surgery_log) > 0:
            cum_pruned = surgery_log['TotalPruned'].cumsum()
            cum_grown = surgery_log['TotalGrown'].cumsum()
            
            ax4.plot(range(len(cum_pruned)), cum_pruned, 
                    color=COLORS['prune'], linewidth=2, label='Cumulative Pruned')
            ax4.plot(range(len(cum_grown)), cum_grown, 
                    color=COLORS['grow'], linewidth=2, label='Cumulative Grown')
            ax4.fill_between(range(len(cum_pruned)), cum_pruned, cum_grown, 
                           alpha=0.2, color='gray')
            
            ax4.set_xlabel('Surgery Event', fontsize=12)
            ax4.set_ylabel('Cumulative Count', fontsize=12)
            ax4.set_title('Cumulative Surgery Statistics', fontsize=14, fontweight='bold')
            ax4.legend(fontsize=10)
            ax4.grid(True, alpha=0.3)
            
            # 标注最终值
            ax4.annotate(f'Total Pruned: {int(cum_pruned.iloc[-1])}', 
                        xy=(len(cum_pruned)-1, cum_pruned.iloc[-1]),
                        fontsize=10, color=COLORS['prune'])
            ax4.annotate(f'Total Grown: {int(cum_grown.iloc[-1])}', 
                        xy=(len(cum_grown)-1, cum_grown.iloc[-1]),
                        fontsize=10, color=COLORS['grow'])
        else:
            ax4.text(0.5, 0.5, 'No surgery data available', ha='center', va='center', fontsize=12)
        
        plt.suptitle('LNN Evolution Analysis', fontsize=16, fontweight='bold', y=1.02)
        
        save_path = self.output_dir / save_name
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        
        print(f"[Visualizer] LNN evolution details saved: {save_path}")
        return str(save_path)
    
    def plot_layer_evolution_heatmap(
        self,
        layer_log: pd.DataFrame,
        save_name: str = "layer_evolution_heatmap.png"
    ) -> str:
        """绘制层级神经元变化热力图"""
        if not HAS_MPL:
            return ""
        
        # 提取层数据（排除Epoch和Timestamp列）
        layer_cols = [c for c in layer_log.columns if c not in ['Epoch', 'Timestamp']]
        
        if not layer_cols:
            print("[Visualizer] No layer data available for heatmap")
            return ""
        
        # 准备热力图数据
        data = layer_log[layer_cols].values.T
        epochs = layer_log['Epoch'].values
        
        fig, ax = plt.subplots(figsize=(14, max(6, len(layer_cols) * 0.3)))
        
        if HAS_SNS:
            sns.heatmap(data, ax=ax, cmap='YlGnBu', 
                       xticklabels=[f'E{e}' for e in epochs[::max(1, len(epochs)//20)]],
                       yticklabels=layer_cols, cbar_kws={'label': 'Neurons/Channels'})
        else:
            im = ax.imshow(data, aspect='auto', cmap='YlGnBu')
            ax.set_yticks(range(len(layer_cols)))
            ax.set_yticklabels(layer_cols)
            plt.colorbar(im, ax=ax, label='Neurons/Channels')
        
        ax.set_xlabel('Epoch', fontsize=12)
        ax.set_ylabel('Layer', fontsize=12)
        ax.set_title('Layer-wise Neuron Count Evolution', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        
        save_path = self.output_dir / save_name
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        
        print(f"[Visualizer] Layer evolution heatmap saved: {save_path}")
        return str(save_path)
    
    def plot_comparison_dashboard(
        self,
        base_log: pd.DataFrame,
        lnn_log: pd.DataFrame,
        base_summary: Dict,
        lnn_summary: Dict,
        save_name: str = "comparison_dashboard.png"
    ) -> str:
        """
        绘制完整对比仪表板
        """
        if not HAS_MPL:
            return ""
        
        fig = plt.figure(figsize=(18, 12))
        gs = GridSpec(3, 3, figure=fig, hspace=0.35, wspace=0.3)
        
        # 1. 准确率曲线对比 (大图)
        ax1 = fig.add_subplot(gs[0, :2])
        ax1.plot(base_log['Epoch'], base_log['TestAcc'], 
                color=COLORS['base'], label='Base ResNet', linewidth=2.5)
        ax1.plot(lnn_log['Epoch'], lnn_log['TestAcc'], 
                color=COLORS['lnn'], label='LNN', linewidth=2.5)
        ax1.set_xlabel('Epoch', fontsize=12)
        ax1.set_ylabel('Test Accuracy (%)', fontsize=12)
        ax1.set_title('Test Accuracy Comparison', fontsize=14, fontweight='bold')
        ax1.legend(fontsize=11, loc='lower right')
        ax1.grid(True, alpha=0.3)
        
        # 2. 关键指标对比 (柱状图)
        ax2 = fig.add_subplot(gs[0, 2])
        metrics = ['Accuracy', 'Params (M)', 'Compression']
        base_vals = [
            base_summary.get('final_test_acc', base_summary.get('final_val_acc', 0)),
            base_summary.get('final_params', 0) / 1e6,
            1.0
        ]
        lnn_vals = [
            lnn_summary.get('final_test_acc', lnn_summary.get('final_val_acc', 0)),
            lnn_summary.get('final_params', 0) / 1e6,
            lnn_summary.get('compression_ratio', 1.0)
        ]
        
        x = np.arange(len(metrics))
        width = 0.35
        
        bars1 = ax2.bar(x - width/2, base_vals, width, label='Base', color=COLORS['base'], alpha=0.8)
        bars2 = ax2.bar(x + width/2, lnn_vals, width, label='LNN', color=COLORS['lnn'], alpha=0.8)
        
        ax2.set_ylabel('Value', fontsize=12)
        ax2.set_title('Key Metrics Comparison', fontsize=14, fontweight='bold')
        ax2.set_xticks(x)
        ax2.set_xticklabels(metrics, fontsize=10)
        ax2.legend(fontsize=10)
        ax2.grid(True, alpha=0.3, axis='y')
        
        # 添加数值标签
        for bar, val in zip(bars1, base_vals):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                    f'{val:.2f}', ha='center', va='bottom', fontsize=9)
        for bar, val in zip(bars2, lnn_vals):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                    f'{val:.2f}', ha='center', va='bottom', fontsize=9)
        
        # 3. 参数量演化
        ax3 = fig.add_subplot(gs[1, 0])
        ax3.plot(base_log['Epoch'], base_log['Params']/1e6, 
                color=COLORS['base'], label='Base', linewidth=2)
        ax3.plot(lnn_log['Epoch'], lnn_log['Params']/1e6, 
                color=COLORS['lnn'], label='LNN', linewidth=2)
        ax3.fill_between(lnn_log['Epoch'], lnn_log['Params']/1e6, alpha=0.2, color=COLORS['lnn'])
        ax3.set_xlabel('Epoch', fontsize=11)
        ax3.set_ylabel('Parameters (M)', fontsize=11)
        ax3.set_title('Parameter Evolution', fontsize=13, fontweight='bold')
        ax3.legend(fontsize=10)
        ax3.grid(True, alpha=0.3)
        
        # 4. Loss对比
        ax4 = fig.add_subplot(gs[1, 1])
        ax4.plot(base_log['Epoch'], base_log['TrainLoss'], 
                color=COLORS['base'], label='Base', linewidth=2)
        ax4.plot(lnn_log['Epoch'], lnn_log['TrainLoss'], 
                color=COLORS['lnn'], label='LNN', linewidth=2)
        ax4.set_xlabel('Epoch', fontsize=11)
        ax4.set_ylabel('Train Loss', fontsize=11)
        ax4.set_title('Training Loss', fontsize=13, fontweight='bold')
        ax4.legend(fontsize=10)
        ax4.grid(True, alpha=0.3)
        ax4.set_yscale('log')
        
        # 5. Fisher熵 (LNN)
        ax5 = fig.add_subplot(gs[1, 2])
        if 'FisherEntropy' in lnn_log.columns:
            ax5.plot(lnn_log['Epoch'], lnn_log['FisherEntropy'], 
                    color=COLORS['entropy'], linewidth=2)
            ax5.fill_between(lnn_log['Epoch'], lnn_log['FisherEntropy'], 
                           alpha=0.3, color=COLORS['entropy'])
        ax5.set_xlabel('Epoch', fontsize=11)
        ax5.set_ylabel('Fisher Entropy', fontsize=11)
        ax5.set_title('LNN Fisher Entropy', fontsize=13, fontweight='bold')
        ax5.grid(True, alpha=0.3)
        
        # 6. 训练时间对比
        ax6 = fig.add_subplot(gs[2, 0])
        times = ['Base', 'LNN']
        time_vals = [
            base_summary.get('total_training_time', 0) / 60,
            lnn_summary.get('total_training_time', 0) / 60
        ]
        bars = ax6.bar(times, time_vals, color=[COLORS['base'], COLORS['lnn']], alpha=0.8)
        ax6.set_ylabel('Training Time (min)', fontsize=11)
        ax6.set_title('Training Time', fontsize=13, fontweight='bold')
        ax6.grid(True, alpha=0.3, axis='y')
        
        for bar, val in zip(bars, time_vals):
            ax6.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                    f'{val:.1f}min', ha='center', va='bottom', fontsize=10, fontweight='bold')
        
        # 7. 压缩比演化
        ax7 = fig.add_subplot(gs[2, 1])
        if 'Compression' in lnn_log.columns:
            compression = [float(c) for c in lnn_log['Compression']]
        else:
            initial = lnn_log['Params'].iloc[0]
            compression = [initial / p if p > 0 else 1 for p in lnn_log['Params']]
        
        ax7.plot(lnn_log['Epoch'], compression, color=COLORS['params'], linewidth=2)
        ax7.fill_between(lnn_log['Epoch'], 1, compression, alpha=0.3, color=COLORS['params'])
        ax7.axhline(y=1, color='gray', linestyle='--', alpha=0.5)
        ax7.set_xlabel('Epoch', fontsize=11)
        ax7.set_ylabel('Compression Ratio', fontsize=11)
        ax7.set_title('LNN Compression', fontsize=13, fontweight='bold')
        ax7.grid(True, alpha=0.3)
        
        # 8. 总结统计面板
        ax8 = fig.add_subplot(gs[2, 2])
        ax8.axis('off')
        
        summary_text = f"""
╔══════════════════════════════════════╗
║      EXPERIMENT SUMMARY              ║
╠══════════════════════════════════════╣
║  Base ResNet                         ║
║    • Final Accuracy: {base_vals[0]:.2f}%           ║
║    • Parameters: {base_vals[1]:.2f}M              ║
║    • Time: {time_vals[0]:.1f} min                  ║
╠══════════════════════════════════════╣
║  LNN                                 ║
║    • Final Accuracy: {lnn_vals[0]:.2f}%           ║
║    • Parameters: {lnn_vals[1]:.2f}M              ║
║    • Compression: {lnn_vals[2]:.2f}x              ║
║    • Time: {time_vals[1]:.1f} min                  ║
╠══════════════════════════════════════╣
║  Δ Accuracy: {lnn_vals[0] - base_vals[0]:+.2f}%                 ║
║  Param Reduction: {(1 - lnn_vals[1]/base_vals[1])*100:.1f}%           ║
╚══════════════════════════════════════╝
"""
        ax8.text(0.1, 0.5, summary_text, fontfamily='monospace', fontsize=10,
                verticalalignment='center', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.suptitle('Base ResNet vs LNN Comparison Dashboard', 
                    fontsize=18, fontweight='bold', y=1.02)
        
        save_path = self.output_dir / save_name
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        
        print(f"[Visualizer] Comparison dashboard saved: {save_path}")
        return str(save_path)
    
    def generate_all_visualizations(
        self,
        base_experiment_dir: str,
        lnn_experiment_dir: str
    ) -> Dict[str, str]:
        """
        生成所有可视化图表
        
        Args:
            base_experiment_dir: Base实验目录
            lnn_experiment_dir: LNN实验目录
        
        Returns:
            Dict[图表名称, 保存路径]
        """
        results = {}
        
        # 加载数据
        base_dir = Path(base_experiment_dir)
        lnn_dir = Path(lnn_experiment_dir)
        
        base_log = self.load_training_log(base_dir / "training_log.csv")
        lnn_log = self.load_training_log(lnn_dir / "training_log.csv")
        
        base_report = self.load_experiment_report(base_dir / "final_report.json")
        lnn_report = self.load_experiment_report(lnn_dir / "final_report.json")
        
        base_summary = base_report.get('summary', {})
        lnn_summary = lnn_report.get('summary', {})
        
        # 生成各类图表
        results['accuracy_comparison'] = self.plot_accuracy_comparison(base_log, lnn_log)
        results['loss_comparison'] = self.plot_loss_comparison(base_log, lnn_log)
        results['parameter_evolution'] = self.plot_parameter_evolution(base_log, lnn_log)
        
        # LNN专属图表
        surgery_log_path = lnn_dir / "surgery_log.csv"
        if surgery_log_path.exists():
            surgery_log = pd.read_csv(surgery_log_path)
            results['lnn_evolution'] = self.plot_lnn_evolution_details(lnn_log, surgery_log)
        else:
            results['lnn_evolution'] = self.plot_lnn_evolution_details(lnn_log)
        
        # 层级热力图
        layer_log_path = lnn_dir / "layer_evolution.csv"
        if layer_log_path.exists():
            layer_log = pd.read_csv(layer_log_path)
            if len(layer_log.columns) > 2:  # 有层数据
                results['layer_heatmap'] = self.plot_layer_evolution_heatmap(layer_log)
        
        # 综合仪表板
        results['dashboard'] = self.plot_comparison_dashboard(
            base_log, lnn_log, base_summary, lnn_summary
        )
        
        print(f"\n[Visualizer] Generated {len(results)} visualizations in {self.output_dir}")
        return results


def generate_comparison_report_visualizations(
    base_report_path: str,
    lnn_report_path: str,
    output_dir: str = "./visualizations"
) -> Dict[str, str]:
    """
    便捷函数：从实验报告生成所有可视化
    
    Args:
        base_report_path: Base实验报告路径 (final_report.json)
        lnn_report_path: LNN实验报告路径 (final_report.json)
        output_dir: 输出目录
    
    Returns:
        Dict[图表名称, 保存路径]
    """
    base_dir = str(Path(base_report_path).parent)
    lnn_dir = str(Path(lnn_report_path).parent)
    
    visualizer = ExperimentVisualizer(output_dir)
    return visualizer.generate_all_visualizations(base_dir, lnn_dir)
