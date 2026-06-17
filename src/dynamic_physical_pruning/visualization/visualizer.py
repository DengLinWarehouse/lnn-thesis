# -*- coding: utf-8 -*-
"""
DynamicPruningVisualizer - DPP可视化工具
=============================

提供训练过程和网络结构的可视化分析功能。

创建日期: 2025-12-25
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np

try:
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from matplotlib.gridspec import GridSpec
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

try:
    import seaborn as sns
    HAS_SEABORN = True
except ImportError:
    HAS_SEABORN = False


class DynamicPruningVisualizer:
    """
    DPP可视化工具
    
    支持的可视化：
    1. 训练曲线（损失、准确率）
    2. 稀疏度变化曲线
    3. 进化阶段分析
    4. 网络结构热力图
    5. 进化事件时间线
    
    Args:
        experiment_dir: 实验目录路径
        style: matplotlib样式
        figsize: 默认图片大小
    """
    
    def __init__(
        self,
        experiment_dir: str = None,
        style: str = 'seaborn-v0_8-whitegrid',
        figsize: Tuple[int, int] = (12, 8),
        dpi: int = 100
    ):
        if not HAS_MATPLOTLIB:
            raise ImportError("matplotlib is required for visualization. "
                            "Install with: pip install matplotlib")
        
        self.experiment_dir = Path(experiment_dir) if experiment_dir else None
        self.figsize = figsize
        self.dpi = dpi
        
        # 设置样式
        try:
            plt.style.use(style)
        except:
            plt.style.use('default')
        
        if HAS_SEABORN:
            sns.set_palette("husl")
        
        # 数据缓存
        self._epochs_data = None
        self._config = None
        self._summary = None
        
        if self.experiment_dir:
            self._load_data()
    
    def _load_data(self):
        """加载实验数据"""
        epochs_path = self.experiment_dir / 'epochs.json'
        if epochs_path.exists():
            with open(epochs_path, 'r', encoding='utf-8') as f:
                self._epochs_data = json.load(f)
        
        config_path = self.experiment_dir / 'config.json'
        if config_path.exists():
            with open(config_path, 'r', encoding='utf-8') as f:
                self._config = json.load(f)
        
        summary_path = self.experiment_dir / 'summary.json'
        if summary_path.exists():
            with open(summary_path, 'r', encoding='utf-8') as f:
                self._summary = json.load(f)
    
    def set_data(self, epochs_data: List[Dict], config: Dict = None):
        """直接设置数据"""
        self._epochs_data = epochs_data
        self._config = config
    
    def _get_phase_colors(self) -> Dict[str, str]:
        """获取阶段颜色映射"""
        return {
            'warmup': '#95a5a6',      # 灰色
            'exploration': '#e74c3c',  # 红色
            'convergence': '#3498db',  # 蓝色
            'finetuning': '#2ecc71',   # 绿色
        }
    
    def _add_phase_background(self, ax, epochs: List[int], phases: List[str]):
        """添加阶段背景色"""
        colors = self._get_phase_colors()
        
        current_phase = phases[0]
        start = epochs[0]
        
        for i, (epoch, phase) in enumerate(zip(epochs, phases)):
            if phase != current_phase or i == len(epochs) - 1:
                end = epochs[i-1] if phase != current_phase else epoch
                ax.axvspan(start, end, alpha=0.1, color=colors.get(current_phase, '#cccccc'))
                current_phase = phase
                start = epoch
    
    def plot_training_curves(self, save_path: str = None, show: bool = True) -> plt.Figure:
        """
        绘制训练曲线
        
        包含：
        - 训练/验证损失
        - 训练/验证准确率
        - 阶段背景色
        """
        if self._epochs_data is None:
            raise ValueError("No data loaded")
        
        fig, axes = plt.subplots(2, 1, figsize=self.figsize, dpi=self.dpi)
        
        epochs = [e['epoch'] for e in self._epochs_data]
        phases = [e['phase'] for e in self._epochs_data]
        train_loss = [e['train_loss'] for e in self._epochs_data]
        val_loss = [e['val_loss'] for e in self._epochs_data]
        train_acc = [e['train_acc'] for e in self._epochs_data]
        val_acc = [e['val_acc'] for e in self._epochs_data]
        
        # 损失曲线
        ax1 = axes[0]
        self._add_phase_background(ax1, epochs, phases)
        ax1.plot(epochs, train_loss, 'b-', label='Train Loss', linewidth=2)
        ax1.plot(epochs, val_loss, 'r-', label='Val Loss', linewidth=2)
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.set_title('Training and Validation Loss')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 准确率曲线
        ax2 = axes[1]
        self._add_phase_background(ax2, epochs, phases)
        ax2.plot(epochs, train_acc, 'b-', label='Train Acc', linewidth=2)
        ax2.plot(epochs, val_acc, 'r-', label='Val Acc', linewidth=2)
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy')
        ax2.set_title('Training and Validation Accuracy')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 添加图例
        self._add_phase_legend(fig)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
        
        if show:
            plt.show()
        
        return fig
    
    def plot_sparsity_curves(self, save_path: str = None, show: bool = True) -> plt.Figure:
        """
        绘制稀疏度变化曲线
        """
        if self._epochs_data is None:
            raise ValueError("No data loaded")
        
        fig, axes = plt.subplots(2, 1, figsize=self.figsize, dpi=self.dpi)
        
        epochs = [e['epoch'] for e in self._epochs_data]
        phases = [e['phase'] for e in self._epochs_data]
        conn_sparsity = [e.get('connection_sparsity', 0) for e in self._epochs_data]
        filter_sparsity = [e.get('filter_sparsity', 0) for e in self._epochs_data]
        
        # 稀疏度曲线
        ax1 = axes[0]
        self._add_phase_background(ax1, epochs, phases)
        ax1.plot(epochs, conn_sparsity, 'b-', label='Connection Sparsity', linewidth=2)
        ax1.plot(epochs, filter_sparsity, 'r-', label='Filter Sparsity', linewidth=2)
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Sparsity')
        ax1.set_title('Network Sparsity Over Training')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.set_ylim(0, 1)
        
        # 进化率曲线
        ax2 = axes[1]
        filter_prune = [e.get('filter_prune_ratio', 0) for e in self._epochs_data]
        conn_prune = [e.get('connection_prune_ratio', 0) for e in self._epochs_data]
        filter_grow = [e.get('filter_grow_ratio', 0) for e in self._epochs_data]
        conn_grow = [e.get('connection_grow_ratio', 0) for e in self._epochs_data]
        
        self._add_phase_background(ax2, epochs, phases)
        ax2.plot(epochs, filter_prune, 'r-', label='Filter Prune', linewidth=2)
        ax2.plot(epochs, conn_prune, 'b-', label='Conn Prune', linewidth=2)
        ax2.plot(epochs, filter_grow, 'r--', label='Filter Grow', linewidth=2)
        ax2.plot(epochs, conn_grow, 'b--', label='Conn Grow', linewidth=2)
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Ratio')
        ax2.set_title('Evolution Rates Over Training')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        self._add_phase_legend(fig)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
        
        if show:
            plt.show()
        
        return fig
    
    def plot_comprehensive(self, save_path: str = None, show: bool = True) -> plt.Figure:
        """
        绘制综合分析图
        
        包含：
        - 训练曲线
        - 稀疏度曲线
        - 进化阶段
        - 性能指标
        """
        if self._epochs_data is None:
            raise ValueError("No data loaded")
        
        fig = plt.figure(figsize=(16, 12), dpi=self.dpi)
        gs = GridSpec(3, 2, figure=fig, hspace=0.3, wspace=0.3)
        
        epochs = [e['epoch'] for e in self._epochs_data]
        phases = [e['phase'] for e in self._epochs_data]
        
        # 1. 损失曲线
        ax1 = fig.add_subplot(gs[0, 0])
        train_loss = [e['train_loss'] for e in self._epochs_data]
        val_loss = [e['val_loss'] for e in self._epochs_data]
        self._add_phase_background(ax1, epochs, phases)
        ax1.plot(epochs, train_loss, 'b-', label='Train', linewidth=2)
        ax1.plot(epochs, val_loss, 'r-', label='Val', linewidth=2)
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.set_title('Loss Curves')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. 准确率曲线
        ax2 = fig.add_subplot(gs[0, 1])
        train_acc = [e['train_acc'] for e in self._epochs_data]
        val_acc = [e['val_acc'] for e in self._epochs_data]
        self._add_phase_background(ax2, epochs, phases)
        ax2.plot(epochs, train_acc, 'b-', label='Train', linewidth=2)
        ax2.plot(epochs, val_acc, 'r-', label='Val', linewidth=2)
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy')
        ax2.set_title('Accuracy Curves')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. 稀疏度曲线
        ax3 = fig.add_subplot(gs[1, 0])
        conn_sparsity = [e.get('connection_sparsity', 0) for e in self._epochs_data]
        filter_sparsity = [e.get('filter_sparsity', 0) for e in self._epochs_data]
        self._add_phase_background(ax3, epochs, phases)
        ax3.plot(epochs, conn_sparsity, 'b-', label='Connection', linewidth=2)
        ax3.plot(epochs, filter_sparsity, 'r-', label='Filter', linewidth=2)
        ax3.set_xlabel('Epoch')
        ax3.set_ylabel('Sparsity')
        ax3.set_title('Sparsity Over Training')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        ax3.set_ylim(0, 1)
        
        # 4. 进化率曲线
        ax4 = fig.add_subplot(gs[1, 1])
        filter_prune = [e.get('filter_prune_ratio', 0) for e in self._epochs_data]
        conn_prune = [e.get('connection_prune_ratio', 0) for e in self._epochs_data]
        self._add_phase_background(ax4, epochs, phases)
        ax4.plot(epochs, filter_prune, 'r-', label='Filter Prune', linewidth=2)
        ax4.plot(epochs, conn_prune, 'b-', label='Conn Prune', linewidth=2)
        ax4.set_xlabel('Epoch')
        ax4.set_ylabel('Prune Ratio')
        ax4.set_title('Prune Rates')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        # 5. 阶段分布饼图
        ax5 = fig.add_subplot(gs[2, 0])
        phase_counts = {}
        for phase in phases:
            phase_counts[phase] = phase_counts.get(phase, 0) + 1
        
        colors = self._get_phase_colors()
        pie_colors = [colors.get(p, '#cccccc') for p in phase_counts.keys()]
        ax5.pie(phase_counts.values(), labels=phase_counts.keys(), 
                colors=pie_colors, autopct='%1.1f%%', startangle=90)
        ax5.set_title('Training Phase Distribution')
        
        # 6. 性能摘要文本
        ax6 = fig.add_subplot(gs[2, 1])
        ax6.axis('off')
        
        if self._summary:
            summary_text = f"""
实验摘要
========
实验名称: {self._summary.get('experiment_name', 'N/A')}
模型类型: {self._summary.get('model_type', 'N/A')}
总轮数: {self._summary.get('total_epochs', 'N/A')}
总时间: {self._summary.get('total_time', 0):.2f}s

最佳验证准确率: {self._summary.get('best_val_acc', 0):.4f}
最佳轮次: {self._summary.get('best_epoch', 'N/A')}

最终连接稀疏度: {self._summary.get('final_connection_sparsity', 0):.1%}
最终Filter稀疏度: {self._summary.get('final_filter_sparsity', 0):.1%}
            """
        else:
            summary_text = "摘要数据不可用"
        
        ax6.text(0.1, 0.5, summary_text, fontsize=12, family='monospace',
                 verticalalignment='center', transform=ax6.transAxes,
                 bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        # 添加阶段图例
        self._add_phase_legend(fig)
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
        
        if show:
            plt.show()
        
        return fig
    
    def _add_phase_legend(self, fig: plt.Figure):
        """添加阶段图例"""
        colors = self._get_phase_colors()
        patches = [mpatches.Patch(color=c, alpha=0.3, label=p.capitalize()) 
                   for p, c in colors.items()]
        fig.legend(handles=patches, loc='upper center', ncol=4,
                  bbox_to_anchor=(0.5, 0.02), fontsize=10)
    
    def plot_layer_sparsity_heatmap(self, layer_stats: Dict, 
                                     save_path: str = None, show: bool = True) -> plt.Figure:
        """
        绘制层稀疏度热力图
        
        Args:
            layer_stats: 从model.get_layer_stats()获取的统计信息
        """
        if not HAS_SEABORN:
            raise ImportError("seaborn is required for heatmap. "
                            "Install with: pip install seaborn")
        
        # 解析层统计
        layers_data = []
        layer_names = []
        
        for layer_name, blocks in layer_stats.get('layers', {}).items():
            for i, block in enumerate(blocks):
                name = f"{layer_name}_block{i}"
                layer_names.append(name)
                
                # 提取稀疏度
                if isinstance(block, dict):
                    conn_sp = float(block.get('sparsity', '0%').rstrip('%')) / 100
                    filter_sp = float(block.get('filter_sparsity', '0%').rstrip('%')) / 100
                else:
                    conn_sp = filter_sp = 0
                
                layers_data.append({
                    'name': name,
                    'connection_sparsity': conn_sp,
                    'filter_sparsity': filter_sp,
                })
        
        if not layers_data:
            print("No layer data available for heatmap")
            return None
        
        # 创建热力图数据
        conn_sparsity = [d['connection_sparsity'] for d in layers_data]
        filter_sparsity = [d['filter_sparsity'] for d in layers_data]
        
        fig, ax = plt.subplots(figsize=(14, 6), dpi=self.dpi)
        
        data = np.array([conn_sparsity, filter_sparsity])
        
        sns.heatmap(data, ax=ax, annot=True, fmt='.2f', cmap='YlOrRd',
                   xticklabels=layer_names, yticklabels=['Connection', 'Filter'],
                   cbar_kws={'label': 'Sparsity'})
        
        ax.set_title('Layer-wise Sparsity Heatmap')
        ax.set_xlabel('Layer')
        ax.set_ylabel('Sparsity Type')
        
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
        
        if show:
            plt.show()
        
        return fig
    
    def compare_experiments(self, experiment_dirs: List[str], 
                           labels: List[str] = None,
                           save_path: str = None, show: bool = True) -> plt.Figure:
        """
        比较多个实验
        
        Args:
            experiment_dirs: 实验目录列表
            labels: 实验标签
        """
        if labels is None:
            labels = [Path(d).name for d in experiment_dirs]
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=self.dpi)
        
        for exp_dir, label in zip(experiment_dirs, labels):
            epochs_path = Path(exp_dir) / 'epochs.json'
            if not epochs_path.exists():
                continue
            
            with open(epochs_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            epochs = [e['epoch'] for e in data]
            
            # 验证准确率
            axes[0, 0].plot(epochs, [e['val_acc'] for e in data], label=label, linewidth=2)
            
            # 验证损失
            axes[0, 1].plot(epochs, [e['val_loss'] for e in data], label=label, linewidth=2)
            
            # 连接稀疏度
            axes[1, 0].plot(epochs, [e.get('connection_sparsity', 0) for e in data], 
                           label=label, linewidth=2)
            
            # Filter稀疏度
            axes[1, 1].plot(epochs, [e.get('filter_sparsity', 0) for e in data], 
                           label=label, linewidth=2)
        
        axes[0, 0].set_title('Validation Accuracy')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        axes[0, 1].set_title('Validation Loss')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        axes[1, 0].set_title('Connection Sparsity')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Sparsity')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        axes[1, 1].set_title('Filter Sparsity')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Sparsity')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
        
        if show:
            plt.show()
        
        return fig
    
    def save_all_plots(self, output_dir: str = None):
        """保存所有图表"""
        if output_dir is None:
            output_dir = self.experiment_dir / 'plots'
        else:
            output_dir = Path(output_dir)
        
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # 保存各种图表
        self.plot_training_curves(
            save_path=output_dir / 'training_curves.png', show=False
        )
        plt.close()
        
        self.plot_sparsity_curves(
            save_path=output_dir / 'sparsity_curves.png', show=False
        )
        plt.close()
        
        self.plot_comprehensive(
            save_path=output_dir / 'comprehensive.png', show=False
        )
        plt.close()
        
        print(f"所有图表已保存至: {output_dir}")
    
    def generate_comparison_charts(self, experiment_dirs: List[str]) -> Dict[str, str]:
        """
        生成多实验对比图表
        
        Args:
            experiment_dirs: 实验目录列表
            
        Returns:
            生成的图表路径字典
        """
        output_dir = Path(self.experiment_dir) if self.experiment_dir else Path('./visualizations')
        output_dir.mkdir(parents=True, exist_ok=True)
        
        results = {}
        
        # 生成对比图
        comparison_path = output_dir / 'experiments_comparison.png'
        self.compare_experiments(
            experiment_dirs=experiment_dirs,
            save_path=str(comparison_path),
            show=False
        )
        plt.close()
        results['comparison'] = str(comparison_path)
        
        # 为每个实验生成单独的综合图
        for exp_dir in experiment_dirs:
            exp_dir = Path(exp_dir)
            if exp_dir.exists():
                exp_name = exp_dir.name
                
                # 临时加载该实验数据
                epochs_path = exp_dir / 'epochs.json'
                if epochs_path.exists():
                    with open(epochs_path, 'r', encoding='utf-8') as f:
                        self._epochs_data = json.load(f)
                    
                    summary_path = exp_dir / 'summary.json'
                    if summary_path.exists():
                        with open(summary_path, 'r', encoding='utf-8') as f:
                            self._summary = json.load(f)
                    
                    # 生成综合图
                    comp_path = output_dir / f'{exp_name}_comprehensive.png'
                    try:
                        self.plot_comprehensive(
                            save_path=str(comp_path),
                            show=False
                        )
                        plt.close()
                        results[f'{exp_name}_comprehensive'] = str(comp_path)
                    except Exception as e:
                        print(f"Warning: Could not generate comprehensive chart for {exp_name}: {e}")
        
        return results
    
    @staticmethod
    def generate_final_report(experiment_dirs: List[str], output_path: str) -> str:
        """
        生成最终对比报告图表
        
        Args:
            experiment_dirs: 实验目录列表
            output_path: 输出路径
            
        Returns:
            报告路径
        """
        from ..training.data_collector import EvolutionDataCollector
        
        fig = plt.figure(figsize=(18, 12), dpi=120)
        gs = GridSpec(3, 3, figure=fig, hspace=0.35, wspace=0.3)
        
        colors = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12']  # 不同策略的颜色
        
        # 收集所有实验数据
        experiments_data = []
        for exp_dir in experiment_dirs:
            try:
                collector = EvolutionDataCollector.load(exp_dir)
                exp_name = Path(exp_dir).name
                experiments_data.append({
                    'name': exp_name,
                    'data': collector.epochs_data,
                    'config': collector.config,
                })
            except Exception as e:
                print(f"Warning: Could not load {exp_dir}: {e}")
        
        if not experiments_data:
            print("No experiment data found")
            return None
        
        # 1. 验证准确率对比
        ax1 = fig.add_subplot(gs[0, 0])
        for i, exp in enumerate(experiments_data):
            epochs = [e.epoch for e in exp['data']]
            val_acc = [e.val_acc for e in exp['data']]
            ax1.plot(epochs, val_acc, color=colors[i % len(colors)], 
                    label=exp['name'], linewidth=2)
        ax1.set_title('Validation Accuracy Comparison', fontsize=12)
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.legend(fontsize=8)
        ax1.grid(True, alpha=0.3)
        
        # 2. 验证损失对比
        ax2 = fig.add_subplot(gs[0, 1])
        for i, exp in enumerate(experiments_data):
            epochs = [e.epoch for e in exp['data']]
            val_loss = [e.val_loss for e in exp['data']]
            ax2.plot(epochs, val_loss, color=colors[i % len(colors)], 
                    label=exp['name'], linewidth=2)
        ax2.set_title('Validation Loss Comparison', fontsize=12)
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend(fontsize=8)
        ax2.grid(True, alpha=0.3)
        
        # 3. 连接稀疏度对比
        ax3 = fig.add_subplot(gs[0, 2])
        for i, exp in enumerate(experiments_data):
            epochs = [e.epoch for e in exp['data']]
            sparsity = [e.connection_sparsity for e in exp['data']]
            ax3.plot(epochs, sparsity, color=colors[i % len(colors)], 
                    label=exp['name'], linewidth=2)
        ax3.set_title('Connection Sparsity Comparison', fontsize=12)
        ax3.set_xlabel('Epoch')
        ax3.set_ylabel('Sparsity')
        ax3.legend(fontsize=8)
        ax3.grid(True, alpha=0.3)
        ax3.set_ylim(0, 1)
        
        # 4. Filter稀疏度对比
        ax4 = fig.add_subplot(gs[1, 0])
        for i, exp in enumerate(experiments_data):
            epochs = [e.epoch for e in exp['data']]
            sparsity = [e.filter_sparsity for e in exp['data']]
            ax4.plot(epochs, sparsity, color=colors[i % len(colors)], 
                    label=exp['name'], linewidth=2)
        ax4.set_title('Filter Sparsity Comparison', fontsize=12)
        ax4.set_xlabel('Epoch')
        ax4.set_ylabel('Sparsity')
        ax4.legend(fontsize=8)
        ax4.grid(True, alpha=0.3)
        ax4.set_ylim(0, 1)
        
        # 5. 最终性能对比柱状图
        ax5 = fig.add_subplot(gs[1, 1])
        exp_names = [exp['name'][:15] for exp in experiments_data]
        best_accs = [max(e.val_acc for e in exp['data']) for exp in experiments_data]
        bars = ax5.bar(exp_names, best_accs, color=colors[:len(exp_names)])
        ax5.set_title('Best Validation Accuracy', fontsize=12)
        ax5.set_ylabel('Accuracy')
        ax5.set_ylim(min(best_accs) * 0.95, 1.0)
        for bar, acc in zip(bars, best_accs):
            ax5.text(bar.get_x() + bar.get_width()/2, bar.get_height(), 
                    f'{acc:.4f}', ha='center', va='bottom', fontsize=10)
        plt.xticks(rotation=15, ha='right')
        
        # 6. 最终稀疏度对比柱状图
        ax6 = fig.add_subplot(gs[1, 2])
        final_conn_sp = [experiments_data[i]['data'][-1].connection_sparsity 
                        for i in range(len(experiments_data))]
        final_filter_sp = [experiments_data[i]['data'][-1].filter_sparsity 
                          for i in range(len(experiments_data))]
        
        x = np.arange(len(exp_names))
        width = 0.35
        ax6.bar(x - width/2, final_conn_sp, width, label='Connection', alpha=0.8)
        ax6.bar(x + width/2, final_filter_sp, width, label='Filter', alpha=0.8)
        ax6.set_title('Final Sparsity', fontsize=12)
        ax6.set_ylabel('Sparsity')
        ax6.set_xticks(x)
        ax6.set_xticklabels(exp_names, rotation=15, ha='right')
        ax6.legend()
        ax6.set_ylim(0, 1)
        
        # 7. 训练时间对比
        ax7 = fig.add_subplot(gs[2, 0])
        total_times = [sum(e.epoch_time for e in exp['data']) / 3600 
                      for exp in experiments_data]  # 转换为小时
        bars = ax7.bar(exp_names, total_times, color=colors[:len(exp_names)])
        ax7.set_title('Total Training Time', fontsize=12)
        ax7.set_ylabel('Hours')
        for bar, t in zip(bars, total_times):
            ax7.text(bar.get_x() + bar.get_width()/2, bar.get_height(), 
                    f'{t:.2f}h', ha='center', va='bottom', fontsize=10)
        plt.xticks(rotation=15, ha='right')
        
        # 8. 摘要表格
        ax8 = fig.add_subplot(gs[2, 1:])
        ax8.axis('off')
        
        table_data = []
        for i, exp in enumerate(experiments_data):
            last = exp['data'][-1]
            best_acc = max(e.val_acc for e in exp['data'])
            total_time = sum(e.epoch_time for e in exp['data']) / 3600
            table_data.append([
                exp['name'][:20],
                f'{best_acc:.4f}',
                f'{last.connection_sparsity:.1%}',
                f'{last.filter_sparsity:.1%}',
                f'{total_time:.2f}h',
            ])
        
        table = ax8.table(
            cellText=table_data,
            colLabels=['Experiment', 'Best Acc', 'Conn Sparsity', 'Filter Sparsity', 'Time'],
            loc='center',
            cellLoc='center',
        )
        table.auto_set_font_size(False)
        table.set_fontsize(11)
        table.scale(1.2, 1.5)
        
        plt.suptitle('DPP Experiments Comparison Report', fontsize=16, fontweight='bold')
        
        plt.savefig(output_path, dpi=120, bbox_inches='tight')
        plt.close()
        
        return output_path

