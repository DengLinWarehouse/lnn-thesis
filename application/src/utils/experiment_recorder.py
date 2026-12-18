# -*- coding: utf-8 -*-
"""
实验记录器
==========

功能：
1. 自动记录训练配置
2. 记录训练指标（loss、accuracy、lr等）
3. 记录进化统计（剪枝数、生长数、被动死亡等）
4. 保存环境信息（Python、PyTorch、CUDA版本等）
5. 保存Git信息（commit hash、branch）
6. 生成可视化图表
7. 实验注册表管理

创建日期: 2026-01-27
"""

import os
import sys
import json
import csv
import platform
import subprocess
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, field, asdict

import torch


@dataclass
class EpochMetrics:
    """单个Epoch的指标"""
    epoch: int
    train_loss: float = 0.0
    train_acc: float = 0.0
    val_loss: float = 0.0
    val_acc: float = 0.0
    lr: float = 0.0
    epoch_time: float = 0.0
    memory_used: float = 0.0  # MB
    
    # 进化指标
    pruned_connections: int = 0
    grown_connections: int = 0
    passive_deaths: int = 0
    filter_sparsity: float = 0.0
    connection_sparsity: float = 0.0


@dataclass
class ExperimentSummary:
    """实验摘要"""
    name: str
    description: str = ""
    tags: List[str] = field(default_factory=list)
    
    # 时间信息
    start_time: str = ""
    end_time: str = ""
    duration_seconds: float = 0.0
    
    # 最终结果
    best_val_acc: float = 0.0
    best_epoch: int = 0
    final_val_acc: float = 0.0
    total_epochs: int = 0
    
    # 进化统计
    total_pruned_connections: int = 0
    total_grown_connections: int = 0
    total_passive_deaths: int = 0
    final_filter_sparsity: float = 0.0
    final_connection_sparsity: float = 0.0
    
    # 配置摘要
    model_type: str = ""
    filter_aware_enabled: bool = False
    filter_importance_weight: float = 0.0


class ExperimentRecorder:
    """
    实验记录器
    
    自动记录训练过程中的各种信息，支持多种输出格式。
    
    使用示例:
        recorder = ExperimentRecorder(config, save_dir='experiments/exp1')
        
        for epoch in range(epochs):
            # 训练...
            recorder.record_epoch(
                epoch=epoch,
                train_loss=train_loss,
                train_acc=train_acc,
                val_loss=val_loss,
                val_acc=val_acc,
                lr=current_lr,
            )
            
            # 进化后...
            recorder.record_evolution(
                epoch=epoch,
                pruned_connections=100,
                grown_connections=50,
                passive_deaths=2,
            )
        
        recorder.finalize()
    """
    
    def __init__(self, config: Dict[str, Any], save_dir: str):
        """
        初始化记录器
        
        Args:
            config: 实验配置
            save_dir: 保存目录
        """
        self.config = config
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        # 实验名称
        self.name = config.get('experiment', {}).get('name', 'unnamed')
        
        # 指标记录
        self.metrics: List[EpochMetrics] = []
        self.current_epoch_metrics: Optional[EpochMetrics] = None
        
        # 时间记录
        self.start_time = datetime.now()
        self.end_time = None
        
        # 最佳结果
        self.best_val_acc = 0.0
        self.best_epoch = 0
        
        # 初始化
        self._save_config()
        self._save_environment()
        self._save_git_info()
        self._init_csv()
    
    def _save_config(self):
        """保存配置快照"""
        if not self.config.get('recording', {}).get('save_config', True):
            return
        
        config_path = self.save_dir / 'config.json'
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(self.config, f, indent=2, ensure_ascii=False, default=str)
        
        # 同时保存YAML格式
        try:
            import yaml
            yaml_path = self.save_dir / 'config.yaml'
            config_clean = {k: v for k, v in self.config.items() if not k.startswith('_')}
            with open(yaml_path, 'w', encoding='utf-8') as f:
                yaml.dump(config_clean, f, allow_unicode=True, default_flow_style=False)
        except ImportError:
            pass
    
    def _save_environment(self):
        """保存环境信息"""
        if not self.config.get('recording', {}).get('save_environment', True):
            return
        
        env_info = {
            'platform': {
                'system': platform.system(),
                'release': platform.release(),
                'machine': platform.machine(),
                'processor': platform.processor(),
            },
            'python': {
                'version': sys.version,
                'executable': sys.executable,
            },
            'pytorch': {
                'version': torch.__version__,
                'cuda_available': torch.cuda.is_available(),
                'cuda_version': torch.version.cuda if torch.cuda.is_available() else None,
                'cudnn_version': str(torch.backends.cudnn.version()) if torch.cuda.is_available() else None,
            },
            'gpu': self._get_gpu_info(),
            'timestamp': self.start_time.isoformat(),
        }
        
        env_path = self.save_dir / 'environment.json'
        with open(env_path, 'w', encoding='utf-8') as f:
            json.dump(env_info, f, indent=2)
    
    def _get_gpu_info(self) -> Dict:
        """获取GPU信息"""
        if not torch.cuda.is_available():
            return {'available': False}
        
        return {
            'available': True,
            'count': torch.cuda.device_count(),
            'current_device': torch.cuda.current_device(),
            'devices': [
                {
                    'id': i,
                    'name': torch.cuda.get_device_name(i),
                    'memory_total': torch.cuda.get_device_properties(i).total_memory / 1024**3,  # GB
                }
                for i in range(torch.cuda.device_count())
            ]
        }
    
    def _save_git_info(self):
        """保存Git信息"""
        if not self.config.get('recording', {}).get('save_git_info', True):
            return
        
        git_info = {}
        
        try:
            # Git commit hash
            result = subprocess.run(
                ['git', 'rev-parse', 'HEAD'],
                capture_output=True, text=True, cwd=self.save_dir.parent
            )
            if result.returncode == 0:
                git_info['commit'] = result.stdout.strip()
            
            # Git branch
            result = subprocess.run(
                ['git', 'rev-parse', '--abbrev-ref', 'HEAD'],
                capture_output=True, text=True, cwd=self.save_dir.parent
            )
            if result.returncode == 0:
                git_info['branch'] = result.stdout.strip()
            
            # Git status (是否有未提交更改)
            result = subprocess.run(
                ['git', 'status', '--porcelain'],
                capture_output=True, text=True, cwd=self.save_dir.parent
            )
            if result.returncode == 0:
                git_info['dirty'] = bool(result.stdout.strip())
                
        except Exception:
            git_info['error'] = 'Failed to get git info'
        
        if git_info:
            git_path = self.save_dir / 'git_info.json'
            with open(git_path, 'w', encoding='utf-8') as f:
                json.dump(git_info, f, indent=2)
    
    def _init_csv(self):
        """初始化CSV文件"""
        self.csv_path = self.save_dir / 'metrics.csv'
        
        headers = [
            'epoch', 'train_loss', 'train_acc', 'val_loss', 'val_acc', 'lr',
            'epoch_time', 'memory_used',
            'pruned_connections', 'grown_connections', 'passive_deaths',
            'filter_sparsity', 'connection_sparsity'
        ]
        
        with open(self.csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(headers)
    
    def record_epoch(self, epoch: int, **kwargs):
        """
        记录一个epoch的指标
        
        Args:
            epoch: 当前epoch
            **kwargs: 指标键值对（train_loss, train_acc, val_loss, val_acc, lr, epoch_time, memory_used）
        """
        metrics = EpochMetrics(epoch=epoch, **kwargs)
        
        # 更新最佳结果
        if metrics.val_acc > self.best_val_acc:
            self.best_val_acc = metrics.val_acc
            self.best_epoch = epoch
        
        # 保存当前epoch指标（等待进化数据）
        self.current_epoch_metrics = metrics
    
    def record_evolution(self, epoch: int, **kwargs):
        """
        记录进化统计
        
        Args:
            epoch: 当前epoch
            **kwargs: 进化指标（pruned_connections, grown_connections, passive_deaths, filter_sparsity, connection_sparsity）
        """
        if self.current_epoch_metrics and self.current_epoch_metrics.epoch == epoch:
            # 更新当前epoch的进化数据
            for key, value in kwargs.items():
                if hasattr(self.current_epoch_metrics, key):
                    setattr(self.current_epoch_metrics, key, value)
            
            # 保存到列表和CSV
            self._commit_epoch()
        else:
            # 创建新的指标记录（仅进化数据）
            metrics = EpochMetrics(epoch=epoch, **kwargs)
            self.metrics.append(metrics)
            self._write_to_csv(metrics)
    
    def _commit_epoch(self):
        """提交当前epoch的指标"""
        if self.current_epoch_metrics:
            self.metrics.append(self.current_epoch_metrics)
            self._write_to_csv(self.current_epoch_metrics)
            self.current_epoch_metrics = None
    
    def _write_to_csv(self, metrics: EpochMetrics):
        """写入CSV"""
        with open(self.csv_path, 'a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([
                metrics.epoch,
                f'{metrics.train_loss:.6f}',
                f'{metrics.train_acc:.4f}',
                f'{metrics.val_loss:.6f}',
                f'{metrics.val_acc:.4f}',
                f'{metrics.lr:.8f}',
                f'{metrics.epoch_time:.2f}',
                f'{metrics.memory_used:.2f}',
                metrics.pruned_connections,
                metrics.grown_connections,
                metrics.passive_deaths,
                f'{metrics.filter_sparsity:.4f}',
                f'{metrics.connection_sparsity:.4f}',
            ])
    
    def finalize(self):
        """
        完成记录，保存摘要和可视化
        """
        # 提交最后一个epoch（如果有）
        self._commit_epoch()
        
        self.end_time = datetime.now()
        
        # 生成摘要
        summary = self._generate_summary()
        self._save_summary(summary)
        
        # 生成可视化
        if self.config.get('recording', {}).get('plots', {}).get('enabled', True):
            self._generate_plots()
        
        # 更新实验注册表
        if self.config.get('recording', {}).get('registry', {}).get('enabled', True):
            self._update_registry(summary)
        
        print(f"✅ 实验记录已保存到: {self.save_dir}")
    
    def _generate_summary(self) -> ExperimentSummary:
        """生成实验摘要"""
        # 计算统计
        total_pruned = sum(m.pruned_connections for m in self.metrics)
        total_grown = sum(m.grown_connections for m in self.metrics)
        total_deaths = sum(m.passive_deaths for m in self.metrics)
        
        final_metrics = self.metrics[-1] if self.metrics else EpochMetrics(epoch=0)
        
        return ExperimentSummary(
            name=self.name,
            description=self.config.get('experiment', {}).get('description', ''),
            tags=self.config.get('experiment', {}).get('tags', []),
            start_time=self.start_time.isoformat(),
            end_time=self.end_time.isoformat() if self.end_time else '',
            duration_seconds=(self.end_time - self.start_time).total_seconds() if self.end_time else 0,
            best_val_acc=self.best_val_acc,
            best_epoch=self.best_epoch,
            final_val_acc=final_metrics.val_acc,
            total_epochs=len(self.metrics),
            total_pruned_connections=total_pruned,
            total_grown_connections=total_grown,
            total_passive_deaths=total_deaths,
            final_filter_sparsity=final_metrics.filter_sparsity,
            final_connection_sparsity=final_metrics.connection_sparsity,
            model_type=self.config.get('model', {}).get('type', ''),
            filter_aware_enabled=self.config.get('evolution', {}).get('filter_aware', {}).get('enabled', False),
            filter_importance_weight=self.config.get('evolution', {}).get('filter_aware', {}).get('importance_weight', 0),
        )
    
    def _save_summary(self, summary: ExperimentSummary):
        """保存摘要"""
        summary_path = self.save_dir / 'summary.json'
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(asdict(summary), f, indent=2, ensure_ascii=False)
    
    def _generate_plots(self):
        """生成可视化图表"""
        try:
            import matplotlib.pyplot as plt
            import matplotlib
            matplotlib.use('Agg')  # 非交互式后端
        except ImportError:
            print("⚠️ matplotlib未安装，跳过可视化")
            return
        
        if not self.metrics:
            return
        
        plot_config = self.config.get('recording', {}).get('plots', {})
        fmt = plot_config.get('format', 'png')
        dpi = plot_config.get('dpi', 150)
        
        plots_dir = self.save_dir / 'plots'
        plots_dir.mkdir(exist_ok=True)
        
        epochs = [m.epoch for m in self.metrics]
        
        # 1. Loss曲线
        if 'loss_curve' in plot_config.get('include', ['loss_curve']):
            plt.figure(figsize=(10, 6))
            plt.plot(epochs, [m.train_loss for m in self.metrics], label='Train Loss', marker='.')
            plt.plot(epochs, [m.val_loss for m in self.metrics], label='Val Loss', marker='.')
            plt.xlabel('Epoch')
            plt.ylabel('Loss')
            plt.title('Training and Validation Loss')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.savefig(plots_dir / f'loss_curve.{fmt}', dpi=dpi, bbox_inches='tight')
            plt.close()
        
        # 2. Accuracy曲线
        if 'accuracy_curve' in plot_config.get('include', ['accuracy_curve']):
            plt.figure(figsize=(10, 6))
            plt.plot(epochs, [m.train_acc for m in self.metrics], label='Train Acc', marker='.')
            plt.plot(epochs, [m.val_acc for m in self.metrics], label='Val Acc', marker='.')
            plt.axhline(y=self.best_val_acc, color='r', linestyle='--', 
                       label=f'Best Val Acc: {self.best_val_acc:.2f}%')
            plt.xlabel('Epoch')
            plt.ylabel('Accuracy (%)')
            plt.title('Training and Validation Accuracy')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.savefig(plots_dir / f'accuracy_curve.{fmt}', dpi=dpi, bbox_inches='tight')
            plt.close()
        
        # 3. 稀疏度曲线
        if 'sparsity_curve' in plot_config.get('include', []):
            plt.figure(figsize=(10, 6))
            plt.plot(epochs, [m.filter_sparsity for m in self.metrics], 
                    label='Filter Sparsity', marker='.')
            plt.plot(epochs, [m.connection_sparsity for m in self.metrics], 
                    label='Connection Sparsity', marker='.')
            plt.xlabel('Epoch')
            plt.ylabel('Sparsity')
            plt.title('Model Sparsity Over Training')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.savefig(plots_dir / f'sparsity_curve.{fmt}', dpi=dpi, bbox_inches='tight')
            plt.close()
        
        # 4. 被动死亡统计
        if 'passive_deaths' in plot_config.get('include', []):
            plt.figure(figsize=(10, 6))
            plt.bar(epochs, [m.passive_deaths for m in self.metrics], alpha=0.7)
            plt.xlabel('Epoch')
            plt.ylabel('Passive Deaths')
            plt.title('Passive Deaths Per Epoch')
            plt.grid(True, alpha=0.3, axis='y')
            plt.savefig(plots_dir / f'passive_deaths.{fmt}', dpi=dpi, bbox_inches='tight')
            plt.close()
        
        # 5. 学习率曲线
        if 'lr_schedule' in plot_config.get('include', []):
            plt.figure(figsize=(10, 6))
            plt.plot(epochs, [m.lr for m in self.metrics], marker='.')
            plt.xlabel('Epoch')
            plt.ylabel('Learning Rate')
            plt.title('Learning Rate Schedule')
            plt.yscale('log')
            plt.grid(True, alpha=0.3)
            plt.savefig(plots_dir / f'lr_schedule.{fmt}', dpi=dpi, bbox_inches='tight')
            plt.close()
    
    def _update_registry(self, summary: ExperimentSummary):
        """更新实验注册表"""
        registry_path = self.save_dir.parent / 'experiment_registry.json'
        
        # 读取现有注册表
        if registry_path.exists():
            with open(registry_path, 'r', encoding='utf-8') as f:
                registry = json.load(f)
        else:
            registry = {'experiments': []}
        
        # 添加当前实验
        experiment_entry = {
            'name': summary.name,
            'path': str(self.save_dir),
            'start_time': summary.start_time,
            'best_val_acc': summary.best_val_acc,
            'tags': summary.tags,
            'model_type': summary.model_type,
            'filter_aware': summary.filter_aware_enabled,
        }
        
        # 检查是否已存在同名实验
        existing_idx = None
        for i, exp in enumerate(registry['experiments']):
            if exp['name'] == summary.name and exp['path'] == str(self.save_dir):
                existing_idx = i
                break
        
        if existing_idx is not None:
            registry['experiments'][existing_idx] = experiment_entry
        else:
            registry['experiments'].append(experiment_entry)
        
        # 按时间排序
        registry['experiments'].sort(key=lambda x: x['start_time'], reverse=True)
        
        # 保存
        with open(registry_path, 'w', encoding='utf-8') as f:
            json.dump(registry, f, indent=2, ensure_ascii=False)


def compare_experiments(exp_dirs: List[str], output_path: str = None) -> Dict:
    """
    对比多个实验
    
    Args:
        exp_dirs: 实验目录列表
        output_path: 输出文件路径（可选）
        
    Returns:
        对比结果字典
    """
    results = []
    
    for exp_dir in exp_dirs:
        exp_dir = Path(exp_dir)
        summary_path = exp_dir / 'summary.json'
        
        if not summary_path.exists():
            print(f"⚠️ 跳过 {exp_dir}: summary.json 不存在")
            continue
        
        with open(summary_path, 'r', encoding='utf-8') as f:
            summary = json.load(f)
        
        results.append({
            'name': summary.get('name'),
            'best_val_acc': summary.get('best_val_acc'),
            'best_epoch': summary.get('best_epoch'),
            'total_epochs': summary.get('total_epochs'),
            'total_passive_deaths': summary.get('total_passive_deaths'),
            'final_filter_sparsity': summary.get('final_filter_sparsity'),
            'final_connection_sparsity': summary.get('final_connection_sparsity'),
            'filter_aware': summary.get('filter_aware_enabled'),
            'alpha': summary.get('filter_importance_weight'),
            'duration': summary.get('duration_seconds'),
        })
    
    # 按准确率排序
    results.sort(key=lambda x: x['best_val_acc'], reverse=True)
    
    # 打印对比表
    print("\n" + "=" * 80)
    print("实验对比")
    print("=" * 80)
    print(f"{'实验名称':<30} {'最佳Acc':>10} {'Epoch':>8} {'被动死亡':>10} {'Filter感知':>12}")
    print("-" * 80)
    for r in results:
        fa = f"α={r['alpha']}" if r['filter_aware'] else "否"
        print(f"{r['name']:<30} {r['best_val_acc']:>10.2f}% {r['best_epoch']:>8} "
              f"{r['total_passive_deaths']:>10} {fa:>12}")
    print("=" * 80)
    
    # 保存结果
    if output_path:
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"✅ 对比结果已保存到: {output_path}")
    
    return results


if __name__ == '__main__':
    # 测试代码
    test_config = {
        'experiment': {
            'name': 'test_experiment',
            'description': '测试实验',
            'tags': ['test', 'debug'],
        },
        'model': {
            'type': 'UnifiedLifeResNet50',
        },
        'evolution': {
            'filter_aware': {
                'enabled': True,
                'importance_weight': 0.5,
            }
        },
        'recording': {
            'save_config': True,
            'save_environment': True,
            'save_git_info': True,
            'plots': {
                'enabled': True,
                'format': 'png',
                'dpi': 150,
                'include': ['loss_curve', 'accuracy_curve'],
            },
            'registry': {
                'enabled': True,
            }
        }
    }
    
    # 创建记录器
    recorder = ExperimentRecorder(test_config, save_dir='./test_experiment')
    
    # 模拟训练
    import random
    for epoch in range(10):
        recorder.record_epoch(
            epoch=epoch,
            train_loss=1.0 - epoch * 0.08,
            train_acc=50 + epoch * 4,
            val_loss=1.1 - epoch * 0.07,
            val_acc=48 + epoch * 4.5,
            lr=0.001 * (0.9 ** epoch),
            epoch_time=30.5,
            memory_used=4096,
        )
        
        recorder.record_evolution(
            epoch=epoch,
            pruned_connections=random.randint(50, 150),
            grown_connections=random.randint(20, 80),
            passive_deaths=random.randint(0, 5),
            filter_sparsity=0.1 + epoch * 0.02,
            connection_sparsity=0.2 + epoch * 0.03,
        )
    
    recorder.finalize()
    print("测试完成！")

