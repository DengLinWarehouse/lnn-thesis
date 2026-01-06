# -*- coding: utf-8 -*-
"""
实验数据记录器 (Experiment Logger)

统一的实验数据收集、记录和分析工具。
支持 Base ResNet 和 LNN 两种训练模式的数据对比。

功能：
1. 训练过程日志 (CSV)
2. 时间统计
3. 层级神经元变化追踪 (LNN)
4. 手术事件记录 (LNN)
5. Fisher熵追踪 (LNN)
6. 对比报告生成
7. 可视化支持
"""

import os
import csv
import json
import time
from datetime import datetime
from typing import Dict, List, Optional, Any, Union
from pathlib import Path
from collections import defaultdict
import numpy as np

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class ExperimentLogger:
    """
    实验数据记录器
    
    使用示例:
    ```python
    logger = ExperimentLogger(
        experiment_name="LNN_ResNet50_Pneumonia",
        save_dir="./experiments",
        mode="lnn"  # or "base"
    )
    
    # 训练循环中
    logger.start_epoch(epoch)
    for batch in dataloader:
        # ... training ...
        logger.log_batch(loss=loss.item())
    logger.end_epoch(train_loss, train_acc, test_loss, test_acc, params=current_params)
    
    # LNN特有
    logger.log_surgery(epoch, step, pruned=100, grown=50, layer_details={...})
    
    # 训练结束
    logger.save_final_report()
    ```
    """
    
    def __init__(
        self,
        experiment_name: str,
        save_dir: str = "./experiments",
        mode: str = "lnn",  # "lnn" or "base"
        config: Optional[Dict] = None
    ):
        """
        Args:
            experiment_name: 实验名称
            save_dir: 保存目录
            mode: 训练模式 ("lnn" 或 "base")
            config: 实验配置字典
        """
        self.experiment_name = experiment_name
        self.mode = mode
        self.config = config or {}
        
        # 创建实验目录
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.experiment_dir = Path(save_dir) / f"{experiment_name}_{timestamp}"
        self.experiment_dir.mkdir(parents=True, exist_ok=True)
        
        # 日志文件
        self.training_log_path = self.experiment_dir / "training_log.csv"
        self.surgery_log_path = self.experiment_dir / "surgery_log.csv"
        self.layer_log_path = self.experiment_dir / "layer_evolution.csv"
        self.config_path = self.experiment_dir / "config.json"
        self.report_path = self.experiment_dir / "final_report.json"
        
        # 内存中的数据存储
        self.training_history: List[Dict] = []
        self.surgery_events: List[Dict] = []
        self.layer_history: List[Dict] = []
        self.batch_losses: List[float] = []
        
        # 时间统计
        self.experiment_start_time: Optional[float] = None
        self.epoch_start_time: Optional[float] = None
        self.epoch_times: List[float] = []
        self.total_training_time: float = 0.0
        
        # 初始参数量（用于计算压缩比）
        self.initial_params: Optional[int] = None
        
        # Fisher熵历史 (LNN)
        self.entropy_history: List[float] = []
        
        # 层级信息 (LNN)
        self.layer_sizes: Dict[str, List[int]] = defaultdict(list)
        
        # 初始化CSV文件
        self._init_csv_files()
        
        # 保存配置
        self._save_config()
        
        print(f"[ExperimentLogger] 实验目录: {self.experiment_dir}")
    
    def _init_csv_files(self):
        """初始化CSV日志文件"""
        # 训练日志
        with open(self.training_log_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            headers = [
                'Epoch', 'TrainLoss', 'TrainAcc', 'TestLoss', 'TestAcc',
                'Params', 'Compression', 'EpochTime', 'TotalTime',
                'Phase', 'FisherEntropy', 'LR'
            ]
            writer.writerow(headers)
        
        # 手术日志 (LNN专用)
        if self.mode == "lnn":
            with open(self.surgery_log_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                headers = [
                    'Epoch', 'Step', 'TotalPruned', 'TotalGrown', 'NetChange',
                    'ParamsBefore', 'ParamsAfter', 'Timestamp'
                ]
                writer.writerow(headers)
            
            # 层级演化日志
            with open(self.layer_log_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                # 动态生成列名，稍后更新
                writer.writerow(['Epoch', 'Timestamp'])
    
    def _save_config(self):
        """保存实验配置"""
        config_data = {
            'experiment_name': self.experiment_name,
            'mode': self.mode,
            'start_time': datetime.now().isoformat(),
            'config': self.config
        }
        with open(self.config_path, 'w', encoding='utf-8') as f:
            json.dump(config_data, f, indent=2, ensure_ascii=False)
    
    def set_initial_params(self, params: int):
        """设置初始参数量"""
        self.initial_params = params
        print(f"[ExperimentLogger] 初始参数量: {params:,}")
    
    def start_experiment(self):
        """开始实验计时"""
        self.experiment_start_time = time.time()
        print(f"[ExperimentLogger] 实验开始: {self.experiment_name}")
    
    def start_epoch(self, epoch: int):
        """开始一个epoch的计时"""
        self.epoch_start_time = time.time()
        self.batch_losses = []
    
    def log_batch(self, loss: float):
        """记录batch的loss"""
        self.batch_losses.append(loss)
    
    def end_epoch(
        self,
        epoch: int,
        train_loss: float,
        train_acc: float,
        test_loss: float,
        test_acc: float,
        params: Optional[int] = None,
        phase: str = "training",
        fisher_entropy: Optional[float] = None,
        lr: Optional[float] = None,
        extra_metrics: Optional[Dict] = None
    ):
        """
        结束一个epoch，记录所有指标
        
        Args:
            epoch: 当前epoch
            train_loss: 训练损失
            train_acc: 训练准确率
            test_loss: 测试损失
            test_acc: 测试准确率
            params: 当前参数量
            phase: 训练阶段 (exploration/convergence/finetuning)
            fisher_entropy: Fisher熵值
            lr: 当前学习率
            extra_metrics: 额外指标
        """
        epoch_time = time.time() - self.epoch_start_time if self.epoch_start_time else 0
        total_time = time.time() - self.experiment_start_time if self.experiment_start_time else 0
        
        self.epoch_times.append(epoch_time)
        self.total_training_time = total_time
        
        # 计算压缩比
        compression = 1.0
        if self.initial_params and params:
            compression = self.initial_params / params
        
        # Fisher熵
        if fisher_entropy is not None:
            self.entropy_history.append(fisher_entropy)
        
        # 记录到内存
        record = {
            'epoch': epoch,
            'train_loss': train_loss,
            'train_acc': train_acc,
            'test_loss': test_loss,
            'test_acc': test_acc,
            'params': params or 0,
            'compression': compression,
            'epoch_time': epoch_time,
            'total_time': total_time,
            'phase': phase,
            'fisher_entropy': fisher_entropy or 0.0,
            'lr': lr or 0.0
        }
        
        if extra_metrics:
            record.update(extra_metrics)
        
        self.training_history.append(record)
        
        # 写入CSV
        with open(self.training_log_path, 'a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([
                epoch, train_loss, train_acc, test_loss, test_acc,
                params or 0, f"{compression:.4f}", f"{epoch_time:.2f}",
                f"{total_time:.2f}", phase, fisher_entropy or 0.0, lr or 0.0
            ])
    
    def log_surgery(
        self,
        epoch: int,
        step: int,
        pruned: int,
        grown: int,
        params_before: int,
        params_after: int,
        layer_details: Optional[Dict[str, int]] = None
    ):
        """
        记录手术事件 (LNN专用)
        
        Args:
            epoch: 当前epoch
            step: 当前step
            pruned: 剪枝数量
            grown: 生长数量
            params_before: 手术前参数量
            params_after: 手术后参数量
            layer_details: 每层的详细变化
        """
        if self.mode != "lnn":
            return
        
        event = {
            'epoch': epoch,
            'step': step,
            'pruned': pruned,
            'grown': grown,
            'net_change': grown - pruned,
            'params_before': params_before,
            'params_after': params_after,
            'timestamp': datetime.now().isoformat(),
            'layer_details': layer_details or {}
        }
        
        self.surgery_events.append(event)
        
        # 写入CSV
        with open(self.surgery_log_path, 'a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([
                epoch, step, pruned, grown, grown - pruned,
                params_before, params_after, event['timestamp']
            ])
        
        print(f"[Surgery] Epoch {epoch}, Step {step}: Pruned={pruned}, Grown={grown}, Net={grown-pruned}")
    
    def log_layer_sizes(self, epoch: int, layer_sizes: Dict[str, int]):
        """
        记录每层的神经元数量 (LNN专用)
        
        Args:
            epoch: 当前epoch
            layer_sizes: {层名称: 神经元数量}
        """
        if self.mode != "lnn":
            return
        
        for name, size in layer_sizes.items():
            self.layer_sizes[name].append(size)
        
        # 记录到CSV
        record = {'epoch': epoch, 'timestamp': datetime.now().isoformat()}
        record.update(layer_sizes)
        self.layer_history.append(record)
        
        # 如果是第一次，需要更新CSV头
        if epoch == 0 or len(self.layer_history) == 1:
            headers = ['Epoch', 'Timestamp'] + list(layer_sizes.keys())
            with open(self.layer_log_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(headers)
        
        # 写入数据
        with open(self.layer_log_path, 'a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            row = [epoch, record['timestamp']] + [layer_sizes.get(name, 0) for name in self.layer_sizes.keys()]
            writer.writerow(row)
    
    def get_summary(self) -> Dict[str, Any]:
        """获取实验摘要"""
        if not self.training_history:
            return {}
        
        final = self.training_history[-1]
        best_acc_record = max(self.training_history, key=lambda x: x['test_acc'])
        
        summary = {
            'experiment_name': self.experiment_name,
            'mode': self.mode,
            'total_epochs': len(self.training_history),
            'total_training_time': self.total_training_time,
            'avg_epoch_time': np.mean(self.epoch_times) if self.epoch_times else 0,
            
            # 最终指标
            'final_train_acc': final['train_acc'],
            'final_test_acc': final['test_acc'],
            'final_train_loss': final['train_loss'],
            'final_test_loss': final['test_loss'],
            
            # 最佳指标
            'best_test_acc': best_acc_record['test_acc'],
            'best_test_acc_epoch': best_acc_record['epoch'],
            
            # 参数统计
            'initial_params': self.initial_params,
            'final_params': final['params'],
            'compression_ratio': final['compression'],
        }
        
        # LNN专属
        if self.mode == "lnn":
            summary.update({
                'total_surgery_events': len(self.surgery_events),
                'total_pruned': sum(e['pruned'] for e in self.surgery_events),
                'total_grown': sum(e['grown'] for e in self.surgery_events),
                'final_entropy': self.entropy_history[-1] if self.entropy_history else 0,
            })
        
        return summary
    
    def save_final_report(self) -> str:
        """保存最终实验报告"""
        summary = self.get_summary()
        
        report = {
            'summary': summary,
            'training_history': self.training_history,
            'surgery_events': self.surgery_events if self.mode == "lnn" else [],
            'config': self.config,
            'files': {
                'training_log': str(self.training_log_path),
                'surgery_log': str(self.surgery_log_path) if self.mode == "lnn" else None,
                'layer_log': str(self.layer_log_path) if self.mode == "lnn" else None,
            }
        }
        
        with open(self.report_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        print(f"\n[ExperimentLogger] 实验报告已保存: {self.report_path}")
        self._print_summary(summary)
        
        return str(self.report_path)
    
    def _print_summary(self, summary: Dict):
        """打印实验摘要"""
        print("\n" + "="*60)
        print(f"实验总结: {summary.get('experiment_name', 'Unknown')}")
        print("="*60)
        print(f"训练模式: {summary.get('mode', 'unknown').upper()}")
        print(f"总Epoch数: {summary.get('total_epochs', 0)}")
        print(f"总训练时间: {summary.get('total_training_time', 0):.2f}秒 ({summary.get('total_training_time', 0)/60:.2f}分钟)")
        print(f"平均Epoch时间: {summary.get('avg_epoch_time', 0):.2f}秒")
        print()
        print("性能指标:")
        print(f"  最终训练准确率: {summary.get('final_train_acc', 0):.2f}%")
        print(f"  最终测试准确率: {summary.get('final_test_acc', 0):.2f}%")
        print(f"  最佳测试准确率: {summary.get('best_test_acc', 0):.2f}% (Epoch {summary.get('best_test_acc_epoch', 0)})")
        print()
        print("模型规模:")
        print(f"  初始参数量: {summary.get('initial_params', 0):,}")
        print(f"  最终参数量: {summary.get('final_params', 0):,}")
        print(f"  压缩比: {summary.get('compression_ratio', 1):.2f}x")
        
        if summary.get('mode') == 'lnn':
            print()
            print("LNN进化统计:")
            print(f"  手术次数: {summary.get('total_surgery_events', 0)}")
            print(f"  总剪枝数: {summary.get('total_pruned', 0)}")
            print(f"  总生长数: {summary.get('total_grown', 0)}")
        
        print("="*60 + "\n")


class ComparisonReportGenerator:
    """
    对比报告生成器
    
    用于生成 Base ResNet vs LNN 的对比分析报告
    """
    
    def __init__(self, output_dir: str = "./comparison_reports"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def generate_report(
        self,
        base_report_path: str,
        lnn_report_path: str,
        output_name: str = "comparison_report"
    ) -> str:
        """
        生成对比报告
        
        Args:
            base_report_path: Base实验报告路径
            lnn_report_path: LNN实验报告路径
            output_name: 输出文件名
        
        Returns:
            str: 报告文件路径
        """
        # 加载报告
        with open(base_report_path, 'r', encoding='utf-8') as f:
            base_report = json.load(f)
        with open(lnn_report_path, 'r', encoding='utf-8') as f:
            lnn_report = json.load(f)
        
        base_summary = base_report.get('summary', {})
        lnn_summary = lnn_report.get('summary', {})
        
        # 生成对比数据
        comparison = {
            'generated_at': datetime.now().isoformat(),
            'comparison_table': {
                '指标': ['准确率', '参数量', '压缩比', '训练时间', '最佳准确率'],
                'Base ResNet': [
                    f"{base_summary.get('final_test_acc', 0):.2f}%",
                    f"{base_summary.get('final_params', 0):,}",
                    f"{base_summary.get('compression_ratio', 1):.2f}x",
                    f"{base_summary.get('total_training_time', 0):.1f}s",
                    f"{base_summary.get('best_test_acc', 0):.2f}%"
                ],
                'LNN': [
                    f"{lnn_summary.get('final_test_acc', 0):.2f}%",
                    f"{lnn_summary.get('final_params', 0):,}",
                    f"{lnn_summary.get('compression_ratio', 1):.2f}x",
                    f"{lnn_summary.get('total_training_time', 0):.1f}s",
                    f"{lnn_summary.get('best_test_acc', 0):.2f}%"
                ],
                'Delta': []
            },
            'analysis': {
                'accuracy_diff': lnn_summary.get('final_test_acc', 0) - base_summary.get('final_test_acc', 0),
                'param_reduction': (1 - lnn_summary.get('final_params', 1) / max(base_summary.get('final_params', 1), 1)) * 100,
                'time_diff': lnn_summary.get('total_training_time', 0) - base_summary.get('total_training_time', 0),
            },
            'lnn_evolution': {
                'total_surgery_events': lnn_summary.get('total_surgery_events', 0),
                'total_pruned': lnn_summary.get('total_pruned', 0),
                'total_grown': lnn_summary.get('total_grown', 0),
            },
            'base_summary': base_summary,
            'lnn_summary': lnn_summary
        }
        
        # 计算Delta
        comparison['comparison_table']['Delta'] = [
            f"{comparison['analysis']['accuracy_diff']:+.2f}%",
            f"{comparison['analysis']['param_reduction']:.1f}% reduction",
            f"{lnn_summary.get('compression_ratio', 1) - base_summary.get('compression_ratio', 1):+.2f}x",
            f"{comparison['analysis']['time_diff']:+.1f}s",
            f"{lnn_summary.get('best_test_acc', 0) - base_summary.get('best_test_acc', 0):+.2f}%"
        ]
        
        # 保存JSON报告
        json_path = self.output_dir / f"{output_name}.json"
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(comparison, f, indent=2, ensure_ascii=False)
        
        # 生成Markdown报告
        md_path = self.output_dir / f"{output_name}.md"
        self._generate_markdown_report(comparison, md_path)
        
        print(f"\n[ComparisonReport] 对比报告已生成:")
        print(f"  JSON: {json_path}")
        print(f"  Markdown: {md_path}")
        
        return str(json_path)
    
    def _generate_markdown_report(self, comparison: Dict, output_path: Path):
        """生成Markdown格式的对比报告"""
        analysis = comparison['analysis']
        
        md_content = f"""# LNN vs Base ResNet 对比报告

生成时间: {comparison['generated_at']}

## 性能对比

| 指标 | Base ResNet | LNN | 差异 |
|------|-------------|-----|------|
| 测试准确率 | {comparison['comparison_table']['Base ResNet'][0]} | {comparison['comparison_table']['LNN'][0]} | {comparison['comparison_table']['Delta'][0]} |
| 参数量 | {comparison['comparison_table']['Base ResNet'][1]} | {comparison['comparison_table']['LNN'][1]} | {comparison['comparison_table']['Delta'][1]} |
| 压缩比 | {comparison['comparison_table']['Base ResNet'][2]} | {comparison['comparison_table']['LNN'][2]} | {comparison['comparison_table']['Delta'][2]} |
| 训练时间 | {comparison['comparison_table']['Base ResNet'][3]} | {comparison['comparison_table']['LNN'][3]} | {comparison['comparison_table']['Delta'][3]} |
| 最佳准确率 | {comparison['comparison_table']['Base ResNet'][4]} | {comparison['comparison_table']['LNN'][4]} | {comparison['comparison_table']['Delta'][4]} |

## 分析结论

### 准确率变化
- LNN相比基线准确率变化: **{analysis['accuracy_diff']:+.2f}%**
- {"✅ LNN保持了较好的准确率" if abs(analysis['accuracy_diff']) < 3 else "⚠️ 准确率有明显变化，需要关注"}

### 模型压缩效果
- 参数量减少: **{analysis['param_reduction']:.1f}%**
- {"✅ 显著的压缩效果" if analysis['param_reduction'] > 30 else "⚠️ 压缩效果不明显" if analysis['param_reduction'] < 10 else "✅ 有一定压缩效果"}

### 训练效率
- 训练时间差异: **{analysis['time_diff']:+.1f}秒**
- {"⚠️ LNN训练较慢，但换取了模型压缩" if analysis['time_diff'] > 0 else "✅ LNN训练效率相当或更好"}

## LNN进化统计

- 手术次数: {comparison['lnn_evolution']['total_surgery_events']}
- 总剪枝神经元: {comparison['lnn_evolution']['total_pruned']}
- 总生长神经元: {comparison['lnn_evolution']['total_grown']}
- 净变化: {comparison['lnn_evolution']['total_grown'] - comparison['lnn_evolution']['total_pruned']}

## 结论

{self._generate_conclusion(analysis)}

---
*此报告由 ExperimentLogger 自动生成*
"""
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(md_content)
    
    def _generate_conclusion(self, analysis: Dict) -> str:
        """生成结论文本"""
        conclusions = []
        
        acc_diff = analysis['accuracy_diff']
        param_reduction = analysis['param_reduction']
        
        if abs(acc_diff) < 2 and param_reduction > 30:
            conclusions.append("**LNN技术成功实现了显著的模型压缩，同时保持了与基线相当的识别准确率。**")
            conclusions.append("这证明了动态物理稀疏性在医学影像识别任务中的有效性。")
        elif acc_diff < -3:
            conclusions.append("LNN在压缩模型的同时，准确率有所下降。")
            conclusions.append("建议调整进化参数，减小剪枝率或延长精调期。")
        elif param_reduction < 10:
            conclusions.append("LNN的压缩效果不够显著。")
            conclusions.append("建议增加剪枝率或调整进化调度策略。")
        else:
            conclusions.append("LNN在准确率和压缩之间取得了较好的平衡。")
        
        return "\n".join(conclusions)


# 便捷函数
def create_logger(
    name: str,
    mode: str = "lnn",
    save_dir: str = "./experiments",
    config: Optional[Dict] = None
) -> ExperimentLogger:
    """创建实验记录器的便捷函数"""
    return ExperimentLogger(
        experiment_name=name,
        save_dir=save_dir,
        mode=mode,
        config=config
    )

