# -*- coding: utf-8 -*-
"""
实验分析工具
============

功能：
1. 对比多个实验结果
2. 生成对比图表
3. 超参数敏感性分析
4. 生成实验报告

使用方式:
    # 对比实验
    python tools/analyze_experiments.py compare exp1 exp2 exp3
    
    # 列出所有实验
    python tools/analyze_experiments.py list
    
    # 生成报告
    python tools/analyze_experiments.py report exp1

创建日期: 2026-01-27
"""

import os
import sys
import json
import argparse
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime

# 添加src到路径
sys.path.insert(0, str(Path(__file__).parent.parent))


def list_experiments(experiments_dir: str):
    """列出所有实验"""
    exp_dir = Path(experiments_dir)
    
    if not exp_dir.exists():
        print(f"实验目录不存在: {experiments_dir}")
        return
    
    # 尝试读取注册表
    registry_path = exp_dir / 'experiment_registry.json'
    if registry_path.exists():
        with open(registry_path, 'r', encoding='utf-8') as f:
            registry = json.load(f)
        
        print("\n" + "=" * 90)
        print("  实验注册表")
        print("=" * 90)
        print(f"{'序号':>4} {'实验名称':<35} {'最佳Acc':>10} {'时间':>20} {'标签':<20}")
        print("-" * 90)
        
        for i, exp in enumerate(registry.get('experiments', []), 1):
            tags = ', '.join(exp.get('tags', []))[:18]
            time_str = exp.get('start_time', '')[:16]
            print(f"{i:>4} {exp.get('name', 'unknown'):<35} "
                  f"{exp.get('best_val_acc', 0):>9.2f}% {time_str:>20} {tags:<20}")
        print("=" * 90)
        return
    
    # 遍历目录
    experiments = []
    for item in exp_dir.iterdir():
        if item.is_dir():
            summary_path = item / 'summary.json'
            if summary_path.exists():
                with open(summary_path, 'r', encoding='utf-8') as f:
                    summary = json.load(f)
                experiments.append({
                    'name': summary.get('name', item.name),
                    'path': str(item),
                    'best_val_acc': summary.get('best_val_acc', 0),
                    'start_time': summary.get('start_time', ''),
                    'tags': summary.get('tags', []),
                })
    
    if not experiments:
        print(f"在 {experiments_dir} 中没有找到实验")
        return
    
    # 按准确率排序
    experiments.sort(key=lambda x: x['best_val_acc'], reverse=True)
    
    print("\n" + "=" * 90)
    print("  实验列表")
    print("=" * 90)
    print(f"{'序号':>4} {'实验名称':<35} {'最佳Acc':>10} {'时间':>20}")
    print("-" * 90)
    
    for i, exp in enumerate(experiments, 1):
        time_str = exp.get('start_time', '')[:16]
        print(f"{i:>4} {exp['name']:<35} {exp['best_val_acc']:>9.2f}% {time_str:>20}")
    
    print("=" * 90)


def compare_experiments(exp_names: List[str], experiments_dir: str, output_dir: str = None):
    """对比多个实验"""
    exp_dir = Path(experiments_dir)
    results = []
    
    for name in exp_names:
        # 尝试多种路径
        possible_paths = [
            exp_dir / name,
            exp_dir / name / 'summary.json',
            Path(name),
            Path(name) / 'summary.json',
        ]
        
        summary = None
        for p in possible_paths:
            if p.is_file() and p.name == 'summary.json':
                with open(p, 'r', encoding='utf-8') as f:
                    summary = json.load(f)
                break
            elif p.is_dir():
                sp = p / 'summary.json'
                if sp.exists():
                    with open(sp, 'r', encoding='utf-8') as f:
                        summary = json.load(f)
                    break
        
        if summary is None:
            print(f"⚠️ 跳过 {name}: 找不到 summary.json")
            continue
        
        results.append(summary)
    
    if not results:
        print("没有找到可对比的实验")
        return
    
    # 打印对比表
    print("\n" + "=" * 100)
    print("  实验对比")
    print("=" * 100)
    
    # 表头
    headers = ['指标'] + [r.get('name', 'unknown')[:20] for r in results]
    col_width = max(15, max(len(h) for h in headers))
    
    print("  " + "  ".join(f"{h:<{col_width}}" for h in headers))
    print("-" * 100)
    
    # 指标行
    metrics = [
        ('最佳验证准确率', 'best_val_acc', '.2f', '%'),
        ('最佳Epoch', 'best_epoch', 'd', ''),
        ('总Epoch数', 'total_epochs', 'd', ''),
        ('被动死亡总数', 'total_passive_deaths', 'd', ''),
        ('最终Filter稀疏度', 'final_filter_sparsity', '.4f', ''),
        ('最终连接稀疏度', 'final_connection_sparsity', '.4f', ''),
        ('目标Filter比例(r)', 'target_filter_ratio', '.2f', ''),
        ('剪枝强度', 'target_prune_intensity', '.2f', ''),
        ('训练时长(秒)', 'duration_seconds', '.1f', ''),
    ]
    
    for label, key, fmt, suffix in metrics:
        row = [f"{label:<{col_width}}"]
        for r in results:
            val = r.get(key, '-')
            if val == '-' or val is None:
                row.append(f"{'-':<{col_width}}")
            elif isinstance(val, bool):
                row.append(f"{'是' if val else '否':<{col_width}}")
            elif fmt:
                row.append(f"{val:{fmt}}{suffix:<{col_width - len(f'{val:{fmt}}') - len(suffix) + col_width}}")
            else:
                row.append(f"{val:<{col_width}}")
        print("  " + "  ".join(row))
    
    print("=" * 100)
    
    # 生成对比图
    if output_dir:
        _generate_comparison_plots(results, output_dir, exp_names, experiments_dir)


def _generate_comparison_plots(results: List[Dict], output_dir: str, 
                               exp_names: List[str], experiments_dir: str):
    """生成对比图表"""
    try:
        import matplotlib.pyplot as plt
        import matplotlib
        matplotlib.use('Agg')
        import pandas as pd
    except ImportError:
        print("⚠️ 需要 matplotlib 和 pandas 来生成图表")
        return
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    exp_dir = Path(experiments_dir)
    
    # 读取所有实验的详细指标
    all_metrics = {}
    for name in exp_names:
        metrics_path = exp_dir / name / 'metrics.csv'
        if metrics_path.exists():
            df = pd.read_csv(metrics_path)
            all_metrics[name] = df
    
    if not all_metrics:
        print("没有找到详细指标数据")
        return
    
    # 1. 验证准确率对比
    plt.figure(figsize=(12, 6))
    for name, df in all_metrics.items():
        plt.plot(df['epoch'], df['val_acc'], label=name, marker='.')
    plt.xlabel('Epoch')
    plt.ylabel('Validation Accuracy (%)')
    plt.title('Validation Accuracy Comparison')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(output_path / 'accuracy_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✅ 生成: {output_path / 'accuracy_comparison.png'}")
    
    # 2. 验证Loss对比
    plt.figure(figsize=(12, 6))
    for name, df in all_metrics.items():
        plt.plot(df['epoch'], df['val_loss'], label=name, marker='.')
    plt.xlabel('Epoch')
    plt.ylabel('Validation Loss')
    plt.title('Validation Loss Comparison')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(output_path / 'loss_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✅ 生成: {output_path / 'loss_comparison.png'}")
    
    # 3. 被动死亡对比
    if any('passive_deaths' in df.columns for df in all_metrics.values()):
        plt.figure(figsize=(12, 6))
        for name, df in all_metrics.items():
            if 'passive_deaths' in df.columns:
                cumulative = df['passive_deaths'].cumsum()
                plt.plot(df['epoch'], cumulative, label=name, marker='.')
        plt.xlabel('Epoch')
        plt.ylabel('Cumulative Passive Deaths')
        plt.title('Passive Deaths Comparison')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig(output_path / 'passive_deaths_comparison.png', dpi=150, bbox_inches='tight')
        plt.close()
        print(f"✅ 生成: {output_path / 'passive_deaths_comparison.png'}")
    
    # 4. 准确率柱状图
    names = [r.get('name', 'unknown')[:15] for r in results]
    accs = [r.get('best_val_acc', 0) for r in results]
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(range(len(names)), accs, color='steelblue', alpha=0.8)
    plt.xticks(range(len(names)), names, rotation=45, ha='right')
    plt.ylabel('Best Validation Accuracy (%)')
    plt.title('Best Accuracy Comparison')
    
    # 添加数值标签
    for bar, acc in zip(bars, accs):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'{acc:.2f}%', ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(output_path / 'accuracy_bar.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✅ 生成: {output_path / 'accuracy_bar.png'}")


def generate_report(exp_name: str, experiments_dir: str, output_path: str = None):
    """生成单个实验的详细报告"""
    exp_dir = Path(experiments_dir) / exp_name
    
    if not exp_dir.exists():
        print(f"实验不存在: {exp_dir}")
        return
    
    # 读取数据
    summary_path = exp_dir / 'summary.json'
    config_path = exp_dir / 'config.json'
    metrics_path = exp_dir / 'metrics.csv'
    env_path = exp_dir / 'environment.json'
    
    if not summary_path.exists():
        print(f"summary.json 不存在: {summary_path}")
        return
    
    with open(summary_path, 'r', encoding='utf-8') as f:
        summary = json.load(f)
    
    config = {}
    if config_path.exists():
        with open(config_path, 'r', encoding='utf-8') as f:
            config = json.load(f)
    
    env = {}
    if env_path.exists():
        with open(env_path, 'r', encoding='utf-8') as f:
            env = json.load(f)
    
    # 生成报告
    report = []
    report.append("=" * 70)
    report.append(f"  实验报告: {summary.get('name', exp_name)}")
    report.append("=" * 70)
    
    report.append("\n## 基本信息")
    report.append(f"- 实验名称: {summary.get('name')}")
    report.append(f"- 描述: {summary.get('description', '-')}")
    report.append(f"- 标签: {', '.join(summary.get('tags', []))}")
    report.append(f"- 开始时间: {summary.get('start_time', '-')}")
    report.append(f"- 结束时间: {summary.get('end_time', '-')}")
    report.append(f"- 训练时长: {summary.get('duration_seconds', 0):.1f} 秒")
    
    report.append("\n## 训练结果")
    report.append(f"- 最佳验证准确率: {summary.get('best_val_acc', 0):.2f}%")
    report.append(f"- 最佳Epoch: {summary.get('best_epoch', 0)}")
    report.append(f"- 最终验证准确率: {summary.get('final_val_acc', 0):.2f}%")
    report.append(f"- 总训练Epoch: {summary.get('total_epochs', 0)}")
    
    report.append("\n## 进化统计")
    report.append(f"- 剪枝连接总数: {summary.get('total_pruned_connections', 0)}")
    report.append(f"- 生长连接总数: {summary.get('total_grown_connections', 0)}")
    report.append(f"- 被动死亡总数: {summary.get('total_passive_deaths', 0)}")
    report.append(f"- 最终Filter稀疏度: {summary.get('final_filter_sparsity', 0):.4f}")
    report.append(f"- 最终连接稀疏度: {summary.get('final_connection_sparsity', 0):.4f}")
    
    report.append("\n## 模型配置")
    report.append(f"- 模型类型: {summary.get('model_type', '-')}")
    r = summary.get('target_filter_ratio', 0)
    report.append(f"- 定向灭活目标比例(r): {r}")
    if r and r > 0:
        report.append(f"- 剪枝强度: {summary.get('target_prune_intensity', 0)}")
    else:
        report.append(f"- 定向灭活: 禁用（纯连接重要性剪枝）")
    
    if config:
        report.append("\n## 详细配置")
        training = config.get('training', {})
        report.append(f"- 训练轮数: {training.get('epochs', '-')}")
        report.append(f"- 学习率: {training.get('optimizer', {}).get('lr', '-')}")
        report.append(f"- 批次大小: {config.get('data', {}).get('batch_size', '-')}")
        
        evolution = config.get('evolution', {})
        report.append(f"- 连接剪枝率: {evolution.get('pruning', {}).get('connection_ratio', '-')}")
        report.append(f"- 连接生长率: {evolution.get('growth', {}).get('connection_ratio', '-')}")
        report.append(f"- Filter生长率: {evolution.get('growth', {}).get('filter_ratio', '-')}")
    
    if env:
        report.append("\n## 运行环境")
        report.append(f"- Python版本: {env.get('python', {}).get('version', '-')[:30]}")
        report.append(f"- PyTorch版本: {env.get('pytorch', {}).get('version', '-')}")
        report.append(f"- CUDA版本: {env.get('pytorch', {}).get('cuda_version', '-')}")
        gpu_info = env.get('gpu', {})
        if gpu_info.get('available'):
            devices = gpu_info.get('devices', [])
            if devices:
                report.append(f"- GPU: {devices[0].get('name', '-')}")
    
    report.append("\n" + "=" * 70)
    
    report_text = "\n".join(report)
    print(report_text)
    
    # 保存报告
    if output_path:
        output_file = Path(output_path)
    else:
        output_file = exp_dir / 'report.txt'
    
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(report_text)
    
    print(f"\n✅ 报告已保存到: {output_file}")


def hyperparameter_sensitivity_analysis(experiments_dir: str, output_dir: str = None):
    """预算化定向灭活超参数敏感性分析"""
    exp_dir = Path(experiments_dir)
    
    # 收集所有启用budget_targeted的实验
    results = []
    for item in exp_dir.iterdir():
        if item.is_dir():
            summary_path = item / 'summary.json'
            if summary_path.exists():
                with open(summary_path, 'r', encoding='utf-8') as f:
                    summary = json.load(f)
                
                if summary.get('target_filter_ratio', 0) > 0:
                    results.append({
                        'name': summary.get('name'),
                        'target_ratio': summary.get('target_filter_ratio', 0),
                        'intensity': summary.get('target_prune_intensity', 0),
                        'best_acc': summary.get('best_val_acc', 0),
                        'passive_deaths': summary.get('total_passive_deaths', 0),
                    })
    
    if not results:
        print("没有找到启用预算化定向灭活的实验")
        return
    
    # 按target_ratio排序
    results.sort(key=lambda x: x['target_ratio'])
    
    print("\n" + "=" * 80)
    print("  预算化定向灭活超参数敏感性分析")
    print("=" * 80)
    print(f"{'实验名称':<30} {'目标比例':>10} {'剪枝强度':>10} {'准确率':>10} {'被动死亡':>10}")
    print("-" * 80)
    
    for r in results:
        print(f"{r['name']:<30} {r['target_ratio']:>10.2f} {r['intensity']:>10.2f} "
              f"{r['best_acc']:>9.2f}% {r['passive_deaths']:>10}")
    
    print("=" * 80)
    
    # 生成图表
    if output_dir:
        try:
            import matplotlib.pyplot as plt
            import matplotlib
            matplotlib.use('Agg')
            
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
            
            ratios = [r['target_ratio'] for r in results]
            accs = [r['best_acc'] for r in results]
            deaths = [r['passive_deaths'] for r in results]
            
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
            
            # target_ratio vs 准确率
            ax1.plot(ratios, accs, 'o-', markersize=10, linewidth=2)
            ax1.set_xlabel('Target Filter Ratio (r)')
            ax1.set_ylabel('Best Validation Accuracy (%)')
            ax1.set_title('Target Ratio vs Accuracy')
            ax1.grid(True, alpha=0.3)
            
            # target_ratio vs 被动死亡
            ax2.plot(ratios, deaths, 's-', markersize=10, linewidth=2, color='orange')
            ax2.set_xlabel('Target Filter Ratio (r)')
            ax2.set_ylabel('Total Passive Deaths')
            ax2.set_title('Target Ratio vs Passive Deaths')
            ax2.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(output_path / 'budget_targeted_sensitivity.png', dpi=150, bbox_inches='tight')
            plt.close()
            
            print(f"  生成: {output_path / 'budget_targeted_sensitivity.png'}")
            
        except ImportError:
            print("  需要 matplotlib 来生成图表")


def main():
    parser = argparse.ArgumentParser(
        description='LNN实验分析工具',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 列出所有实验
  python tools/analyze_experiments.py list
  
  # 对比实验
  python tools/analyze_experiments.py compare exp1 exp2 exp3
  
  # 生成单个实验报告
  python tools/analyze_experiments.py report my_experiment
  
  # 超参数敏感性分析
  python tools/analyze_experiments.py sensitivity
        """
    )
    
    parser.add_argument('command', choices=['list', 'compare', 'report', 'sensitivity'],
                        help='操作类型')
    parser.add_argument('experiments', nargs='*', default=[],
                        help='实验名称（compare和report命令需要）')
    parser.add_argument('--experiments-dir', '-d', type=str, default='./experiments',
                        help='实验目录')
    parser.add_argument('--output', '-o', type=str, default=None,
                        help='输出目录/文件')
    
    args = parser.parse_args()
    
    if args.command == 'list':
        list_experiments(args.experiments_dir)
    
    elif args.command == 'compare':
        if not args.experiments:
            print("请指定要对比的实验名称")
            return
        compare_experiments(args.experiments, args.experiments_dir, args.output)
    
    elif args.command == 'report':
        if not args.experiments:
            print("请指定实验名称")
            return
        generate_report(args.experiments[0], args.experiments_dir, args.output)
    
    elif args.command == 'sensitivity':
        hyperparameter_sensitivity_analysis(args.experiments_dir, args.output)


if __name__ == '__main__':
    main()

