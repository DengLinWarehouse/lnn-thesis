# -*- coding: utf-8 -*-
"""
自动超参数优化 (AutoHPO)
========================

基于 Optuna 贝叶斯优化的自动超参数搜索工具。
每次 trial 在独立子进程中执行训练，保证 GPU 显存隔离和异常隔离。

使用方式:
    # 基本用法：30 次自动调参
    python -m tools.auto_hpo \\
        --search-space configs/hpo/unified_search_space.yaml \\
        --n-trials 30

    # 指定 GPU
    python -m tools.auto_hpo \\
        --search-space configs/hpo/unified_search_space.yaml \\
        --n-trials 30 --gpu-id 0

    # 断点续跑（自动恢复之前的进度）
    python -m tools.auto_hpo \\
        --search-space configs/hpo/unified_search_space.yaml \\
        --n-trials 20 \\
        --output-dir experiments/hpo_unified

    # 三种策略串行排队（单卡无人值守）
    python -m tools.auto_hpo --search-space configs/hpo/neuron_search_space.yaml --n-trials 20 && \\
    python -m tools.auto_hpo --search-space configs/hpo/connection_search_space.yaml --n-trials 20 && \\
    python -m tools.auto_hpo --search-space configs/hpo/unified_search_space.yaml --n-trials 30

创建日期: 2026-02-13
"""

import os
import sys
import json
import time
import argparse
import subprocess
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional

import yaml

try:
    import optuna
    from optuna.pruners import MedianPruner
    HAS_OPTUNA = True
except ImportError:
    HAS_OPTUNA = False

# 项目根目录和 src 目录
PROJECT_ROOT = Path(__file__).parent.parent.parent
SRC_DIR = PROJECT_ROOT / 'src'


def resolve_path(relative_path: str) -> Path:
    """
    智能路径解析：依次尝试多个位置找到文件。
    
    搜索顺序：
    1. 绝对路径（直接使用）
    2. 相对于当前工作目录 (CWD)
    3. 相对于 src/ 目录
    4. 相对于项目根目录
    """
    p = Path(relative_path)
    
    if p.is_absolute() and p.exists():
        return p
    
    candidates = [
        Path.cwd() / p,          # 相对于 CWD
        SRC_DIR / p,              # 相对于 src/
        PROJECT_ROOT / p,         # 相对于项目根
    ]
    
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    
    # 没找到，返回最可能的路径（让后续 open 报错）
    return (Path.cwd() / p).resolve()


# ============================================================
# 搜索空间解析
# ============================================================

def load_search_space(path: str) -> dict:
    """从 YAML 加载搜索空间定义"""
    resolved = resolve_path(path)
    with open(resolved, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # 验证必要字段
    if 'search_space' not in config:
        raise ValueError(f"搜索空间文件缺少 'search_space' 字段: {resolved}")
    if 'base_config' not in config:
        raise ValueError(f"搜索空间文件缺少 'base_config' 字段: {resolved}")
    
    return config


def suggest_params(trial: 'optuna.Trial', search_space_config: dict) -> Dict[str, Any]:
    """
    根据搜索空间定义，让 Optuna 推荐一组参数。
    
    支持的类型：
    - float: 均匀浮点数 [low, high]
    - log_float: 对数均匀浮点数 [low, high]
    - int: 整数 [low, high]
    - categorical: 离散选择 choices
    """
    search_space = search_space_config['search_space']
    conditions = search_space_config.get('conditions', {})
    
    params = {}
    
    for key, spec in search_space.items():
        param_type = spec['type']
        
        if param_type == 'float':
            step = spec.get('step', None)
            if step:
                params[key] = trial.suggest_float(key, spec['low'], spec['high'], step=step)
            else:
                params[key] = trial.suggest_float(key, spec['low'], spec['high'])
        
        elif param_type == 'log_float':
            params[key] = trial.suggest_float(key, spec['low'], spec['high'], log=True)
        
        elif param_type == 'int':
            params[key] = trial.suggest_int(key, spec['low'], spec['high'])
        
        elif param_type == 'categorical':
            params[key] = trial.suggest_categorical(key, spec['choices'])
        
        else:
            raise ValueError(f"未知的参数类型: {param_type} (参数: {key})")
    
    # 处理条件搜索空间
    for key, cond in conditions.items():
        dep_key = cond['depends_on']
        dep_val = params.get(dep_key, 0)
        
        if cond['condition'] == '> 0' and dep_val <= 0:
            # 依赖参数为 0 时，移除条件参数（使用配置默认值）
            params.pop(key, None)
    
    return params


# ============================================================
# 子进程训练执行
# ============================================================

def run_single_trial(
    base_config_path: str,
    overrides: Dict[str, Any],
    fixed_overrides: Dict[str, Any],
    trial_name: str,
    output_dir: str,
    gpu_id: Optional[int] = None,
    train_epochs: Optional[int] = None,
) -> dict:
    """
    在独立子进程中运行一次训练。
    
    使用子进程的原因：
    1. GPU 显存隔离——训练完成后彻底释放
    2. 异常隔离——单次训练崩溃不影响整体 HPO
    3. 可准确测量每次训练的独立耗时
    
    Args:
        base_config_path: 基础配置文件路径
        overrides: Optuna 推荐的参数覆盖
        fixed_overrides: 固定覆盖参数（如禁用定向灭活）
        trial_name: 实验名称
        output_dir: 输出目录
        gpu_id: GPU 编号
        train_epochs: 覆盖训练轮数（用于快速测试）
    
    Returns:
        summary.json 的内容
    
    Raises:
        RuntimeError: 训练失败
    """
    # 构建命令行
    cmd = [
        sys.executable,  # 当前 Python 解释器
        str(SRC_DIR / 'train.py'),
        '--config', str(resolve_path(base_config_path)),
        '--name', trial_name,
        '--output-dir', output_dir,
    ]
    
    if gpu_id is not None:
        cmd.extend(['--gpu-id', str(gpu_id)])
    
    # 合并覆盖参数：固定覆盖 + Optuna 推荐
    all_overrides = {}
    all_overrides.update(fixed_overrides)
    all_overrides.update(overrides)
    
    if train_epochs is not None:
        all_overrides['training.epochs'] = train_epochs
    
    # 转为命令行覆盖参数格式
    for key, value in all_overrides.items():
        cmd.append(f'{key}={value}')
    
    print(f"\n  [Trial] 执行命令:")
    print(f"    {' '.join(str(c) for c in cmd)}")
    
    # 执行训练子进程
    trial_start = time.time()
    
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        cwd=str(PROJECT_ROOT),
        encoding='utf-8',
        errors='replace',
    )
    
    trial_time = time.time() - trial_start
    
    if result.returncode != 0:
        # 打印最后的错误信息
        stderr_tail = result.stderr[-1000:] if result.stderr else "(无错误输出)"
        stdout_tail = result.stdout[-500:] if result.stdout else "(无标准输出)"
        raise RuntimeError(
            f"训练失败 (exit code {result.returncode}):\n"
            f"--- stderr ---\n{stderr_tail}\n"
            f"--- stdout tail ---\n{stdout_tail}"
        )
    
    # 读取实验结果
    exp_dir = Path(output_dir) / trial_name
    summary_path = exp_dir / 'summary.json'
    
    if not summary_path.exists():
        raise RuntimeError(
            f"训练完成但未找到 summary.json: {summary_path}\n"
            f"stdout tail: {result.stdout[-500:]}"
        )
    
    with open(summary_path, 'r', encoding='utf-8') as f:
        summary = json.load(f)
    
    summary['trial_time_seconds'] = round(trial_time, 1)
    return summary


# ============================================================
# HPO 报告生成
# ============================================================

def generate_report(study: 'optuna.Study', output_dir: str, search_space_path: str):
    """生成 HPO 实验报告（Markdown 格式）"""
    report_dir = Path(output_dir)
    report_path = report_dir / 'hpo_report.md'
    
    completed_trials = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    failed_trials = [t for t in study.trials if t.state == optuna.trial.TrialState.FAIL]
    pruned_trials = [t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED]
    
    lines = [
        "# AutoHPO 实验报告",
        f"\n> 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"> 搜索空间: `{search_space_path}`",
        "",
        "## 概览",
        "",
        f"| 指标 | 值 |",
        f"|------|------|",
        f"| 总 Trial 数 | {len(study.trials)} |",
        f"| 完成 | {len(completed_trials)} |",
        f"| 失败 | {len(failed_trials)} |",
        f"| 被剪枝 | {len(pruned_trials)} |",
    ]
    
    if completed_trials:
        lines.extend([
            f"| **最优 val_acc** | **{study.best_value:.2f}%** |",
            f"| 最优 Trial | #{study.best_trial.number} |",
            "",
            "## 最优参数",
            "",
        ])
        
        for key, value in study.best_params.items():
            if isinstance(value, float):
                lines.append(f"- `{key}`: {value:.6f}")
            else:
                lines.append(f"- `{key}`: {value}")
        
        lines.extend([
            "",
            "## 全部 Trial 排名",
            "",
            "| Rank | Trial | val_acc(%) | 训练时间 | 关键参数 |",
            "|------|-------|-----------|---------|---------|",
        ])
        
        sorted_trials = sorted(completed_trials, key=lambda t: t.value or 0, reverse=True)
        for rank, trial in enumerate(sorted_trials, 1):
            if trial.value is not None:
                # 构建关键参数的简短描述
                params_parts = []
                for k, v in trial.params.items():
                    short_key = k.split('.')[-1]  # 取最后一段
                    if isinstance(v, float):
                        params_parts.append(f"{short_key}={v:.4f}")
                    else:
                        params_parts.append(f"{short_key}={v}")
                params_str = ", ".join(params_parts)
                
                # 获取训练时间
                trial_time = trial.user_attrs.get('trial_time', '-')
                
                lines.append(f"| {rank} | #{trial.number} | {trial.value:.2f} | {trial_time} | {params_str} |")
    
    if failed_trials:
        lines.extend([
            "",
            "## 失败的 Trial",
            "",
        ])
        for trial in failed_trials:
            msg = str(trial.system_attrs.get('fail_reason', '未知'))[:100]
            lines.append(f"- Trial #{trial.number}: {msg}")
    
    lines.extend([
        "",
        "---",
        f"*由 AutoHPO 自动生成*",
    ])
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    
    print(f"  [SAVED] HPO 报告: {report_path}")


def save_best_config(study: 'optuna.Study', search_space_config: dict, output_dir: str):
    """将最优参数保存为可直接使用的 YAML 覆盖文件"""
    if not study.best_params:
        return
    
    best_path = Path(output_dir) / 'best_params.yaml'
    
    # 将 flat key (a.b.c=v) 转为嵌套字典
    nested = {}
    for key, value in study.best_params.items():
        parts = key.split('.')
        d = nested
        for part in parts[:-1]:
            d = d.setdefault(part, {})
        d[parts[-1]] = value
    
    # 添加元信息
    output = {
        '_meta': {
            'generated_by': 'AutoHPO',
            'timestamp': datetime.now().isoformat(),
            'best_val_acc': study.best_value,
            'trial_number': study.best_trial.number,
            'base_config': search_space_config.get('base_config', ''),
        },
        **nested,
    }
    
    with open(best_path, 'w', encoding='utf-8') as f:
        yaml.dump(output, f, default_flow_style=False, allow_unicode=True, sort_keys=False)
    
    print(f"  [SAVED] 最优参数: {best_path}")


# ============================================================
# 主入口
# ============================================================

def create_objective(search_space_config: dict, args: argparse.Namespace):
    """创建 Optuna 目标函数（闭包，捕获配置和参数）"""
    
    base_config = search_space_config['base_config']
    objective_config = search_space_config.get('objective', {})
    metric_name = objective_config.get('metric', 'best_val_acc')
    fixed_overrides = search_space_config.get('fixed_overrides', {})
    
    def objective(trial: 'optuna.Trial') -> float:
        # 1. 推荐参数
        params = suggest_params(trial, search_space_config)
        
        # 2. 生成唯一实验名
        trial_name = f"hpo_trial_{trial.number:04d}"
        
        print(f"\n{'='*60}")
        print(f"  [AutoHPO] Trial {trial.number}/{args.n_trials}")
        print(f"  推荐参数:")
        for key, value in params.items():
            if isinstance(value, float):
                print(f"    {key}: {value:.6f}")
            else:
                print(f"    {key}: {value}")
        print(f"{'='*60}")
        
        # 3. 执行训练
        try:
            result = run_single_trial(
                base_config_path=base_config,
                overrides=params,
                fixed_overrides=fixed_overrides,
                trial_name=trial_name,
                output_dir=args.output_dir,
                gpu_id=args.gpu_id,
                train_epochs=args.epochs_per_trial,
            )
        except RuntimeError as e:
            print(f"  [FAILED] Trial {trial.number}: {e}")
            raise optuna.TrialPruned(f"训练失败: {e}")
        
        # 4. 提取目标指标
        metric_value = result.get(metric_name, 0.0)
        
        # 记录额外信息到 trial
        trial.set_user_attr('trial_time', f"{result.get('trial_time_seconds', 0):.0f}s")
        trial.set_user_attr('final_filter_sparsity', result.get('final_filter_sparsity', 0))
        trial.set_user_attr('final_connection_sparsity', result.get('final_connection_sparsity', 0))
        trial.set_user_attr('total_passive_deaths', result.get('total_passive_deaths', 0))
        
        print(f"\n  [DONE] Trial {trial.number}: {metric_name}={metric_value:.2f}%")
        print(f"    Filter稀疏度: {result.get('final_filter_sparsity', 0):.4f}")
        print(f"    连接稀疏度: {result.get('final_connection_sparsity', 0):.4f}")
        print(f"    被动死亡总数: {result.get('total_passive_deaths', 0)}")
        print(f"    训练耗时: {result.get('trial_time_seconds', 0):.0f}s")
        
        return metric_value
    
    return objective


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description='AutoHPO - 自动超参数优化',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  # 统一进化策略优化（30 次 trial）
  python -m tools.auto_hpo \\
      --search-space configs/hpo/unified_search_space.yaml \\
      --n-trials 30

  # 指定 GPU 和输出目录
  python -m tools.auto_hpo \\
      --search-space configs/hpo/unified_search_space.yaml \\
      --n-trials 30 --gpu-id 0 \\
      --output-dir experiments/hpo_unified

  # 快速测试（每个 trial 只训练 5 epoch）
  python -m tools.auto_hpo \\
      --search-space configs/hpo/unified_search_space.yaml \\
      --n-trials 5 --epochs-per-trial 5

  # 三种策略串行排队
  python -m tools.auto_hpo --search-space configs/hpo/neuron_search_space.yaml --n-trials 20 && \\
  python -m tools.auto_hpo --search-space configs/hpo/connection_search_space.yaml --n-trials 20 && \\
  python -m tools.auto_hpo --search-space configs/hpo/unified_search_space.yaml --n-trials 30
        """,
    )
    
    # 必选参数
    parser.add_argument('--search-space', type=str, required=True,
                        help='搜索空间 YAML 文件路径')
    parser.add_argument('--n-trials', type=int, default=30,
                        help='总 trial 次数 (默认: 30)')
    
    # 可选参数
    parser.add_argument('--output-dir', type=str, default=None,
                        help='输出目录 (默认: experiments/hpo_{study_name}_{timestamp})')
    parser.add_argument('--study-name', type=str, default=None,
                        help='Study 名称 (默认: 从搜索空间文件名推断)')
    parser.add_argument('--gpu-id', type=int, default=None,
                        help='GPU 编号')
    parser.add_argument('--epochs-per-trial', type=int, default=None,
                        help='每个 trial 的训练轮数 (覆盖配置文件，用于快速测试)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Optuna 采样器随机种子 (默认: 42)')
    
    # 控制选项
    parser.add_argument('--no-pruner', action='store_true',
                        help='禁用提前终止（MedianPruner）')
    parser.add_argument('--verbose', action='store_true',
                        help='显示详细日志')
    
    return parser.parse_args()


def main():
    """主函数"""
    if not HAS_OPTUNA:
        print("[ERROR] Optuna 未安装。请运行: pip install optuna")
        print("  安装命令: pip install optuna>=3.0")
        sys.exit(1)
    
    args = parse_args()
    
    # 1. 加载搜索空间（使用智能路径解析）
    search_space_config = load_search_space(args.search_space)
    
    # 2. 推断 study 名称
    if args.study_name is None:
        # 从搜索空间文件名推断：unified_search_space.yaml → unified
        stem = Path(args.search_space).stem
        args.study_name = stem.replace('_search_space', '')
    
    # 3. 设置输出目录
    if args.output_dir is None:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        args.output_dir = str(PROJECT_ROOT / 'experiments' / f'hpo_{args.study_name}_{timestamp}')
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 4. 保存搜索空间副本到输出目录
    import shutil
    shutil.copy2(str(resolve_path(args.search_space)), output_dir / 'search_space.yaml')
    
    # 5. 配置 Optuna
    objective_config = search_space_config.get('objective', {})
    direction = objective_config.get('direction', 'maximize')
    
    # 设置 Optuna 日志级别
    if not args.verbose:
        optuna.logging.set_verbosity(optuna.logging.WARNING)
    
    # 创建 pruner
    pruner_config = search_space_config.get('pruner', {})
    if args.no_pruner or not pruner_config:
        pruner = optuna.pruners.NopPruner()
    else:
        pruner = MedianPruner(
            n_startup_trials=pruner_config.get('n_startup_trials', 3),
            n_warmup_steps=pruner_config.get('n_warmup_steps', 20),
            interval_steps=pruner_config.get('interval_steps', 5),
        )
    
    # 创建采样器（带种子保证可复现）
    sampler = optuna.samplers.TPESampler(seed=args.seed)
    
    # 创建/恢复 Study（使用 SQLite 持久化，支持断点续跑）
    storage_path = output_dir / 'study.db'
    storage = f"sqlite:///{storage_path}"
    
    study = optuna.create_study(
        study_name=args.study_name,
        direction=direction,
        storage=storage,
        load_if_exists=True,
        sampler=sampler,
        pruner=pruner,
    )
    
    existing_trials = len(study.trials)
    
    # 6. 打印启动信息
    print("\n" + "=" * 60)
    print("  AutoHPO - 自动超参数优化")
    print("=" * 60)
    print(f"  Study 名称: {args.study_name}")
    print(f"  搜索空间: {args.search_space}")
    print(f"  基础配置: {search_space_config['base_config']}")
    print(f"  优化目标: {direction} {objective_config.get('metric', 'best_val_acc')}")
    print(f"  总 Trial 数: {args.n_trials}")
    print(f"  已完成: {existing_trials} trials")
    if args.epochs_per_trial:
        print(f"  每 Trial 轮数: {args.epochs_per_trial} (覆盖配置)")
    if args.gpu_id is not None:
        print(f"  GPU: {args.gpu_id}")
    print(f"  输出目录: {output_dir}")
    print(f"  Study 存储: {storage_path}")
    print(f"  提前终止: {'禁用' if args.no_pruner else '启用 (MedianPruner)'}")
    
    # 打印搜索空间
    print(f"\n  搜索空间 ({len(search_space_config['search_space'])} 个参数):")
    for key, spec in search_space_config['search_space'].items():
        desc = spec.get('description', '')
        if spec['type'] in ('float', 'log_float'):
            print(f"    {key}: [{spec['low']}, {spec['high']}] ({spec['type']}) - {desc}")
        elif spec['type'] == 'int':
            print(f"    {key}: [{spec['low']}, {spec['high']}] (int) - {desc}")
        elif spec['type'] == 'categorical':
            print(f"    {key}: {spec['choices']} (categorical) - {desc}")
    
    fixed = search_space_config.get('fixed_overrides', {})
    if fixed:
        print(f"\n  固定覆盖参数:")
        for key, value in fixed.items():
            print(f"    {key}: {value}")
    
    print("\n" + "=" * 60)
    print("  开始优化...")
    print("=" * 60)
    
    # 7. 执行优化
    objective = create_objective(search_space_config, args)
    
    hpo_start = time.time()
    
    try:
        study.optimize(objective, n_trials=args.n_trials, show_progress_bar=False)
    except KeyboardInterrupt:
        print("\n\n  [INFO] 用户中断优化。已完成的 trial 已保存。")
    
    hpo_time = time.time() - hpo_start
    
    # 8. 生成报告和最优配置
    completed_trials = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    
    if completed_trials:
        generate_report(study, str(output_dir), args.search_space)
        save_best_config(study, search_space_config, str(output_dir))
        
        print(f"\n{'='*60}")
        print(f"  AutoHPO 完成！")
        print(f"{'='*60}")
        print(f"  总 Trial: {len(study.trials)} (完成: {len(completed_trials)})")
        print(f"  总耗时: {hpo_time:.0f}s ({hpo_time/3600:.1f}h)")
        print(f"  最优 {objective_config.get('metric', 'best_val_acc')}: {study.best_value:.2f}%")
        print(f"\n  最优参数:")
        for key, value in study.best_params.items():
            if isinstance(value, float):
                print(f"    {key}: {value:.6f}")
            else:
                print(f"    {key}: {value}")
        print(f"\n  输出文件:")
        print(f"    报告: {output_dir / 'hpo_report.md'}")
        print(f"    最优配置: {output_dir / 'best_params.yaml'}")
        print(f"    Study DB: {output_dir / 'study.db'}")
        print(f"    搜索空间备份: {output_dir / 'search_space.yaml'}")
        print(f"{'='*60}")
    else:
        print("\n  [WARNING] 没有成功完成的 trial。请检查训练配置和搜索空间。")


if __name__ == '__main__':
    main()
