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

# Windows 控制台 GBK 编码兼容：强制 stdout/stderr 使用 UTF-8
# 解决路径中含中文时 print() 抛出 UnicodeEncodeError
if sys.platform == 'win32' and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

# 修复 MKL 线程层兼容性问题（必须在 import numpy/torch 之前设置）
os.environ['MKL_THREADING_LAYER'] = 'GNU'

import re
import json
import time
import argparse
import subprocess
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional, Callable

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
sys.path.insert(0, str(SRC_DIR))

from configs import ConfigLoader

# 训练输出解析正则（用于 MedianPruner epoch 级别上报）
_RE_EPOCH = re.compile(r'Epoch\s+(\d+)/(\d+)')
_RE_VAL_ACC = re.compile(r'验证.*Acc:\s*([\d.]+)%')


class EarlyPrunedException(Exception):
    """MedianPruner 决定提前终止该 trial。"""
    pass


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
    
    batch_ctx = _infer_batch_context(config)
    if batch_ctx:
        config['_batch_context'] = batch_ctx
        print(f"[INFO] Batch-aware HPO: batch_size={batch_ctx['batch_size']} "
              f"grad_accum={batch_ctx['grad_accum_steps']} "
              f"ref_batch={batch_ctx['reference_batch']} "
              f"=> lr scale ×{batch_ctx['lr_scale']:.3f}")
    
    return config


def _infer_batch_context(search_space_config: dict) -> Dict[str, Any]:
    """从基础配置推断批次缩放上下文"""
    base_config_path = search_space_config.get('base_config')
    if not base_config_path:
        return {}
    loader = ConfigLoader()
    try:
        base_cfg = loader.load(str(resolve_path(base_config_path)))
    except Exception as exc:
        print(f"[WARN] 无法加载 base_config 以推断 batch 上下文: {exc}")
        return {}
    
    fixed_overrides = search_space_config.get('fixed_overrides', {})
    if fixed_overrides:
        base_cfg = loader._apply_overrides(base_cfg, fixed_overrides)
    
    data_cfg = base_cfg.get('data', {})
    training_cfg = base_cfg.get('training', {})
    batch_size = data_cfg.get('batch_size', 32)
    reference_batch = data_cfg.get('reference_batch', 32) or 32
    grad_accum = max(1, training_cfg.get('grad_accum_steps', 1))
    batch_scale = (batch_size * grad_accum) / reference_batch
    lr_power = training_cfg.get('batch_scaling', {}).get('lr_power', 0.5)
    lr_scale = batch_scale ** lr_power
    return {
        'batch_size': batch_size,
        'reference_batch': reference_batch,
        'grad_accum_steps': grad_accum,
        'batch_scale': batch_scale,
        'lr_power': lr_power,
        'lr_scale': lr_scale,
    }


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
    batch_ctx = search_space_config.get('_batch_context', {})
    
    for key, spec in search_space.items():
        param_type = spec['type']
        low = spec.get('low')
        high = spec.get('high')
        step = spec.get('step', None)
        if key == 'training.optimizer.lr' and batch_ctx:
            scale = batch_ctx.get('lr_scale', 1.0)
            if low is not None:
                low *= scale
            if high is not None:
                high *= scale
            if step is not None:
                step *= scale
        
        if param_type == 'float':
            if step:
                params[key] = trial.suggest_float(key, low, high, step=step)
            else:
                params[key] = trial.suggest_float(key, low, high)
        
        elif param_type == 'log_float':
            params[key] = trial.suggest_float(key, low, high, log=True)
        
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
    on_epoch_callback: Optional[Callable[[int, float], bool]] = None,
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
        on_epoch_callback: epoch 结束回调，接受 (epoch_0indexed, val_acc)，
            返回 True 表示应提前停止（MedianPruner 决策）。
    
    Returns:
        summary.json 的内容
    
    Raises:
        RuntimeError: 训练失败（子进程非零退出或未生成 summary.json）
        EarlyPrunedException: MedianPruner 决定提前终止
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
        # 按比例缩小 warmup/cooldown，确保短 epoch 测试中进化也能触发
        # 规则：warmup + cooldown 不超过总 epoch 的 40%，各自至少 1 轮
        max_non_evolve = max(int(train_epochs * 0.4), 2)
        warmup = max(max_non_evolve // 2, 1)
        cooldown = max(max_non_evolve - warmup, 1)
        # 只在用户未显式指定时覆盖
        if 'training.warmup.epochs' not in all_overrides:
            all_overrides['training.warmup.epochs'] = warmup
        if 'training.cooldown.epochs' not in all_overrides:
            all_overrides['training.cooldown.epochs'] = cooldown
    
    # 转为命令行覆盖参数格式
    for key, value in all_overrides.items():
        cmd.append(f'{key}={value}')
    
    print(f"\n  [Trial] 执行命令:")
    print(f"    {' '.join(str(c) for c in cmd)}")
    
    # 执行训练子进程（统一使用 Popen 以支持 epoch 级别中间结果解析）
    env = os.environ.copy()
    env['MKL_THREADING_LAYER'] = 'GNU'
    
    trial_start = time.time()
    quiet_mode = os.environ.get('HPO_QUIET_MODE', '0') == '1'
    
    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=str(PROJECT_ROOT),
        encoding='utf-8',
        errors='replace',
        env=env,
        bufsize=1,
    )
    
    stdout_lines = []
    current_epoch = None
    pruned_early = False
    
    _PROGRESS_KEYWORDS = [
        'Epoch', 'epoch', '训练', '验证', '进化', 'Loss', 'Acc',
        '[OK]', '[INFO]', '[WARN]', 'best_val_acc', 'sparsity',
        '学习率', 'passive_death', '被动死亡',
    ]
    
    for line in process.stdout:
        line_stripped = line.rstrip('\n')
        stdout_lines.append(line_stripped)
        
        # 解析 Epoch 编号: "Epoch 5/100"
        m = _RE_EPOCH.search(line_stripped)
        if m:
            current_epoch = int(m.group(1)) - 1  # Optuna 使用 0-indexed step
        
        # 解析验证准确率: "验证 - Loss: 0.1234, Acc: 96.92%"
        m = _RE_VAL_ACC.search(line_stripped)
        if m and current_epoch is not None and on_epoch_callback is not None:
            val_acc = float(m.group(1))
            should_stop = on_epoch_callback(current_epoch, val_acc)
            if should_stop:
                print(f"    [PRUNED] MedianPruner 决定提前终止 "
                      f"(epoch {current_epoch + 1}, val_acc={val_acc:.2f}%)")
                process.kill()
                process.wait()
                pruned_early = True
                break
        
        if not quiet_mode and any(kw in line_stripped for kw in _PROGRESS_KEYWORDS):
            print(f"    {line_stripped}")
    
    if not pruned_early:
        process.wait()
    
    stdout_text = '\n'.join(stdout_lines)
    stderr_text = process.stderr.read() if process.stderr else ''
    returncode = process.returncode
    trial_time = time.time() - trial_start
    
    if pruned_early:
        raise EarlyPrunedException(
            f"MedianPruner 提前终止于 epoch {current_epoch + 1}")
    
    if returncode != 0:
        stderr_tail = stderr_text[-1000:] if stderr_text else "(无错误输出)"
        stdout_tail = stdout_text[-500:] if stdout_text else "(无标准输出)"
        raise RuntimeError(
            f"训练失败 (exit code {returncode}):\n"
            f"--- stderr ---\n{stderr_tail}\n"
            f"--- stdout tail ---\n{stdout_tail}"
        )
    
    # 读取实验结果
    exp_dir = Path(output_dir) / trial_name
    summary_path = exp_dir / 'summary.json'
    
    if not summary_path.exists():
        raise RuntimeError(
            f"训练完成但未找到 summary.json: {summary_path}\n"
            f"stdout tail: {stdout_text[-500:]}"
        )
    
    with open(summary_path, 'r', encoding='utf-8') as f:
        summary = json.load(f)
    
    summary['trial_time_seconds'] = round(trial_time, 1)
    return summary


# ============================================================
# HPO 报告生成
# ============================================================

def generate_report(study: 'optuna.Study', output_dir: str, search_space_path: str):
    """生成 HPO 实验报告（Markdown 格式），优先使用磁盘真实数据"""
    report_dir = Path(output_dir)
    report_path = report_dir / 'hpo_report.md'
    metric_key = 'best_val_acc'
    
    completed_trials = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    failed_trials = [t for t in study.trials if t.state == optuna.trial.TrialState.FAIL]
    pruned_trials = [t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED]
    
    # 从磁盘 summary.json 收集所有有结果的 trial
    disk_results = []
    for trial in study.trials:
        trial_dir = report_dir / f"hpo_trial_{trial.number:04d}"
        summary_file = trial_dir / 'summary.json'
        if summary_file.exists():
            try:
                with open(summary_file, 'r', encoding='utf-8') as f:
                    s = json.load(f)
                acc = s.get(metric_key, 0)
                if isinstance(acc, (int, float)) and acc > 0:
                    disk_results.append((trial, acc, s))
            except Exception:
                pass
    
    # 报告数据源：优先磁盘数据（更完整），回退到 Optuna COMPLETE 状态
    use_disk = len(disk_results) > len(completed_trials)
    
    if use_disk:
        ranked = sorted(disk_results, key=lambda x: x[1], reverse=True)
        best_trial, best_value = ranked[0][0], ranked[0][1]
        best_params = dict(best_trial.params)
        data_source_note = f"\n> 注意: 排名基于磁盘 summary.json 数据（{len(disk_results)} 个有效 trial）"
    elif completed_trials:
        ranked = [(t, t.value, {}) for t in
                  sorted(completed_trials, key=lambda t: t.value or 0, reverse=True)]
        best_trial, best_value = study.best_trial, study.best_value
        best_params = dict(study.best_params)
        data_source_note = ""
    else:
        ranked = []
        best_trial, best_value, best_params = None, None, {}
        data_source_note = ""
    
    lines = [
        "# AutoHPO 实验报告",
        f"\n> 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"> 搜索空间: `{search_space_path}`",
        data_source_note,
        "",
        "## 概览",
        "",
        f"| 指标 | 值 |",
        f"|------|------|",
        f"| 总 Trial 数 | {len(study.trials)} |",
        f"| 完成 | {len(completed_trials)} |",
        f"| 失败 | {len(failed_trials)} |",
        f"| 被剪枝 | {len(pruned_trials)} |",
        f"| 有磁盘结果 | {len(disk_results)} |",
    ]
    
    if ranked:
        lines.extend([
            f"| **最优 val_acc** | **{best_value:.2f}%** |",
            f"| 最优 Trial | #{best_trial.number} |",
            "",
            "## 最优参数",
            "",
        ])
        
        for key, value in best_params.items():
            if isinstance(value, float):
                lines.append(f"- `{key}`: {value:.6f}")
            else:
                lines.append(f"- `{key}`: {value}")
        
        lines.extend([
            "",
            "## 全部 Trial 排名",
            "",
            "| Rank | Trial | val_acc(%) | 状态 | 训练时间 | 关键参数 |",
            "|------|-------|-----------|------|---------|---------|",
        ])
        
        for rank, (trial, acc, _) in enumerate(ranked, 1):
            params_parts = []
            for k, v in trial.params.items():
                short_key = k.split('.')[-1]
                if isinstance(v, float):
                    params_parts.append(f"{short_key}={v:.4f}")
                else:
                    params_parts.append(f"{short_key}={v}")
            params_str = ", ".join(params_parts)
            trial_time = trial.user_attrs.get('trial_time', '-')
            state = trial.state.name
            lines.append(f"| {rank} | #{trial.number} | {acc:.2f} | {state} | "
                         f"{trial_time} | {params_str} |")
    
    if failed_trials:
        lines.extend(["", "## 失败的 Trial", ""])
        for trial in failed_trials:
            msg = str(trial.system_attrs.get('fail_reason', '未知'))[:100]
            lines.append(f"- Trial #{trial.number}: {msg}")
    
    lines.extend(["", "---", f"*由 AutoHPO v2.0 自动生成*"])
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    
    print(f"  [SAVED] HPO 报告: {report_path}")


def save_best_config(study: 'optuna.Study', search_space_config: dict, output_dir: str):
    """将最优参数保存为可直接使用的 YAML 覆盖文件（对比 Optuna 和磁盘数据取最优）"""
    metric_key = search_space_config.get('objective', {}).get('metric', 'best_val_acc')
    out_dir = Path(output_dir)
    
    # 从磁盘找到真正的最优 trial
    disk_best_value = None
    disk_best_trial = None
    for trial in study.trials:
        summary_file = out_dir / f"hpo_trial_{trial.number:04d}" / 'summary.json'
        if summary_file.exists():
            try:
                with open(summary_file, 'r', encoding='utf-8') as f:
                    s = json.load(f)
                acc = s.get(metric_key, 0)
                if isinstance(acc, (int, float)) and (disk_best_value is None or acc > disk_best_value):
                    disk_best_value = acc
                    disk_best_trial = trial
            except Exception:
                pass
    
    # 对比 Optuna 和磁盘数据，取更优者
    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if completed and (disk_best_value is None or study.best_value >= disk_best_value):
        best_params = dict(study.best_params)
        best_value = study.best_value
        best_trial_num = study.best_trial.number
    elif disk_best_trial is not None:
        best_params = dict(disk_best_trial.params)
        best_value = disk_best_value
        best_trial_num = disk_best_trial.number
    else:
        return
    
    best_path = out_dir / 'best_params.yaml'
    
    nested = {}
    for key, value in best_params.items():
        parts = key.split('.')
        d = nested
        for part in parts[:-1]:
            d = d.setdefault(part, {})
        d[parts[-1]] = value
    
    output = {
        '_meta': {
            'generated_by': 'AutoHPO',
            'timestamp': datetime.now().isoformat(),
            'best_val_acc': best_value,
            'trial_number': best_trial_num,
            'base_config': search_space_config.get('base_config', ''),
        },
        **nested,
    }
    
    with open(best_path, 'w', encoding='utf-8') as f:
        yaml.dump(output, f, default_flow_style=False, allow_unicode=True, sort_keys=False)
    
    print(f"  [SAVED] 最优参数: {best_path}")


# ============================================================
# 结构化数据汇总（供 AI 分析）
# ============================================================

def generate_structured_summary(study: 'optuna.Study', search_space_config: dict,
                                 output_dir: str, hpo_time: float):
    """
    生成结构化 JSON 汇总，包含所有 trial 的完整数据。
    
    输出两个文件：
    - hpo_summary.json: 完整结构化数据（供 AI 分析）
    - hpo_summary.csv: 表格格式（供快速查看和导入 Excel）
    """
    import csv
    
    out_dir = Path(output_dir)
    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    failed = [t for t in study.trials if t.state == optuna.trial.TrialState.FAIL]
    pruned = [t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED]
    
    metric_key = search_space_config.get('objective', {}).get('metric', 'best_val_acc')
    
    # 收集每个 trial 的 summary.json + 从磁盘恢复真实结果
    trial_details = []
    disk_acc_values = []   # (trial, acc) 从磁盘获得的真实准确率
    disk_best_trial = None
    disk_best_value = None
    
    for trial in study.trials:
        trial_dir = out_dir / f"hpo_trial_{trial.number:04d}"
        summary_file = trial_dir / 'summary.json'
        
        detail = {
            'trial_number': trial.number,
            'state': trial.state.name,
            'value': trial.value,
            'params': dict(trial.params),
            'user_attrs': dict(trial.user_attrs),
        }
        
        if summary_file.exists():
            try:
                with open(summary_file, 'r', encoding='utf-8') as f:
                    training_summary = json.load(f)
                detail['training_summary'] = training_summary
                
                disk_acc = training_summary.get(metric_key, 0)
                if isinstance(disk_acc, (int, float)) and disk_acc > 0:
                    disk_acc_values.append((trial, disk_acc))
                    if disk_best_value is None or disk_acc > disk_best_value:
                        disk_best_value = disk_acc
                        disk_best_trial = trial
            except Exception:
                detail['training_summary'] = None
        
        trial_details.append(detail)
    
    # 参数重要性分析（需要至少 2 个有结果的 trial）
    # 优先使用磁盘数据，因为 Optuna 可能将部分完成的 trial 误标为 PRUNED
    analysis_pairs = disk_acc_values if len(disk_acc_values) >= 2 else \
        [(t, t.value) for t in completed if t.value is not None]
    
    param_importance = {}
    if len(completed) >= 2:
        try:
            importance = optuna.importance.get_param_importances(study)
            param_importance = {k: round(v, 4) for k, v in importance.items()}
        except Exception:
            pass
    
    # 参数相关性分析（使用所有有结果的 trial）
    param_correlations = {}
    if len(analysis_pairs) >= 3:
        param_names = list(analysis_pairs[0][0].params.keys())
        for pname in param_names:
            values = [t.params.get(pname) for t, _ in analysis_pairs
                      if t.params.get(pname) is not None]
            accs = [acc for t, acc in analysis_pairs
                    if t.params.get(pname) is not None]
            if len(values) >= 3 and all(isinstance(v, (int, float)) for v in values):
                n = len(values)
                mean_v = sum(values) / n
                mean_a = sum(accs) / n
                cov = sum((v - mean_v) * (a - mean_a) for v, a in zip(values, accs)) / n
                std_v = (sum((v - mean_v) ** 2 for v in values) / n) ** 0.5
                std_a = (sum((a - mean_a) ** 2 for a in accs) / n) ** 0.5
                if std_v > 0 and std_a > 0:
                    param_correlations[pname] = round(cov / (std_v * std_a), 4)
    
    # 准确率统计：合并 Optuna COMPLETE + 磁盘有结果的 trial
    all_acc_values = [acc for _, acc in disk_acc_values] if disk_acc_values else \
        [t.value for t in completed if t.value is not None]
    
    if all_acc_values:
        acc_mean = sum(all_acc_values) / len(all_acc_values)
        acc_stats = {
            'mean': round(acc_mean, 4),
            'max': round(max(all_acc_values), 4),
            'min': round(min(all_acc_values), 4),
            'std': round(
                (sum((v - acc_mean) ** 2 for v in all_acc_values) / len(all_acc_values)) ** 0.5, 4
            ) if len(all_acc_values) >= 2 else 0,
            'count': len(all_acc_values),
        }
    else:
        acc_stats = {'mean': 0, 'max': 0, 'min': 0, 'std': 0, 'count': 0}
    
    # 最优结果：对比 Optuna 记录 vs 磁盘记录，取更优者
    if completed and (disk_best_value is None or study.best_value >= disk_best_value):
        best_result = {
            'trial_number': study.best_trial.number,
            'best_value': study.best_value,
            'best_params': dict(study.best_params),
            'source': 'optuna_study',
        }
    elif disk_best_trial is not None:
        best_result = {
            'trial_number': disk_best_trial.number,
            'best_value': disk_best_value,
            'best_params': dict(disk_best_trial.params),
            'source': 'on_disk_summary',
        }
    else:
        best_result = {
            'trial_number': None, 'best_value': None,
            'best_params': {}, 'source': 'none',
        }
    
    summary = {
        '_meta': {
            'generated_by': 'AutoHPO',
            'version': '2.0',
            'timestamp': datetime.now().isoformat(),
            'description': '自动超参数优化完整汇总数据（供AI分析）',
        },
        'study_info': {
            'study_name': study.study_name,
            'direction': study.direction.name,
            'base_config': search_space_config.get('base_config', ''),
            'objective_metric': metric_key,
            'total_trials': len(study.trials),
            'completed_trials': len(completed),
            'failed_trials': len(failed),
            'pruned_trials': len(pruned),
            'trials_with_disk_results': len(disk_acc_values),
            'total_time_seconds': round(hpo_time, 1),
        },
        'search_space': search_space_config.get('search_space', {}),
        'fixed_overrides': search_space_config.get('fixed_overrides', {}),
        'best_result': best_result,
        'analysis': {
            'param_importance': param_importance,
            'param_correlations': param_correlations,
            'accuracy_stats': acc_stats,
        },
        'trials': trial_details,
    }
    
    # 保存 JSON
    json_path = out_dir / 'hpo_summary.json'
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=str)
    print(f"  [SAVED] 结构化汇总(AI): {json_path}")
    
    # 保存 CSV（包含所有有结果的 trial，不仅限于 COMPLETE）
    if disk_acc_values or completed:
        csv_path = out_dir / 'hpo_summary.csv'
        all_param_keys = sorted(set().union(
            *(t.params.keys() for t, _ in (disk_acc_values if disk_acc_values else
                                           [(t, t.value) for t in completed]))
        ))
        
        fieldnames = ['trial', 'state', 'val_acc', 'filter_sparsity', 'connection_sparsity',
                       'passive_deaths', 'training_time'] + all_param_keys
        
        rows = []
        for trial, acc in (disk_acc_values if disk_acc_values else
                           [(t, t.value) for t in completed]):
            row = {
                'trial': trial.number,
                'state': trial.state.name,
                'val_acc': f"{acc:.4f}",
                'filter_sparsity': trial.user_attrs.get('final_filter_sparsity', ''),
                'connection_sparsity': trial.user_attrs.get('final_connection_sparsity', ''),
                'passive_deaths': trial.user_attrs.get('total_passive_deaths', ''),
                'training_time': trial.user_attrs.get('trial_time', ''),
            }
            for key in all_param_keys:
                val = trial.params.get(key, '')
                row[key] = f"{val:.6f}" if isinstance(val, float) else val
            rows.append((acc, row))
        
        rows.sort(key=lambda x: x[0], reverse=True)
        
        with open(csv_path, 'w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for _, row in rows:
                writer.writerow(row)
        print(f"  [SAVED] 表格汇总(CSV): {csv_path}")
    
    return summary


# ============================================================
# 可视化（生成图表供用户观看）
# ============================================================

def generate_visualizations(study: 'optuna.Study', output_dir: str):
    """
    生成 HPO 可视化图表。
    
    需要 matplotlib，如果未安装则跳过。
    生成的图表：
    1. 优化历史曲线（accuracy 随 trial 变化）
    2. 参数重要性柱状图
    3. 各参数与 accuracy 的关系散点图
    4. 平行坐标图（所有参数 + accuracy 对比）
    """
    try:
        import matplotlib
        matplotlib.use('Agg')  # 无头模式，不需要显示器
        import matplotlib.pyplot as plt
        import matplotlib.gridspec as gridspec
    except ImportError:
        print("  [SKIP] 可视化需要 matplotlib，请安装: pip install matplotlib")
        return
    
    out_dir = Path(output_dir)
    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    
    # 回退到磁盘数据：如果 Optuna COMPLETE 不足，尝试从 summary.json 恢复
    disk_trials = []
    for trial in study.trials:
        summary_file = out_dir / f"hpo_trial_{trial.number:04d}" / 'summary.json'
        if summary_file.exists():
            try:
                with open(summary_file, 'r', encoding='utf-8') as f:
                    s = json.load(f)
                acc = s.get('best_val_acc', 0)
                if isinstance(acc, (int, float)) and acc > 0:
                    disk_trials.append((trial, acc))
            except Exception:
                pass
    
    viz_source = disk_trials if len(disk_trials) > len(completed) else \
        [(t, t.value) for t in completed]
    
    if len(viz_source) < 2:
        print("  [SKIP] 有结果的 trial 不足 2 个，跳过可视化")
        return
    
    # 设置中文字体
    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial Unicode MS', 'sans-serif']
    plt.rcParams['axes.unicode_minus'] = False
    plt.rcParams['figure.dpi'] = 150
    
    # ---- 图1: 优化历史 ----
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    trial_nums = [t.number for t, _ in viz_source]
    accs = [acc for _, acc in viz_source]
    best_so_far = []
    current_best = float('-inf')
    for acc in accs:
        current_best = max(current_best, acc)
        best_so_far.append(current_best)
    
    ax = axes[0]
    ax.scatter(trial_nums, accs, c='#3498db', s=60, alpha=0.7, edgecolors='white', linewidth=0.5, zorder=3)
    ax.plot(trial_nums, best_so_far, 'r-', linewidth=2, label='Best so far', zorder=2)
    ax.set_xlabel('Trial')
    ax.set_ylabel('Validation Accuracy (%)')
    ax.set_title('Optimization History')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # ---- 图2: 参数重要性 ----
    ax = axes[1]
    try:
        importance = optuna.importance.get_param_importances(study)
        params_sorted = sorted(importance.items(), key=lambda x: x[1], reverse=True)
        names = [k.split('.')[-1] for k, _ in params_sorted]
        values = [v for _, v in params_sorted]
        colors = plt.cm.RdYlGn_r([v / max(values) if max(values) > 0 else 0 for v in values])
        bars = ax.barh(range(len(names)), values, color=colors, edgecolor='white', linewidth=0.5)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names)
        ax.set_xlabel('Importance')
        ax.set_title('Parameter Importance')
        ax.invert_yaxis()
        # 在柱状图上标注数值
        for bar, val in zip(bars, values):
            ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                    f'{val:.3f}', va='center', fontsize=9)
    except Exception:
        ax.text(0.5, 0.5, 'Not enough data\nfor importance analysis',
                ha='center', va='center', transform=ax.transAxes, fontsize=12, color='gray')
        ax.set_title('Parameter Importance')
    
    plt.tight_layout()
    fig.savefig(out_dir / 'plot_optimization_history.png', bbox_inches='tight')
    plt.close(fig)
    print(f"  [SAVED] 图表: {out_dir / 'plot_optimization_history.png'}")
    
    # ---- 图3: 参数-准确率散点图 ----
    param_names = sorted(set().union(*(t.params.keys() for t, _ in viz_source)))
    n_params = len(param_names)
    
    if n_params > 0:
        cols = min(3, n_params)
        rows = (n_params + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows))
        if n_params == 1:
            axes = [axes]
        elif rows > 1:
            axes = axes.flatten()
        else:
            axes = list(axes) if n_params > 1 else [axes]
        
        for i, pname in enumerate(param_names):
            ax = axes[i]
            vals = [t.params.get(pname) for t, _ in viz_source]
            acc_vals = [acc for _, acc in viz_source]
            
            if all(isinstance(v, (int, float)) for v in vals if v is not None):
                scatter = ax.scatter(vals, acc_vals, c=acc_vals, cmap='RdYlGn', s=60,
                                     edgecolors='white', linewidth=0.5, zorder=3)
                ax.set_xlabel(pname.split('.')[-1])
                ax.set_ylabel('val_acc (%)')
                plt.colorbar(scatter, ax=ax, label='acc')
                best_idx = acc_vals.index(max(acc_vals))
                ax.scatter([vals[best_idx]], [acc_vals[best_idx]], c='red', s=120,
                           marker='*', zorder=4, label='Best')
                ax.legend(fontsize=8)
            else:
                categories = sorted(set(vals))
                data = [[acc for (t, acc) in viz_source if t.params.get(pname) == cat]
                        for cat in categories]
                ax.boxplot(data, labels=[str(c) for c in categories])
                ax.set_xlabel(pname.split('.')[-1])
                ax.set_ylabel('val_acc (%)')
            
            ax.set_title(pname.split('.')[-1])
            ax.grid(True, alpha=0.3)
        
        for i in range(n_params, len(axes)):
            axes[i].set_visible(False)
        
        plt.tight_layout()
        fig.savefig(out_dir / 'plot_param_accuracy.png', bbox_inches='tight')
        plt.close(fig)
        print(f"  [SAVED] 图表: {out_dir / 'plot_param_accuracy.png'}")
    
    # ---- 图4: Trial 对比柱状图 ----
    fig, axes = plt.subplots(2, 1, figsize=(max(10, len(viz_source) * 0.8), 8))
    
    sorted_viz = sorted(viz_source, key=lambda x: x[1], reverse=True)
    trial_labels = [f"T{t.number}" for t, _ in sorted_viz]
    accs_sorted = [acc for _, acc in sorted_viz]
    
    # 准确率柱状图
    ax = axes[0]
    best_trial_num = sorted_viz[0][0].number
    colors = ['#e74c3c' if t.number == best_trial_num else '#3498db' for t, _ in sorted_viz]
    bars = ax.bar(trial_labels, accs_sorted, color=colors, edgecolor='white', linewidth=0.5)
    ax.set_ylabel('Validation Accuracy (%)')
    ax.set_title('Trial Comparison (sorted by accuracy)')
    for bar, acc in zip(bars, accs_sorted):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                f'{acc:.2f}', ha='center', va='bottom', fontsize=8)
    ax.grid(True, alpha=0.3, axis='y')
    
    # 稀疏度柱状图
    ax = axes[1]
    conn_sparsity = [t.user_attrs.get('final_connection_sparsity', 0) for t, _ in sorted_viz]
    filter_sparsity = [t.user_attrs.get('final_filter_sparsity', 0) for t, _ in sorted_viz]
    x = range(len(trial_labels))
    width = 0.35
    ax.bar([xi - width / 2 for xi in x], conn_sparsity, width, label='Connection Sparsity',
           color='#3498db', edgecolor='white', linewidth=0.5)
    ax.bar([xi + width / 2 for xi in x], filter_sparsity, width, label='Filter Sparsity',
           color='#e67e22', edgecolor='white', linewidth=0.5)
    ax.set_xticks(list(x))
    ax.set_xticklabels(trial_labels)
    ax.set_ylabel('Sparsity')
    ax.set_title('Sparsity Comparison')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    fig.savefig(out_dir / 'plot_trial_comparison.png', bbox_inches='tight')
    plt.close(fig)
    print(f"  [SAVED] 图表: {out_dir / 'plot_trial_comparison.png'}")


# ============================================================
# 实验数据归档迁移
# ============================================================

def archive_experiment(output_dir: str, study_db_path: str = None):
    """
    将 HPO 实验数据从 experiments/ 迁移到 experiments_archive/ 目录。
    
    归档规则：
    1. 将整个 HPO 输出目录移动到 experiments_archive/ 下
    2. 保持目录结构不变
    3. 如果目标已存在，添加序号后缀
    4. Study DB 不归档（保留在持久位置供后续 HPO 复用）
    """
    import shutil
    
    src_path = Path(output_dir)
    if not src_path.exists():
        print("  [SKIP] 输出目录不存在，跳过归档")
        return None
    
    # 归档前：如果输出目录内有 study.db 的副本，删除它（主 DB 在持久位置）
    local_db = src_path / 'study.db'
    if local_db.exists() and study_db_path and str(local_db.resolve()) != str(Path(study_db_path).resolve()):
        local_db.unlink()
    
    # 归档根目录：与 experiments/ 同级的 experiments_archive/
    archive_root = src_path.parent.parent / 'experiments_archive'
    archive_root.mkdir(parents=True, exist_ok=True)
    
    # 目标路径
    archive_dest = archive_root / src_path.name
    
    # 如果目标已存在，添加序号
    if archive_dest.exists():
        counter = 1
        while archive_dest.exists():
            archive_dest = archive_root / f"{src_path.name}_{counter}"
            counter += 1
    
    # 移动目录
    shutil.move(str(src_path), str(archive_dest))
    
    print(f"  [ARCHIVED] 实验数据已归档:")
    print(f"    原位置: {src_path}")
    print(f"    归档至: {archive_dest}")
    
    return str(archive_dest)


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
        
        # 3. 构建 epoch 级别回调（供 MedianPruner 中途决策）
        def on_epoch_result(epoch: int, val_acc: float) -> bool:
            trial.report(val_acc, epoch)
            return trial.should_prune()
        
        # 4. 执行训练
        try:
            result = run_single_trial(
                base_config_path=base_config,
                overrides=params,
                fixed_overrides=fixed_overrides,
                trial_name=trial_name,
                output_dir=args.output_dir,
                gpu_id=args.gpu_id,
                train_epochs=args.epochs_per_trial,
                on_epoch_callback=on_epoch_result,
            )
        except EarlyPrunedException:
            print(f"  [PRUNED] Trial {trial.number}: MedianPruner 提前终止")
            raise optuna.TrialPruned()
        except RuntimeError as e:
            print(f"  [FAILED] Trial {trial.number}: {e}")
            raise
        
        # 5. 提取目标指标
        metric_value = result.get(metric_name, 0.0)
        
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
    parser.add_argument('--no-archive', action='store_true',
                        help='完成后不自动归档实验数据')
    parser.add_argument('--no-visualize', action='store_true',
                        help='完成后不生成可视化图表')
    parser.add_argument('--reset-study', action='store_true',
                        help='清除历史 Study 数据，从零开始（不复用之前的探索结果）')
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
    
    # 3. 设置持久 Study DB 路径（跨运行复用，积累历史知识）
    #    Study DB 放在固定位置: experiments/hpo_studies/{study_name}.db
    #    这样每次新运行都能加载之前的 trial 历史，贝叶斯优化能持续改进
    studies_dir = PROJECT_ROOT / 'experiments' / 'hpo_studies'
    studies_dir.mkdir(parents=True, exist_ok=True)
    study_db_path = studies_dir / f'{args.study_name}.db'
    storage = f"sqlite:///{study_db_path}"
    
    # 4. 设置本次运行的输出目录（存放 trial 训练产物和报告）
    if args.output_dir is None:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        args.output_dir = str(PROJECT_ROOT / 'experiments' / f'hpo_{args.study_name}_{timestamp}')
    
    # 重要：将相对路径解析为绝对路径
    # 子进程 (train.py) 的工作目录是 PROJECT_ROOT，而用户可能从 src/ 目录运行
    # 如果不转换为绝对路径，相对路径会被子进程错误解析
    output_dir = Path(args.output_dir).resolve()
    args.output_dir = str(output_dir)  # 同步更新 args，确保传递给子进程的是绝对路径
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 5. 保存搜索空间副本到输出目录
    import shutil
    shutil.copy2(str(resolve_path(args.search_space)), output_dir / 'search_space.yaml')
    
    # 6. 配置 Optuna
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
    
    # 如果用户要求重置，删除旧 Study DB
    if args.reset_study and study_db_path.exists():
        study_db_path.unlink()
        print(f"  [RESET] 已清除历史 Study: {study_db_path}")
    
    # 创建/恢复 Study（使用 SQLite 持久化，支持跨运行续跑）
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
    print(f"  Study 数据库: {study_db_path} {'(已有历史)' if existing_trials > 0 else '(新建)'}")
    print(f"  提前终止: {'禁用' if args.no_pruner else '启用 (MedianPruner)'}")
    if existing_trials > 0:
        print(f"  [知识复用] 发现 {existing_trials} 个历史 trial，"
              f"贝叶斯优化器将基于历史结果推荐更优参数")
    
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
    
    # 8. 生成报告、汇总、可视化、归档
    completed_trials = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    
    if completed_trials:
        # 8a. Markdown 报告 + 最优参数 YAML
        generate_report(study, str(output_dir), args.search_space)
        save_best_config(study, search_space_config, str(output_dir))
        
        # 8b. 结构化数据汇总（JSON + CSV，供 AI 分析）
        generate_structured_summary(study, search_space_config, str(output_dir), hpo_time)
        
        # 8c. 可视化图表
        if not args.no_visualize:
            print(f"\n  生成可视化图表...")
            generate_visualizations(study, str(output_dir))
        
        # 打印结果摘要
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
        print(f"    结构化汇总: {output_dir / 'hpo_summary.json'}")
        print(f"    表格汇总: {output_dir / 'hpo_summary.csv'}")
        if not args.no_visualize:
            print(f"    优化历史图: {output_dir / 'plot_optimization_history.png'}")
            print(f"    参数关系图: {output_dir / 'plot_param_accuracy.png'}")
            print(f"    Trial对比图: {output_dir / 'plot_trial_comparison.png'}")
        print(f"    Study DB(持久): {study_db_path}")
        print(f"    搜索空间备份: {output_dir / 'search_space.yaml'}")
        print(f"{'='*60}")
        
        # 8d. 自动归档（移动 trial 产物到 experiments_archive/，保留 Study DB）
        if not args.no_archive:
            print(f"\n  正在归档实验数据...")
            archive_path = archive_experiment(str(output_dir), str(study_db_path))
            if archive_path:
                print(f"\n  [提示] 查看本次结果: {archive_path}")
                print(f"  [提示] Study DB 已保留: {study_db_path}")
                print(f"         下次运行将自动加载历史，持续优化")
        
        print(f"\n{'='*60}")
        print(f"  全部流程完成！")
        print(f"{'='*60}")
    else:
        print("\n  [WARNING] 没有成功完成的 trial。请检查训练配置和搜索空间。")


if __name__ == '__main__':
    main()
