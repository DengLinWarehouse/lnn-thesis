# -*- coding: utf-8 -*-
"""
全量实验批处理脚本
==================

一键启动所有实验训练，支持多 GPU 并行或单 GPU 串行。

实验类型：
  Phase 1: AutoHPO 超参数搜索（三种进化策略）
  Phase 2: 正式训练（使用 HPO 最优参数或默认配置）
  Phase 3: 轻量化模型对比实验
  Phase 4: 预训练知识保留验证

使用方式:
    # 单 GPU 全部串行（最简单，适合单卡服务器）
    python -m tools.run_all_experiments

    # 多 GPU 并行（三策略同时跑）
    python -m tools.run_all_experiments --gpus 0,1,2

    # 双卡并行
    python -m tools.run_all_experiments --gpus 0,1

    # 只跑 HPO 阶段
    python -m tools.run_all_experiments --phase hpo

    # 只跑正式训练
    python -m tools.run_all_experiments --phase train

    # 只跑对比实验和知识验证
    python -m tools.run_all_experiments --phase auxiliary

    # 全部跑，HPO 每策略 30 次，正式训练 100 epoch
    python -m tools.run_all_experiments --gpus 0,1,2 \
        --hpo-trials 30 --train-epochs 100

创建日期: 2026-02-13
"""

import os
import sys

# Windows 控制台 GBK 编码兼容
if sys.platform == 'win32' and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

# 修复 MKL 兼容性
os.environ['MKL_THREADING_LAYER'] = 'GNU'
import json
import time
import argparse
import subprocess
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Optional
from concurrent.futures import ProcessPoolExecutor, as_completed

# 项目根目录
PROJECT_ROOT = Path(__file__).parent.parent.parent
SRC_DIR = PROJECT_ROOT / 'src'


# ============================================================
# 任务定义
# ============================================================

def get_hpo_tasks(hpo_trials: int, epochs_per_trial: Optional[int]) -> List[Dict]:
    """定义 HPO 阶段的任务"""
    tasks = [
        {
            'name': 'HPO-统一进化',
            'type': 'hpo',
            'search_space': 'configs/hpo/unified_search_space.yaml',
            'study_name': 'unified',
            'n_trials': hpo_trials,
            'epochs_per_trial': epochs_per_trial,
        },
        {
            'name': 'HPO-连接级进化',
            'type': 'hpo',
            'search_space': 'configs/hpo/connection_search_space.yaml',
            'study_name': 'connection',
            'n_trials': max(hpo_trials // 2, 10),  # 搜索空间小，少搜一些
            'epochs_per_trial': epochs_per_trial,
        },
        {
            'name': 'HPO-神经元级进化',
            'type': 'hpo',
            'search_space': 'configs/hpo/neuron_search_space.yaml',
            'study_name': 'neuron',
            'n_trials': max(hpo_trials // 2, 10),
            'epochs_per_trial': epochs_per_trial,
        },
    ]
    return tasks


def load_hpo_best_params(study_name: str) -> Dict:
    """
    从持久 Study DB 中加载 HPO 最优参数。
    
    Returns:
        最优参数字典（flat key=value 格式），如果没有历史则返回空字典
    """
    studies_dir = PROJECT_ROOT / 'experiments' / 'hpo_studies'
    db_path = studies_dir / f'{study_name}.db'
    
    if not db_path.exists():
        return {}
    
    try:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        storage = f"sqlite:///{db_path}"
        study = optuna.load_study(study_name=study_name, storage=storage)
        
        completed = [t for t in study.trials
                     if t.state == optuna.trial.TrialState.COMPLETE]
        if not completed:
            return {}
        
        best = study.best_params
        print(f"    [HPO] {study_name}: 加载最优参数 (来自 {len(completed)} 个历史trial, "
              f"best_acc={study.best_value:.2f}%)")
        return best
    except Exception as e:
        print(f"    [WARN] 加载 {study_name} HPO 历史失败: {e}")
        return {}


def get_train_tasks(train_epochs: int, use_hpo_params: bool = True) -> List[Dict]:
    """
    定义正式训练阶段的任务。
    
    Args:
        train_epochs: 训练轮数
        use_hpo_params: 是否从 HPO 历史中加载最优参数覆盖默认配置
    """
    # 尝试加载 HPO 最优参数
    hpo_unified = {}
    hpo_connection = {}
    hpo_neuron = {}
    
    if use_hpo_params:
        print("\n  加载 HPO 最优参数...")
        hpo_unified = load_hpo_best_params('unified')
        hpo_connection = load_hpo_best_params('connection')
        hpo_neuron = load_hpo_best_params('neuron')
        
        if not any([hpo_unified, hpo_connection, hpo_neuron]):
            print("    [INFO] 未找到 HPO 历史数据，使用默认配置")
    
    tasks = [
        # 三种核心策略（使用 HPO 最优参数）
        {
            'name': '训练-统一进化(HPO最优参数)' if hpo_unified else '训练-统一进化(默认参数)',
            'type': 'train',
            'config': 'configs/experiments/unified_budget_targeted.yaml',
            'epochs': train_epochs,
            'experiment_name': 'formal_unified_budget_targeted',
            'overrides': hpo_unified,
        },
        {
            'name': '训练-统一进化(基线,无定向灭活)',
            'type': 'train',
            'config': 'configs/experiments/unified_baseline.yaml',
            'epochs': train_epochs,
            'experiment_name': 'formal_unified_baseline',
            'overrides': {},  # 基线不使用 HPO 参数
        },
        {
            'name': '训练-连接级进化(HPO最优参数)' if hpo_connection else '训练-连接级进化(默认参数)',
            'type': 'train',
            'config': 'configs/experiments/connection_evolution.yaml',
            'epochs': train_epochs,
            'experiment_name': 'formal_connection_evolution',
            'overrides': hpo_connection,
        },
        {
            'name': '训练-神经元级进化(HPO最优参数)' if hpo_neuron else '训练-神经元级进化(默认参数)',
            'type': 'train',
            'config': 'configs/experiments/filter_evolution.yaml',
            'epochs': train_epochs,
            'experiment_name': 'formal_filter_evolution',
            'overrides': hpo_neuron,
        },
        # 消融实验（使用固定参数，不使用 HPO 结果）
        {
            'name': '消融-定向灭活r=0.02',
            'type': 'train',
            'config': 'configs/experiments/budget_targeted_ablation_r02.yaml',
            'epochs': train_epochs,
            'experiment_name': 'formal_ablation_r02',
            'overrides': {},
        },
        {
            'name': '消融-定向灭活r=0.10',
            'type': 'train',
            'config': 'configs/experiments/budget_targeted_ablation_r10.yaml',
            'epochs': train_epochs,
            'experiment_name': 'formal_ablation_r10',
            'overrides': {},
        },
        {
            'name': '消融-定向灭活i=1.0',
            'type': 'train',
            'config': 'configs/experiments/budget_targeted_ablation_i10.yaml',
            'epochs': train_epochs,
            'experiment_name': 'formal_ablation_i10',
            'overrides': {},
        },
    ]
    return tasks


def get_auxiliary_tasks() -> List[Dict]:
    """定义辅助实验任务"""
    tasks = [
        {
            'name': '对比-MobileNetV3训练',
            'type': 'script',
            'script': str(SRC_DIR / 'train_mobilenet.py'),
            'args': ['--epochs', '50'],
        },
        {
            'name': '对比-剪枝vs轻量化报告',
            'type': 'script',
            'script': str(SRC_DIR / 'compare_pruning_vs_lightweight.py'),
            'args': ['--report-only'],
        },
        {
            'name': '验证-下载ImageNette',
            'type': 'script',
            'script': str(SRC_DIR / 'download_imagenet_subset.py'),
            'args': ['--dataset', 'imagenette'],
        },
    ]
    return tasks


# ============================================================
# 任务执行器
# ============================================================

def run_task(task: Dict, gpu_id: Optional[int] = None) -> Dict:
    """
    在子进程中执行单个任务。
    
    Returns:
        包含任务结果的字典
    """
    task_name = task['name']
    task_type = task['type']
    start_time = time.time()
    
    env = os.environ.copy()
    env['MKL_THREADING_LAYER'] = 'GNU'
    env['HPO_QUIET_MODE'] = '1'  # 批处理模式：HPO 子进程不实时输出日志
    if gpu_id is not None:
        env['CUDA_VISIBLE_DEVICES'] = str(gpu_id)
    
    try:
        if task_type == 'hpo':
            cmd = [
                sys.executable, '-m', 'tools.auto_hpo',
                '--search-space', task['search_space'],
                '--n-trials', str(task['n_trials']),
                '--no-archive',  # 批处理模式不自动归档，最后统一归档
            ]
            if task.get('epochs_per_trial'):
                cmd.extend(['--epochs-per-trial', str(task['epochs_per_trial'])])
            # 注意：不传 --gpu-id，由 CUDA_VISIBLE_DEVICES 控制
        
        elif task_type == 'train':
            cmd = [
                sys.executable, str(SRC_DIR / 'train.py'),
                '--config', str(SRC_DIR / task['config']),
                '--name', task['experiment_name'],
            ]
            if task.get('epochs'):
                cmd.append(f"training.epochs={task['epochs']}")
            # 注入 HPO 最优参数作为命令行覆盖
            for key, value in task.get('overrides', {}).items():
                cmd.append(f"{key}={value}")
            # 注意：不传 --gpu-id，由 CUDA_VISIBLE_DEVICES 控制
        
        elif task_type == 'script':
            cmd = [sys.executable, task['script']] + task.get('args', [])
        
        else:
            return {'name': task_name, 'status': 'error', 'message': f"未知任务类型: {task_type}"}
        
        print(f"\n  [启动] {task_name}" + (f" (GPU {gpu_id})" if gpu_id is not None else ""))
        
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            cwd=str(SRC_DIR),
            encoding='utf-8',
            errors='replace',
            env=env,
        )
        
        elapsed = time.time() - start_time
        
        if result.returncode == 0:
            return {
                'name': task_name,
                'status': 'success',
                'elapsed_seconds': round(elapsed, 1),
                'gpu_id': gpu_id,
            }
        else:
            # 提取错误信息的最后几行
            stderr_tail = result.stderr.strip().split('\n')[-5:] if result.stderr else []
            stdout_tail = result.stdout.strip().split('\n')[-5:] if result.stdout else []
            return {
                'name': task_name,
                'status': 'failed',
                'exit_code': result.returncode,
                'elapsed_seconds': round(elapsed, 1),
                'gpu_id': gpu_id,
                'stderr_tail': '\n'.join(stderr_tail),
                'stdout_tail': '\n'.join(stdout_tail),
            }
    
    except Exception as e:
        elapsed = time.time() - start_time
        return {
            'name': task_name,
            'status': 'error',
            'message': str(e),
            'elapsed_seconds': round(elapsed, 1),
            'gpu_id': gpu_id,
        }


def run_tasks_sequential(tasks: List[Dict], gpu_id: Optional[int] = None) -> List[Dict]:
    """串行执行任务列表"""
    results = []
    for i, task in enumerate(tasks, 1):
        print(f"\n{'='*60}")
        print(f"  [{i}/{len(tasks)}] {task['name']}")
        print(f"{'='*60}")
        
        result = run_task(task, gpu_id)
        results.append(result)
        
        if result['status'] == 'success':
            print(f"  [完成] {task['name']} ({result['elapsed_seconds']:.0f}s)")
        else:
            print(f"  [失败] {task['name']}: {result.get('stderr_tail', result.get('message', ''))}")
    
    return results


def run_tasks_parallel(tasks: List[Dict], gpu_ids: List[int]) -> List[Dict]:
    """
    多 GPU 并行执行任务列表。
    
    策略：将任务分配到不同 GPU，每个 GPU 串行执行分配给它的任务。
    当某个 GPU 的任务先完成时，会从待分配队列取下一个任务。
    """
    results = []
    task_queue = list(tasks)
    
    print(f"\n  并行模式: {len(gpu_ids)} 个 GPU, {len(tasks)} 个任务")
    print(f"  GPU: {gpu_ids}")
    
    with ProcessPoolExecutor(max_workers=len(gpu_ids)) as executor:
        # 初始分配：每个 GPU 一个任务
        futures = {}
        for gpu_id in gpu_ids:
            if task_queue:
                task = task_queue.pop(0)
                future = executor.submit(run_task, task, gpu_id)
                futures[future] = (task, gpu_id)
        
        # 等待完成并动态分配
        while futures:
            for future in as_completed(futures):
                task, gpu_id = futures.pop(future)
                result = future.result()
                results.append(result)
                
                status_icon = '✓' if result['status'] == 'success' else '✗'
                print(f"  [{status_icon}] {task['name']} (GPU {gpu_id}, "
                      f"{result.get('elapsed_seconds', 0):.0f}s)")
                
                # 从队列取下一个任务分配给空闲 GPU
                if task_queue:
                    next_task = task_queue.pop(0)
                    next_future = executor.submit(run_task, next_task, gpu_id)
                    futures[next_future] = (next_task, gpu_id)
                
                break  # 重新进入 as_completed 循环
    
    return results


# ============================================================
# 实验数据归档
# ============================================================

def archive_batch_data(output_dir: Path):
    """
    将批处理产生的所有实验数据归档到 experiments_archive/。
    
    归档范围：
    1. 批处理报告目录（batch_xxx/）
    2. experiments/ 下所有 HPO 产物目录（hpo_xxx/）
    3. experiments/ 下所有正式训练产物目录（formal_xxx/）
    
    不归档：
    - experiments/hpo_studies/（持久 Study DB，供后续 HPO 复用）
    """
    import shutil
    
    experiments_dir = output_dir.parent  # experiments/
    archive_root = experiments_dir.parent / 'experiments_archive'
    archive_root.mkdir(parents=True, exist_ok=True)
    
    archived_count = 0
    
    # 扫描 experiments/ 下的所有子目录（排除 hpo_studies）
    if experiments_dir.exists():
        for item in sorted(experiments_dir.iterdir()):
            if not item.is_dir():
                continue
            if item.name == 'hpo_studies':
                continue  # 保留持久 Study DB
            
            dest = archive_root / item.name
            if dest.exists():
                counter = 1
                while dest.exists():
                    dest = archive_root / f"{item.name}_{counter}"
                    counter += 1
            
            shutil.move(str(item), str(dest))
            archived_count += 1
    
    if archived_count > 0:
        print(f"  [ARCHIVED] 已归档 {archived_count} 个实验目录 → {archive_root}")
        print(f"  [提示] Study DB 已保留: {experiments_dir / 'hpo_studies'}/")
    else:
        print(f"  [SKIP] 没有需要归档的实验数据")


# ============================================================
# 汇总报告
# ============================================================

def generate_batch_report(all_results: List[Dict], output_dir: Path, total_time: float):
    """生成批处理汇总报告"""
    report_path = output_dir / 'batch_report.md'
    json_path = output_dir / 'batch_summary.json'
    
    success = [r for r in all_results if r['status'] == 'success']
    failed = [r for r in all_results if r['status'] in ('failed', 'error')]
    
    # Markdown 报告
    lines = [
        "# 全量实验批处理报告",
        f"\n> 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"> 总耗时: {total_time:.0f}s ({total_time/3600:.1f}h)",
        "",
        "## 概览",
        "",
        f"| 指标 | 值 |",
        f"|------|------|",
        f"| 总任务数 | {len(all_results)} |",
        f"| 成功 | {len(success)} |",
        f"| 失败 | {len(failed)} |",
        f"| 总耗时 | {total_time:.0f}s ({total_time/3600:.1f}h) |",
        "",
        "## 任务详情",
        "",
        "| # | 任务 | 状态 | GPU | 耗时 |",
        "|---|------|------|-----|------|",
    ]
    
    for i, r in enumerate(all_results, 1):
        status = '✓ 成功' if r['status'] == 'success' else '✗ 失败'
        gpu = r.get('gpu_id', '-')
        elapsed = f"{r.get('elapsed_seconds', 0):.0f}s"
        lines.append(f"| {i} | {r['name']} | {status} | {gpu} | {elapsed} |")
    
    if failed:
        lines.extend(["", "## 失败详情", ""])
        for r in failed:
            lines.append(f"### {r['name']}")
            lines.append(f"```")
            lines.append(r.get('stderr_tail', r.get('message', '未知错误')))
            lines.append(f"```")
            lines.append("")
    
    lines.extend(["", "---", "*由 run_all_experiments 自动生成*"])
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    
    # JSON 汇总
    summary = {
        'timestamp': datetime.now().isoformat(),
        'total_time_seconds': round(total_time, 1),
        'total_tasks': len(all_results),
        'success': len(success),
        'failed': len(failed),
        'results': all_results,
    }
    
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=str)
    
    print(f"\n  [SAVED] 批处理报告: {report_path}")
    print(f"  [SAVED] 批处理汇总: {json_path}")


# ============================================================
# 主入口
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description='全量实验批处理 - 一键启动所有实验',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  # 单 GPU 全部串行
  python -m tools.run_all_experiments

  # 3 卡并行
  python -m tools.run_all_experiments --gpus 0,1,2

  # 只跑 HPO
  python -m tools.run_all_experiments --phase hpo --hpo-trials 30

  # 只跑正式训练
  python -m tools.run_all_experiments --phase train --train-epochs 100

  # 只跑辅助实验（轻量化对比 + 知识验证）
  python -m tools.run_all_experiments --phase auxiliary

  # 全部跑
  python -m tools.run_all_experiments --gpus 0,1 --hpo-trials 30 --train-epochs 100

阶段说明:
  hpo       - AutoHPO 超参数搜索（三种策略）
  train     - 正式训练（核心策略 + 消融实验）
  auxiliary - 轻量化对比 + 预训练知识验证
  all       - 全部（默认）
        """,
    )
    
    parser.add_argument('--gpus', type=str, default=None,
                        help='GPU 编号列表，逗号分隔（如 0,1,2）。不指定则使用默认 GPU')
    parser.add_argument('--phase', type=str, default='all',
                        choices=['all', 'hpo', 'train', 'auxiliary'],
                        help='执行阶段 (默认: all)')
    
    # HPO 参数
    parser.add_argument('--hpo-trials', type=int, default=20,
                        help='HPO 每策略 trial 数 (默认: 20)')
    parser.add_argument('--hpo-epochs', type=int, default=None,
                        help='HPO 每 trial 训练轮数（不指定则用配置默认值）')
    
    # 训练参数
    parser.add_argument('--train-epochs', type=int, default=100,
                        help='正式训练轮数 (默认: 100)')
    
    # 控制选项
    parser.add_argument('--dry-run', action='store_true',
                        help='只打印任务列表，不实际执行')
    parser.add_argument('--no-archive', action='store_true',
                        help='完成后不自动归档实验数据')
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    # 解析 GPU 列表
    gpu_ids = None
    if args.gpus:
        gpu_ids = [int(g.strip()) for g in args.gpus.split(',')]
    
    # 收集所有任务
    all_tasks = []
    
    if args.phase in ('all', 'hpo'):
        hpo_tasks = get_hpo_tasks(args.hpo_trials, args.hpo_epochs)
        all_tasks.extend(hpo_tasks)
    
    if args.phase in ('all', 'train'):
        train_tasks = get_train_tasks(args.train_epochs)
        all_tasks.extend(train_tasks)
    
    if args.phase in ('all', 'auxiliary'):
        aux_tasks = get_auxiliary_tasks()
        all_tasks.extend(aux_tasks)
    
    if not all_tasks:
        print("[ERROR] 没有任务需要执行")
        return
    
    # 打印任务计划
    print("\n" + "=" * 60)
    print("  全量实验批处理")
    print("=" * 60)
    print(f"  执行阶段: {args.phase}")
    print(f"  总任务数: {len(all_tasks)}")
    if gpu_ids:
        print(f"  GPU: {gpu_ids} (并行)")
    else:
        print(f"  GPU: 默认 (串行)")
    
    if args.phase in ('all', 'hpo'):
        print(f"  HPO: 每策略 {args.hpo_trials} trials"
              + (f", 每trial {args.hpo_epochs} epochs" if args.hpo_epochs else ""))
    if args.phase in ('all', 'train'):
        print(f"  正式训练: {args.train_epochs} epochs")
    
    print(f"\n  任务列表:")
    for i, task in enumerate(all_tasks, 1):
        print(f"    {i:2d}. [{task['type']:6s}] {task['name']}")
    
    print(f"\n{'='*60}")
    
    if args.dry_run:
        print("  [DRY RUN] 仅打印任务列表，不实际执行")
        return
    
    # 创建批处理输出目录
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = PROJECT_ROOT / 'experiments' / f'batch_{timestamp}'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 执行任务
    total_start = time.time()
    
    if gpu_ids and len(gpu_ids) > 1:
        # 多 GPU 并行：按阶段分批并行
        all_results = []
        
        # HPO 任务并行
        hpo_batch = [t for t in all_tasks if t['type'] == 'hpo']
        if hpo_batch:
            print(f"\n{'='*60}")
            print(f"  Phase 1: AutoHPO 超参数搜索 ({len(hpo_batch)} 个任务)")
            print(f"{'='*60}")
            results = run_tasks_parallel(hpo_batch, gpu_ids)
            all_results.extend(results)
        
        # 训练任务并行
        train_batch = [t for t in all_tasks if t['type'] == 'train']
        if train_batch:
            print(f"\n{'='*60}")
            print(f"  Phase 2: 正式训练 ({len(train_batch)} 个任务)")
            print(f"{'='*60}")
            results = run_tasks_parallel(train_batch, gpu_ids)
            all_results.extend(results)
        
        # 辅助任务串行（通常较快，不需要并行）
        aux_batch = [t for t in all_tasks if t['type'] == 'script']
        if aux_batch:
            print(f"\n{'='*60}")
            print(f"  Phase 3: 辅助实验 ({len(aux_batch)} 个任务)")
            print(f"{'='*60}")
            results = run_tasks_sequential(aux_batch, gpu_ids[0])
            all_results.extend(results)
    else:
        # 单 GPU / 无 GPU 串行
        single_gpu = gpu_ids[0] if gpu_ids else None
        all_results = run_tasks_sequential(all_tasks, single_gpu)
    
    total_time = time.time() - total_start
    
    # 生成汇总报告
    generate_batch_report(all_results, output_dir, total_time)
    
    # 归档实验数据（将 experiments/ 下的所有产物迁移到 experiments_archive/）
    if not args.no_archive:
        print(f"\n  正在归档实验数据...")
        archive_batch_data(output_dir)
    
    # 打印最终摘要
    success = [r for r in all_results if r['status'] == 'success']
    failed = [r for r in all_results if r['status'] != 'success']
    
    print(f"\n{'='*60}")
    print(f"  全量实验完成！")
    print(f"{'='*60}")
    print(f"  总任务: {len(all_results)} (成功: {len(success)}, 失败: {len(failed)})")
    print(f"  总耗时: {total_time:.0f}s ({total_time/3600:.1f}h)")
    
    if args.no_archive:
        print(f"  报告: {output_dir / 'batch_report.md'}")
    
    if failed:
        print(f"\n  失败任务:")
        for r in failed:
            print(f"    ✗ {r['name']}: {r.get('stderr_tail', r.get('message', ''))[:80]}")
    
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
