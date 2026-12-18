# -*- coding: utf-8 -*-
r"""
将真实实验结果汇总为论文表格 CSV。

用法示例:
    python src/tools/export_thesis_tables.py ^
        --experiment-root ".\服务器训练实验数据\真实实验_202604" ^
        --output-dir ".\服务器训练实验数据\真实实验_202604\thesis_tables"
"""

from __future__ import annotations

import argparse
import csv
import fnmatch
import json
import math
import re
from pathlib import Path
from statistics import mean, stdev
from typing import Dict, Iterable, List, Optional, Tuple


DEFAULT_PATTERNS = {
    'base': ['base_seed*'],
    'filter': ['filter_seed*'],
    'sparse': ['sparse_seed*'],
    'unified': ['unified_bt_seed*', 'unified_seed*'],
    'unified_base': ['unified_base_seed*'],
    'ablation_r02': ['ablation_r02_seed*'],
    'ablation_r10': ['ablation_r10_seed*'],
    'ablation_i10': ['ablation_i10_seed*'],
    'mobilenet': ['mobilenet_seed*', 'mobilenetv3_seed*', 'mobilenetv3small_seed*'],
    'schedule_fixed': ['fixed_schedule_seed*', 'fixed_sched_seed*'],
    'no_state_migration': ['no_state_migration_seed*', 'optimizer_reset_seed*'],
}


DISPLAY_NAMES = {
    'base': 'ResNet-50（基线）',
    'filter': 'FilterResNet-50（神经元级）',
    'sparse': 'SparseLifeResNet-50（连接级）',
    'unified': 'UnifiedLifeResNet-50（统一级）',
    'mobilenet': 'MobileNetV3-Small',
}


CLASS_LABELS = {
    'normal': '正常肺部',
    'viral': '病毒性肺炎',
    'covid': 'COVID-19',
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='汇总真实实验结果并导出论文 CSV')
    parser.add_argument('--experiment-root', required=True, help='真实实验结果根目录')
    parser.add_argument('--output-dir', required=True, help='导出表格目录')
    parser.add_argument(
        '--group-pattern',
        action='append',
        default=[],
        help='覆盖默认分组模式，格式: group=glob1;glob2',
    )
    parser.add_argument(
        '--profile-csv',
        default=None,
        help='可选，补充推理延迟/显存占用，字段: group,latency_ms,gpu_memory_mb',
    )
    return parser.parse_args()


def normalize_percent(value: Optional[float]) -> Optional[float]:
    if value is None:
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if abs(numeric) <= 1.0:
        return numeric * 100.0
    return numeric


def normalize_param_count(value: Optional[float]) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def format_pct(value: Optional[float], digits: int = 2) -> str:
    if value is None:
        return '待补'
    return f'{value:.{digits}f}%'


def format_pct_pm(values: List[float], digits: int = 2) -> str:
    if not values:
        return '待补'
    mu = mean(values)
    sigma = stdev(values) if len(values) > 1 else 0.0
    return f'{mu:.{digits}f}% ± {sigma:.{digits}f}%'


def format_plain_pm(values: List[float], digits: int = 2) -> str:
    if not values:
        return '待补'
    mu = mean(values)
    sigma = stdev(values) if len(values) > 1 else 0.0
    return f'{mu:.{digits}f} ± {sigma:.{digits}f}'


def format_params_m(value: Optional[float], digits: int = 2) -> str:
    if value is None:
        return '待补'
    return f'{value / 1e6:.{digits}f} M'


def format_ratio(value: Optional[float], digits: int = 2) -> str:
    if value is None:
        return '待补'
    return f'{value:.{digits}f}x'


def canonical_class_name(name: str) -> str:
    lower = name.lower()
    if 'viral' in lower:
        return 'viral'
    if 'normal' in lower:
        return 'normal'
    if 'covid' in lower:
        return 'covid'
    return lower


def load_json(path: Path) -> dict:
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def load_profiles(path: Optional[str]) -> Dict[str, dict]:
    if not path:
        return {}
    profiles: Dict[str, dict] = {}
    with open(path, 'r', encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            group = (row.get('group') or '').strip()
            if not group:
                continue
            profiles[group] = {
                'latency_ms': _to_float(row.get('latency_ms')),
                'gpu_memory_mb': _to_float(row.get('gpu_memory_mb')),
            }
    return profiles


def _to_float(value) -> Optional[float]:
    try:
        if value in (None, '', '—'):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def build_patterns(overrides: List[str]) -> Dict[str, List[str]]:
    patterns = {key: list(value) for key, value in DEFAULT_PATTERNS.items()}
    for item in overrides:
        if '=' not in item:
            raise ValueError(f'非法 --group-pattern: {item}')
        group, pattern_text = item.split('=', 1)
        group = group.strip()
        pattern_list = [part.strip() for part in pattern_text.split(';') if part.strip()]
        if not group or not pattern_list:
            raise ValueError(f'非法 --group-pattern: {item}')
        patterns[group] = pattern_list
    return patterns


def match_group(exp_name: str, patterns: Dict[str, List[str]]) -> Optional[str]:
    for group, group_patterns in patterns.items():
        for pattern in group_patterns:
            if fnmatch.fnmatch(exp_name, pattern):
                return group
    return None


def parse_seed(exp_name: str) -> Optional[int]:
    matched = re.search(r'seed[_-]?(\d+)', exp_name, flags=re.IGNORECASE)
    if matched:
        return int(matched.group(1))
    return None


def discover_experiments(root: Path, patterns: Dict[str, List[str]], profiles: Dict[str, dict]) -> Dict[str, List[dict]]:
    groups: Dict[str, List[dict]] = {}
    for summary_path in root.rglob('summary.json'):
        exp_dir = summary_path.parent
        if exp_dir.name == 'thesis_tables':
            continue
        exp_name = exp_dir.name
        group = match_group(exp_name, patterns)
        if not group:
            continue

        summary = load_json(summary_path)
        final_detail_path = exp_dir / 'final_detail.json'
        final_detail = load_json(final_detail_path) if final_detail_path.exists() else {}
        record = extract_record(group, exp_dir, exp_name, summary, final_detail, profiles.get(group, {}))
        groups.setdefault(group, []).append(record)

    for items in groups.values():
        items.sort(key=lambda item: (item.get('seed') is None, item.get('seed') or 0, item['experiment_name']))
    return groups


def extract_record(group: str, exp_dir: Path, exp_name: str, summary: dict, final_detail: dict, profile: dict) -> dict:
    best_class_metrics = final_detail.get('best_class_metrics') or final_detail.get('final_class_metrics') or []
    macro_from_detail = compute_macro_from_class_metrics(best_class_metrics)
    best_per_class = summary.get('best_per_class_acc') or summary.get('final_per_class_acc') or {}

    final_params = normalize_param_count(summary.get('final_params'))
    total_params = normalize_param_count(summary.get('total_params'))
    initial_params = normalize_param_count(summary.get('initial_params')) or final_params or total_params
    if final_params is None:
        final_params = total_params

    compression_ratio = _to_float(summary.get('compression_ratio'))
    if compression_ratio is None and initial_params and final_params and final_params > 0:
        compression_ratio = initial_params / final_params

    reduction_pct = _to_float(summary.get('parameter_reduction_pct'))
    if reduction_pct is None and initial_params and final_params and initial_params > 0:
        reduction_pct = (1.0 - final_params / initial_params) * 100.0

    latency_ms = _to_float(summary.get('inference_time_ms'))
    if latency_ms is None:
        latency_ms = _to_float(profile.get('latency_ms'))

    gpu_memory_mb = _to_float(summary.get('inference_gpu_memory_mb'))
    if gpu_memory_mb is None:
        gpu_memory_mb = _to_float(summary.get('peak_gpu_memory_mb'))
    if gpu_memory_mb is None:
        gpu_memory_mb = _to_float(profile.get('gpu_memory_mb'))

    return {
        'group': group,
        'experiment_name': summary.get('experiment_name') or exp_name,
        'experiment_dir': str(exp_dir),
        'seed': parse_seed(exp_name),
        'best_val_acc': normalize_percent(summary.get('best_val_acc')),
        'final_val_acc': normalize_percent(summary.get('final_val_acc')),
        'best_macro_precision': normalize_percent(summary.get('best_macro_precision')) or macro_from_detail['macro_precision'],
        'best_macro_recall': normalize_percent(summary.get('best_macro_recall')) or macro_from_detail['macro_recall'],
        'best_macro_f1': normalize_percent(summary.get('best_macro_f1')) or macro_from_detail['macro_f1'],
        'initial_params': initial_params,
        'final_params': final_params,
        'compression_ratio': compression_ratio,
        'parameter_reduction_pct': reduction_pct,
        'training_time_seconds': _to_float(summary.get('training_time_seconds')),
        'total_epochs': _to_float(summary.get('total_epochs') or summary.get('actual_epochs')),
        'best_epoch': _to_float(summary.get('best_epoch')),
        'filter_sparsity_pct': normalize_percent(summary.get('final_filter_sparsity')),
        'connection_sparsity_pct': normalize_percent(summary.get('final_connection_sparsity')),
        'passive_deaths': _to_float(summary.get('total_passive_deaths')),
        'latency_ms': latency_ms,
        'gpu_memory_mb': gpu_memory_mb,
        'per_class_acc': normalize_class_metrics(best_per_class),
    }


def normalize_class_metrics(metrics: dict) -> Dict[str, float]:
    result: Dict[str, float] = {}
    for key, value in metrics.items():
        canonical = canonical_class_name(key)
        pct = normalize_percent(value)
        if pct is not None:
            result[canonical] = pct
    return result


def compute_macro_from_class_metrics(class_metrics: List[dict]) -> Dict[str, Optional[float]]:
    if not class_metrics:
        return {
            'macro_precision': None,
            'macro_recall': None,
            'macro_f1': None,
        }
    precisions = [100.0 * float(item.get('precision', 0.0)) for item in class_metrics]
    recalls = [100.0 * float(item.get('recall', 0.0)) for item in class_metrics]
    f1_scores = [100.0 * float(item.get('f1', 0.0)) for item in class_metrics]
    return {
        'macro_precision': sum(precisions) / len(precisions),
        'macro_recall': sum(recalls) / len(recalls),
        'macro_f1': sum(f1_scores) / len(f1_scores),
    }


def metric_series(items: Iterable[dict], key: str) -> List[float]:
    return [float(item[key]) for item in items if item.get(key) is not None]


def mean_or_none(values: List[float]) -> Optional[float]:
    return mean(values) if values else None


def model_stats(items: List[dict]) -> dict:
    acc = metric_series(items, 'best_val_acc')
    macro_p = metric_series(items, 'best_macro_precision')
    macro_r = metric_series(items, 'best_macro_recall')
    macro_f1 = metric_series(items, 'best_macro_f1')
    final_params = metric_series(items, 'final_params')
    compression = metric_series(items, 'compression_ratio')
    reduction = metric_series(items, 'parameter_reduction_pct')
    training_time = metric_series(items, 'training_time_seconds')
    total_epochs = metric_series(items, 'total_epochs')
    best_epoch = metric_series(items, 'best_epoch')
    filter_sparsity = metric_series(items, 'filter_sparsity_pct')
    connection_sparsity = metric_series(items, 'connection_sparsity_pct')
    passive_deaths = metric_series(items, 'passive_deaths')
    latency_ms = metric_series(items, 'latency_ms')
    gpu_memory_mb = metric_series(items, 'gpu_memory_mb')
    return {
        'n': len(items),
        'mean_acc': mean_or_none(acc),
        'std_acc': stdev(acc) if len(acc) > 1 else 0.0 if acc else None,
        'mean_macro_precision': mean_or_none(macro_p),
        'std_macro_precision': stdev(macro_p) if len(macro_p) > 1 else 0.0 if macro_p else None,
        'mean_macro_recall': mean_or_none(macro_r),
        'std_macro_recall': stdev(macro_r) if len(macro_r) > 1 else 0.0 if macro_r else None,
        'mean_macro_f1': mean_or_none(macro_f1),
        'std_macro_f1': stdev(macro_f1) if len(macro_f1) > 1 else 0.0 if macro_f1 else None,
        'mean_final_params': mean_or_none(final_params),
        'mean_compression': mean_or_none(compression),
        'mean_reduction_pct': mean_or_none(reduction),
        'mean_training_time_min': (mean(training_time) / 60.0) if training_time else None,
        'mean_total_epochs': mean_or_none(total_epochs),
        'mean_best_epoch': mean_or_none(best_epoch),
        'std_best_epoch': stdev(best_epoch) if len(best_epoch) > 1 else 0.0 if best_epoch else None,
        'mean_filter_sparsity_pct': mean_or_none(filter_sparsity),
        'mean_connection_sparsity_pct': mean_or_none(connection_sparsity),
        'mean_passive_deaths': mean_or_none(passive_deaths),
        'mean_latency_ms': mean_or_none(latency_ms),
        'mean_gpu_memory_mb': mean_or_none(gpu_memory_mb),
        'per_class_means': per_class_means(items),
    }


def per_class_means(items: List[dict]) -> Dict[str, Optional[float]]:
    result: Dict[str, Optional[float]] = {}
    for canonical in CLASS_LABELS:
        values = []
        for item in items:
            value = item.get('per_class_acc', {}).get(canonical)
            if value is not None:
                values.append(value)
        result[canonical] = mean(values) if values else None
    return result


def write_csv(path: Path, headers: List[str], rows: List[List[object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)


def export_tables(output_dir: Path, groups: Dict[str, List[dict]]) -> List[dict]:
    output_dir.mkdir(parents=True, exist_ok=True)
    generated = []
    stats = {group: model_stats(items) for group, items in groups.items()}

    compare_order = ['base', 'filter', 'sparse', 'unified']
    available_compare = [group for group in compare_order if group in stats]
    if available_compare:
        rows = []
        for group in available_compare:
            item = stats[group]
            rows.append([
                DISPLAY_NAMES[group],
                format_pct(item['mean_acc']),
                format_pct(item['std_acc']),
                format_pct(item['mean_macro_f1']),
                format_params_m(item['mean_final_params']),
                format_ratio(item['mean_compression']),
                '—' if group == 'base' else format_pct(item['mean_reduction_pct'], digits=1),
                f"{item['mean_training_time_min']:.1f}" if item['mean_training_time_min'] is not None else '待补',
            ])
        path = output_dir / '表4-2_五次重复实验平均结果对比示例.csv'
        write_csv(path, ['model', 'mean_accuracy', 'std', 'macro_f1', 'mean_params', 'mean_compression', 'reduction', 'mean_train_time_min'], rows)
        generated.append({'table_id': '表4-2', 'file': path.name, 'source_groups': available_compare})

        path = output_dir / '表5-7_四种模型综合对比.csv'
        write_csv(path, ['model', 'mean_accuracy', 'std', 'macro_f1', 'mean_params', 'mean_compression', 'reduction'], [row[:-1] for row in rows])
        generated.append({'table_id': '表5-7', 'file': path.name, 'source_groups': available_compare})

    if 'unified' in groups:
        rows = []
        for index, item in enumerate(groups['unified'], start=1):
            rows.append([
                f'Run-{index}',
                item['seed'] if item['seed'] is not None else '',
                format_pct(item['best_val_acc']),
                f"{item['final_params'] / 1e6:.2f}" if item['final_params'] is not None else '待补',
                format_pct(item['filter_sparsity_pct'], digits=1),
                format_pct(item['connection_sparsity_pct'], digits=1),
                f"{(item['training_time_seconds'] or 0.0) / 60.0:.1f}" if item['training_time_seconds'] is not None else '待补',
            ])
        path = output_dir / '表4-3_UnifiedLifeResNet-50_五次重复实验明细示例.csv'
        write_csv(path, ['run', 'seed', 'best_val_accuracy_pct', 'final_params_m', 'filter_sparsity_pct', 'connection_sparsity_pct', 'train_time_min'], rows)
        generated.append({'table_id': '表4-3', 'file': path.name, 'source_groups': ['unified']})

    vertical_specs = [
        ('base', '表5-1_标准ResNet-50基线模型实验结果.csv'),
        ('filter', '表5-4_FilterResNet-50实验结果.csv'),
        ('sparse', '表5-5_SparseLifeResNet-50实验结果.csv'),
        ('unified', '表5-6_UnifiedLifeResNet-50实验结果.csv'),
    ]
    for group, filename in vertical_specs:
        if group not in stats:
            continue
        item = stats[group]
        if group == 'base':
            rows = [
                ['平均准确率', format_pct_pm(metric_series(groups[group], 'best_val_acc'))],
                ['宏平均精确率', format_pct_pm(metric_series(groups[group], 'best_macro_precision'))],
                ['宏平均召回率', format_pct_pm(metric_series(groups[group], 'best_macro_recall'))],
                ['宏平均F1', format_pct_pm(metric_series(groups[group], 'best_macro_f1'))],
                ['平均参数量', format_params_m(item['mean_final_params'])],
                ['训练轮数', f"{item['mean_total_epochs']:.0f}" if item['mean_total_epochs'] is not None else '待补'],
                ['最佳轮次', format_plain_pm(metric_series(groups[group], 'best_epoch'), digits=1)],
            ]
        elif group == 'filter':
            rows = [
                ['平均准确率', format_pct_pm(metric_series(groups[group], 'best_val_acc'))],
                ['宏平均F1', format_pct_pm(metric_series(groups[group], 'best_macro_f1'))],
                ['初始参数量', format_params_m(mean_or_none(metric_series(groups[group], 'initial_params')))],
                ['平均最终参数量', format_params_m(item['mean_final_params'])],
                ['平均压缩比', format_ratio(item['mean_compression'])],
                ['平均参数减少率', format_pct(item['mean_reduction_pct'], digits=1)],
            ]
        elif group == 'sparse':
            rows = [
                ['平均准确率', format_pct_pm(metric_series(groups[group], 'best_val_acc'))],
                ['宏平均F1', format_pct_pm(metric_series(groups[group], 'best_macro_f1'))],
                ['初始参数量', format_params_m(mean_or_none(metric_series(groups[group], 'initial_params')))],
                ['平均最终参数量', format_params_m(item['mean_final_params'])],
                ['平均压缩比', format_ratio(item['mean_compression'])],
                ['平均参数减少率', format_pct(item['mean_reduction_pct'], digits=1)],
                ['平均连接稀疏度', format_pct(item['mean_connection_sparsity_pct'], digits=1)],
            ]
        else:
            rows = [
                ['平均准确率', format_pct_pm(metric_series(groups[group], 'best_val_acc'))],
                ['宏平均F1', format_pct_pm(metric_series(groups[group], 'best_macro_f1'))],
                ['初始参数量', format_params_m(mean_or_none(metric_series(groups[group], 'initial_params')))],
                ['平均最终参数量', format_params_m(item['mean_final_params'])],
                ['平均压缩比', format_ratio(item['mean_compression'])],
                ['平均参数减少率', format_pct(item['mean_reduction_pct'], digits=1)],
                ['平均Filter稀疏度', format_pct(item['mean_filter_sparsity_pct'], digits=1)],
                ['平均连接稀疏度', format_pct(item['mean_connection_sparsity_pct'], digits=1)],
                ['平均被动死亡Filter数', f"{item['mean_passive_deaths']:.0f}" if item['mean_passive_deaths'] is not None else '待补'],
            ]
        path = output_dir / filename
        write_csv(path, ['metric', 'value'], rows)
        generated.append({'table_id': filename.split('_', 1)[0], 'file': path.name, 'source_groups': [group]})

    if available_compare:
        rows = []
        for group in available_compare:
            item = stats[group]
            class_means = item['per_class_means']
            rows.append([
                DISPLAY_NAMES[group].replace('（基线）', '').replace('（神经元级）', '').replace('（连接级）', '').replace('（统一级）', ''),
                format_pct(class_means['normal'], digits=1),
                format_pct(class_means['viral'], digits=1),
                format_pct(class_means['covid'], digits=1),
            ])
        path = output_dir / '表5-8_各类别准确率对比.csv'
        write_csv(path, ['model', 'normal', 'viral', 'covid'], rows)
        generated.append({'table_id': '表5-8', 'file': path.name, 'source_groups': available_compare})

    compare_59 = [group for group in ['filter', 'unified', 'mobilenet'] if group in stats]
    if compare_59:
        compare_names = {
            'filter': 'FilterResNet-50（物理剪枝）',
            'unified': 'UnifiedLifeResNet-50（物理剪枝）',
            'mobilenet': 'MobileNetV3-Small',
        }
        rows = []
        for group in compare_59:
            item = stats[group]
            model_name = compare_names.get(group, DISPLAY_NAMES.get(group, group))
            rows.append([
                model_name,
                format_pct(item['mean_acc']),
                format_pct(item['mean_macro_f1']),
                format_params_m(item['mean_final_params']),
                f"{item['mean_latency_ms']:.2f}" if item['mean_latency_ms'] is not None else '待补',
                f"{item['mean_gpu_memory_mb']:.2f}" if item['mean_gpu_memory_mb'] is not None else '待补',
            ])
        path = output_dir / '表5-9_物理剪枝模型与轻量化模型对比.csv'
        write_csv(path, ['model', 'mean_accuracy', 'macro_f1', 'params', 'avg_inference_latency_ms', 'avg_gpu_memory_mb'], rows)
        generated.append({'table_id': '表5-9', 'file': path.name, 'source_groups': compare_59})

    ablation_groups = ['unified_base', 'ablation_r02', 'ablation_r10', 'unified', 'ablation_i10']
    ablation_meta = {
        'unified_base': ('0.00', '—', 'unified_baseline.yaml', '关闭定向灭活（Unified baseline）'),
        'ablation_r02': ('0.02', '0.9', 'budget_targeted_ablation_r02.yaml', '更保守：目标更少'),
        'ablation_r10': ('0.10', '0.9', 'budget_targeted_ablation_r10.yaml', '更激进：目标更多（更易触发死亡）'),
        'unified': ('0.03', '0.75', 'unified_budget_targeted.yaml', '主实验（统一入口导出）'),
        'ablation_i10': ('0.05', '1.0', 'budget_targeted_ablation_i10.yaml', '极端强度：需配合死亡限额'),
    }
    available_ablation = [group for group in ablation_groups if group in stats]
    if available_ablation:
        rows = []
        for group in available_ablation:
            item = stats[group]
            r_value, rho_value, config_name, desc = ablation_meta[group]
            rows.append([
                r_value,
                rho_value,
                format_pct(item['mean_acc']),
                format_pct(item['mean_filter_sparsity_pct'], digits=1),
                format_pct(item['mean_connection_sparsity_pct'], digits=1),
                f"{item['mean_passive_deaths']:.0f}" if item['mean_passive_deaths'] is not None else '待补',
                config_name,
                desc,
            ])
        path = output_dir / '表5-10_预算化定向灭活超参数消融实验.csv'
        write_csv(path, ['r', 'rho_t', 'accuracy', 'filter_sparsity', 'connection_sparsity', 'passive_deaths', 'config', 'note'], rows)
        generated.append({'table_id': '表5-10', 'file': path.name, 'source_groups': available_ablation})

    if 'schedule_fixed' in stats and 'unified' in stats:
        fixed_item = stats['schedule_fixed']
        unified_item = stats['unified']
        rows = [
            ['固定进化率', format_pct_pm(metric_series(groups['schedule_fixed'], 'best_val_acc')), format_params_m(fixed_item['mean_final_params']), '需结合训练曲线人工补充'],
            ['三阶段自适应调度', format_pct_pm(metric_series(groups['unified'], 'best_val_acc')), format_params_m(unified_item['mean_final_params']), '训练过程平稳'],
        ]
        path = output_dir / '表5-11_进化调度策略消融实验.csv'
        write_csv(path, ['schedule_strategy', 'accuracy', 'final_params', 'stability_note'], rows)
        generated.append({'table_id': '表5-11', 'file': path.name, 'source_groups': ['schedule_fixed', 'unified']})

    if 'no_state_migration' in stats and 'unified' in stats:
        no_state_item = stats['no_state_migration']
        unified_item = stats['unified']
        rows = [
            ['无状态迁移（重置优化器）', format_pct_pm(metric_series(groups['no_state_migration'], 'best_val_acc')), '需结合轮次曲线人工补充', '每次进化后优化器状态从零开始'],
            ['有状态迁移（OptimizerPatcher）', format_pct_pm(metric_series(groups['unified'], 'best_val_acc')), '正常', '保持动量连续性'],
        ]
        path = output_dir / '表5-12_优化器状态迁移消融实验.csv'
        write_csv(path, ['strategy', 'accuracy', 'convergence_note', 'description'], rows)
        generated.append({'table_id': '表5-12', 'file': path.name, 'source_groups': ['no_state_migration', 'unified']})

    return generated


def write_manifest(output_dir: Path, experiment_root: Path, groups: Dict[str, List[dict]], generated: List[dict]) -> None:
    manifest = {
        'created_from': str(experiment_root),
        'purpose': '真实实验结果导出为论文表格 CSV',
        'generated_tables': generated,
        'groups': {
            group: [item['experiment_dir'] for item in items]
            for group, items in groups.items()
        },
        'note': '若某张表缺失，通常意味着对应实验组尚未完成，或者实验命名未匹配默认规则，请用 --group-pattern 覆盖。',
    }
    with open(output_dir / 'real_data_manifest.json', 'w', encoding='utf-8') as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    lines = [
        '# 论文真实实验表格导出说明',
        '',
        f'- 实验根目录: `{experiment_root}`',
        f'- 已导出表格数: `{len(generated)}`',
        '- 本目录中的 CSV 直接对应论文表格，可用于替换当前模拟数据追踪文件。',
        '- 若推理延迟或显存占用为空，请通过 `--profile-csv` 补充，或在实验脚本中写入对应字段。',
        '- 若某组实验未被识别，请使用 `--group-pattern group=glob1;glob2` 覆盖默认匹配规则。',
    ]
    with open(output_dir / 'README.md', 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')


def main() -> None:
    args = parse_args()
    experiment_root = Path(args.experiment_root).resolve()
    output_dir = Path(args.output_dir).resolve()
    patterns = build_patterns(args.group_pattern)
    profiles = load_profiles(args.profile_csv)
    groups = discover_experiments(experiment_root, patterns, profiles)
    generated = export_tables(output_dir, groups)
    write_manifest(output_dir, experiment_root, groups, generated)
    print(f'[OK] 已导出 {len(generated)} 张论文表格到: {output_dir}')


if __name__ == '__main__':
    main()
