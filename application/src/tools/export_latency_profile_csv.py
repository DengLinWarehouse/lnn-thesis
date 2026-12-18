# -*- coding: utf-8 -*-
"""
导出论文延迟 profile CSV。

用途：
1. 扫描指定实验根目录中的 summary.json
2. 汇总指定分组的推理延迟与推理显存
3. 生成可直接传给 export_thesis_tables.py 的 profile CSV

示例：
    python src/tools/export_latency_profile_csv.py ^
        --experiment-root "...\\真实实验_202604" ^
        --output-csv "...\\真实实验_202604\\thesis_tables\\latency_profile.csv"
"""

from __future__ import annotations

import argparse
import csv
import fnmatch
import json
from pathlib import Path
from statistics import mean
from typing import Dict, List


DEFAULT_PATTERNS = {
    'filter': ['profile_filter_seed*', 'latency_filter_seed*'],
    'unified': ['profile_unified_seed*', 'profile_unified_bt_seed*', 'latency_unified_seed*'],
    'mobilenet': ['mobilenet_seed*', 'mobilenetv3_seed*', 'mobilenetv3small_seed*'],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='导出论文延迟 profile CSV')
    parser.add_argument('--experiment-root', required=True, help='实验根目录')
    parser.add_argument('--output-csv', required=True, help='输出 CSV 路径')
    parser.add_argument(
        '--group-pattern',
        action='append',
        default=[],
        help='覆盖默认分组模式，格式: group=glob1;glob2',
    )
    return parser.parse_args()


def load_json(path: Path) -> dict:
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def to_float(value):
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


def match_group(exp_name: str, patterns: Dict[str, List[str]]) -> str | None:
    for group, group_patterns in patterns.items():
        for pattern in group_patterns:
            if fnmatch.fnmatch(exp_name, pattern):
                return group
    return None


def main() -> None:
    args = parse_args()
    experiment_root = Path(args.experiment_root).expanduser().resolve()
    output_csv = Path(args.output_csv).expanduser().resolve()
    patterns = build_patterns(args.group_pattern)

    grouped: Dict[str, List[dict]] = {}
    for summary_path in experiment_root.rglob('summary.json'):
        exp_dir = summary_path.parent
        if exp_dir.name == 'thesis_tables':
            continue
        group = match_group(exp_dir.name, patterns)
        if not group:
            continue

        summary = load_json(summary_path)
        latency_ms = to_float(summary.get('inference_time_ms'))
        gpu_memory_mb = to_float(summary.get('inference_gpu_memory_mb'))
        if gpu_memory_mb is None:
            gpu_memory_mb = to_float(summary.get('peak_gpu_memory_mb'))

        if latency_ms is None and gpu_memory_mb is None:
            continue

        grouped.setdefault(group, []).append({
            'experiment_name': summary.get('experiment_name') or exp_dir.name,
            'latency_ms': latency_ms,
            'gpu_memory_mb': gpu_memory_mb,
        })

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(output_csv, 'w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['group', 'latency_ms', 'gpu_memory_mb', 'source_experiments'])
        for group in sorted(grouped):
            items = grouped[group]
            latency_values = [item['latency_ms'] for item in items if item['latency_ms'] is not None]
            memory_values = [item['gpu_memory_mb'] for item in items if item['gpu_memory_mb'] is not None]
            writer.writerow([
                group,
                f'{mean(latency_values):.6f}' if latency_values else '',
                f'{mean(memory_values):.6f}' if memory_values else '',
                ';'.join(item['experiment_name'] for item in items),
            ])

    print(f'[OK] 延迟 profile 已导出: {output_csv}')


if __name__ == '__main__':
    main()
