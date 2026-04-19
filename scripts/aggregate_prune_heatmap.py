# -*- coding: utf-8 -*-
"""
Heatmap aggregator for LNN pruning analytics.

Reads analytics/importance_snapshots + prune_events.jsonl across multiple
experiments, and emits consolidated data ready for heatmap visualization.

Usage:
    python scripts/aggregate_prune_heatmap.py ^
        --exp-dirs experiments/runA experiments/runB ^
        --output artifacts/heatmaps ^
        --consistency-threshold 0.7
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional


def canonicalize_module(name: str) -> str:
    """
    Map module names like 'layer2.3.conv1' to 'layer2/block3/conv1'
    so they align with prune_events summary keys.
    """
    if not name:
        return 'unknown'
    parts = name.split('.')
    if len(parts) >= 3 and parts[0].startswith('layer'):
        layer = parts[0]
        block = parts[1] if parts[1].isdigit() else parts[1]
        conv = parts[-1]
        return f'{layer}/block{block}/{conv}'
    return name


def canonicalize_block(layer: str, block_idx: int, conv_key: str) -> str:
    base = conv_key.replace('_stats', '')
    return f'{layer}/block{block_idx}/{base}'


class ImportanceAggregator:
    def __init__(self):
        self._sum: List[float] = []
        self._count: List[int] = []

    def _ensure(self, length: int):
        while len(self._sum) < length:
            self._sum.append(0.0)
            self._count.append(0)

    def add(self, values: List[float]):
        if not values:
            return
        self._ensure(len(values))
        for idx, val in enumerate(values):
            if val is None:
                continue
            self._sum[idx] += float(val)
            self._count[idx] += 1

    def to_dict(self) -> Dict[str, List[Optional[float]]]:
        means: List[Optional[float]] = []
        for s, c in zip(self._sum, self._count):
            means.append((s / c) if c else None)
        return {
            'mean': means,
            'count': self._count,
        }


class PruneAggregator:
    def __init__(self):
        self._hits: List[int] = []
        self._conn_sum: List[float] = []
        self.event_total: int = 0

    def _ensure(self, length: int):
        while len(self._hits) < length:
            self._hits.append(0)
            self._conn_sum.append(0.0)

    def add_target_indices(self, indices: List[int]):
        if not indices:
            return
        self.event_total += 1
        max_idx = max(indices)
        self._ensure(max_idx + 1)
        for idx in indices:
            if idx < 0:
                continue
            self._hits[idx] += 1

    def add_pruned_counts(self, counts: List[float]):
        if not counts:
            return
        self._ensure(len(counts))
        for idx, val in enumerate(counts):
            if val is None:
                continue
            self._conn_sum[idx] += float(val)

    def stats(self, threshold: float) -> Dict[str, object]:
        ratios: List[float] = []
        if self.event_total > 0:
            ratios = [h / self.event_total for h in self._hits]
        else:
            ratios = [0.0 for _ in self._hits]
        high_freq = [
            idx for idx, ratio in enumerate(ratios) if ratio >= threshold and self.event_total > 0
        ]
        return {
            'hits': self._hits,
            'hit_ratios': ratios,
            'connection_pruned': self._conn_sum,
            'event_total': self.event_total,
            'max_hit_ratio': max(ratios) if ratios else 0.0,
            'high_frequency_indices': high_freq,
        }


def load_importance(importance_dir: Path, aggregators: Dict[str, ImportanceAggregator]):
    if not importance_dir.exists():
        return
    for snap_path in sorted(importance_dir.glob('epoch_*.json')):
        try:
            data = json.loads(snap_path.read_text(encoding='utf-8'))
        except json.JSONDecodeError:
            continue
        for layer_entry in data.get('layers', []):
            values = layer_entry.get('filter_importance')
            if not values:
                continue
            name = canonicalize_module(layer_entry.get('layer') or layer_entry.get('name', ''))
            aggregators.setdefault(name, ImportanceAggregator()).add(values)


def load_prune_events(
    prune_path: Path,
    aggregators: Dict[str, PruneAggregator],
):
    if not prune_path.exists():
        return
    with prune_path.open('r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            summary = record.get('evolution_summary') or {}
            for block in summary.get('blocks', []):
                layer_name = block.get('layer', 'layer')
                block_idx = block.get('block', 0)
                for conv_key in ['conv1_stats', 'conv2_stats', 'conv3_stats']:
                    stats = block.get(conv_key) or {}
                    target_indices = stats.get('target_indices') or []
                    prune_summary = stats.get('filter_pruned_counts') or stats.get('prune_summary', {})
                    counts = []
                    if isinstance(prune_summary, dict):
                        counts = prune_summary.get('pruned_filter_counts') or []
                    elif isinstance(prune_summary, list):
                        counts = prune_summary
                    key = canonicalize_block(layer_name, block_idx, conv_key)
                    agg = aggregators.setdefault(key, PruneAggregator())
                    agg.add_target_indices(target_indices)
                    agg.add_pruned_counts(counts)


def sanitize_filename(key: str) -> str:
    safe = key.replace('/', '__').replace(':', '_')
    safe = safe.replace('\\', '__').replace(' ', '_')
    return safe


def write_csv(path: Path, rows: List[Dict[str, object]], headers: List[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Aggregate importance snapshots + prune events into heatmap-friendly data.",
    )
    parser.add_argument(
        '--exp-dirs',
        nargs='+',
        required=True,
        help='Experiment directories that contain analytics/ outputs.',
    )
    parser.add_argument(
        '--output',
        required=True,
        help='Directory to store aggregated heatmap artifacts.',
    )
    parser.add_argument(
        '--consistency-threshold',
        type=float,
        default=0.7,
        help='Ratio threshold for marking filters as high-frequency pruned.',
    )
    return parser


def main():
    parser = build_argument_parser()
    args = parser.parse_args()

    exp_dirs = [Path(p) for p in args.exp_dirs]
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    importance_aggs: Dict[str, ImportanceAggregator] = {}
    prune_ratio_aggs: Dict[str, ImportanceAggregator] = {}
    prune_conn_aggs: Dict[str, ImportanceAggregator] = {}
    prune_event_counts: Dict[str, List[int]] = defaultdict(list)

    processed = []
    for exp_dir in exp_dirs:
        analytics_dir = exp_dir / 'analytics'
        if not analytics_dir.exists():
            print(f'[WARN] Skip {exp_dir}: analytics/ missing')
            continue
        processed.append(str(exp_dir))
        local_importance_aggs: Dict[str, ImportanceAggregator] = {}
        local_prune_aggs: Dict[str, PruneAggregator] = {}
        load_importance(analytics_dir / 'importance_snapshots', local_importance_aggs)
        load_prune_events(analytics_dir / 'prune_events.jsonl', local_prune_aggs)

        # Each experiment contributes one normalized vector, preventing long/noisy runs
        # from dominating the final heatmap statistics.
        for key, agg in local_importance_aggs.items():
            importance_aggs.setdefault(key, ImportanceAggregator()).add(agg.to_dict()['mean'])
        for key, agg in local_prune_aggs.items():
            stats = agg.stats(args.consistency_threshold)
            prune_ratio_aggs.setdefault(key, ImportanceAggregator()).add(stats['hit_ratios'])
            prune_conn_aggs.setdefault(key, ImportanceAggregator()).add(stats['connection_pruned'])
            prune_event_counts[key].append(int(stats['event_total']))

    report = {
        'experiments': processed,
        'consistency_threshold': args.consistency_threshold,
        'importance': {},
        'prune': {},
    }

    imp_csv_dir = output_dir / 'importance_matrices'
    prune_csv_dir = output_dir / 'prune_matrices'
    summary_rows = []

    for key, agg in importance_aggs.items():
        info = agg.to_dict()
        report['importance'][key] = info
        rows = []
        for idx, (mean_val, count) in enumerate(zip(info['mean'], info['count'])):
            rows.append({
                '滤波器索引': idx,
                '平均重要性': f'{mean_val:.6f}' if mean_val is not None else '',
                '样本数': count,
            })
        write_csv(
            imp_csv_dir / f'{sanitize_filename(key)}.csv',
            rows,
            headers=['滤波器索引', '平均重要性', '样本数'],
        )

    for key, agg in prune_ratio_aggs.items():
        ratio_info = agg.to_dict()
        conn_info = prune_conn_aggs.get(key, ImportanceAggregator()).to_dict()
        mean_event_total = (
            sum(prune_event_counts.get(key, [])) / len(prune_event_counts[key])
            if prune_event_counts.get(key)
            else 0.0
        )
        hit_ratios = [float(v) if v is not None else 0.0 for v in ratio_info['mean']]
        connection_pruned = [float(v) if v is not None else 0.0 for v in conn_info['mean']]
        estimated_hits = [int(round(ratio * mean_event_total)) for ratio in hit_ratios]
        high_freq = [idx for idx, ratio in enumerate(hit_ratios) if ratio >= args.consistency_threshold]
        stats = {
            'hits': estimated_hits,
            'hit_ratios': hit_ratios,
            'connection_pruned': connection_pruned,
            'event_total': mean_event_total,
            'max_hit_ratio': max(hit_ratios) if hit_ratios else 0.0,
            'high_frequency_indices': high_freq,
            'experiments': len(prune_event_counts.get(key, [])),
        }
        report['prune'][key] = stats
        rows = []
        for idx, (hit, ratio, conn) in enumerate(
            zip(stats['hits'], stats['hit_ratios'], stats['connection_pruned'])
        ):
            rows.append({
                '滤波器索引': idx,
                '命中次数': hit,
                '命中比例': f'{ratio:.6f}',
                '剪除连接数': f'{conn:.2f}',
            })
        write_csv(
            prune_csv_dir / f'{sanitize_filename(key)}.csv',
            rows,
            headers=['滤波器索引', '命中次数', '命中比例', '剪除连接数'],
        )
        summary_rows.append({
            '层名称': key,
            '平均事件数': f"{stats['event_total']:.2f}",
            '最大命中比例': f"{stats['max_hit_ratio']:.4f}",
            '高频索引数量': len(stats['high_frequency_indices']),
            '高频索引列表': ' '.join(map(str, stats['high_frequency_indices'])),
        })

    if summary_rows:
        write_csv(
            output_dir / 'prune_consistency_summary.csv',
            summary_rows,
            headers=['层名称', '平均事件数', '最大命中比例', '高频索引数量', '高频索引列表'],
        )

    report_path = output_dir / 'heatmap_report.json'
    with report_path.open('w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f'[OK] Heatmap artifacts saved to {output_dir}')


if __name__ == '__main__':
    main()
