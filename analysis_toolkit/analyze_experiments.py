# -*- coding: utf-8 -*-
"""
LNN 实验数据分析工具 v3.0
=========================

功能：
  1. list       - 列出所有实验（experiments + experiments_archive）
  2. compare    - 多实验横向对比（含训练曲线、逐类精度）
  3. report     - 单实验详细报告
  4. curves     - 训练曲线可视化（loss / acc / sparsity / per-class）
  5. confusion  - 混淆矩阵可视化
  6. hpo        - HPO 调优结果汇总分析
  7. full       - 全量分析（自动扫描所有实验 + 生成全部图表）

使用方式（默认已自动扫描 `服务器训练实验数据/` 及其子目录；如需关闭可加 --no-auto-server-roots，另可用 --extra-roots 指定更多目录）:
    python analysis_toolkit/analyze_experiments.py list
    python analysis_toolkit/analyze_experiments.py compare exp1 exp2 -o ./analysis_output
    python analysis_toolkit/analyze_experiments.py report exp_name
    python analysis_toolkit/analyze_experiments.py curves exp_name -o ./analysis_output
    python analysis_toolkit/analyze_experiments.py confusion exp_name -o ./analysis_output
    python analysis_toolkit/analyze_experiments.py hpo --hpo-dir experiments_archive/hpo_xxx
    python analysis_toolkit/analyze_experiments.py full -o ./analysis_output

创建日期: 2026-01-27
更新日期: 2026-02-28 (v3.0 - 适配 training_history.json / final_detail.json)
"""

import os
import sys
import json
import math
import argparse
import hashlib
import sqlite3
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / 'src'
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

CACHE_DIR = Path('analysis_cache')
CACHE_DB_PATH = CACHE_DIR / 'experiments_cache.db'
COMPARE_DISPLAY_LIMIT = 12
PLOT_LIMIT = 8

# ──────────────────────────────────────────────
#  数据加载层
# ──────────────────────────────────────────────

def _normalize_roots(paths: List[str]) -> List[str]:
    """去重并解析所有搜索根目录"""
    normalized: List[str] = []
    seen = set()
    for raw in paths:
        if not raw:
            continue
        path = Path(raw).expanduser()
        try:
            resolved = str(path.resolve())
        except Exception:
            resolved = str(path)
        if resolved not in seen:
            seen.add(resolved)
            normalized.append(resolved)
    return normalized


def _detect_server_roots() -> List[str]:
    """
    自动发现 `服务器训练实验数据/` 目录及其直接子目录，用于无感接入远程实验快照。
    """
    roots: List[str] = []
    base = Path('服务器训练实验数据')
    if not base.exists():
        return roots
    candidates = [base]
    try:
        candidates.extend([p for p in base.iterdir() if p.is_dir()])
    except Exception:
        pass
    for cand in candidates:
        try:
            resolved = str(cand.resolve())
        except Exception:
            resolved = str(cand)
        roots.append(resolved)
    return roots


def _ensure_cache_dir():
    CACHE_DIR.mkdir(parents=True, exist_ok=True)


def _ensure_db() -> sqlite3.Connection:
    _ensure_cache_dir()
    conn = sqlite3.connect(CACHE_DB_PATH)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS experiments (
            path TEXT PRIMARY KEY,
            dir_name TEXT,
            summary_json TEXT,
            has_history INTEGER,
            has_detail INTEGER,
            last_ingested TEXT,
            checksum TEXT,
            is_dirty INTEGER,
            dirty_reason TEXT
        )
        """
    )
    return conn


def _compute_checksum(exp_dir: Path) -> str:
    h = hashlib.md5()
    for fname in ('summary.json', 'training_history.json', 'final_detail.json'):
        fp = exp_dir / fname
        if fp.exists():
            try:
                stat = fp.stat()
            except OSError:
                continue
            h.update(fp.name.encode('utf-8'))
            h.update(str(stat.st_size).encode('utf-8'))
            h.update(str(int(stat.st_mtime_ns)).encode('utf-8'))
    return h.hexdigest()


def _clean_summary(summary: Dict[str, Any]) -> Tuple[Dict[str, Any], bool, str]:
    cleaned = json.loads(json.dumps(summary))
    issues: List[str] = []

    def sanitize(key: str, low: Optional[float] = None, high: Optional[float] = None):
        val = cleaned.get(key)
        if val is None:
            issues.append(f"{key} 缺失")
            return
        try:
            num = float(val)
        except (TypeError, ValueError):
            issues.append(f"{key} 非数值: {val}")
            cleaned[key] = None
            return
        if not math.isfinite(num):
            issues.append(f"{key} 非有限值: {val}")
            cleaned[key] = None
            return
        clamped = num
        if low is not None and clamped < low:
            clamped = low
        if high is not None and clamped > high:
            clamped = high
        if clamped != num:
            issues.append(f"{key} 超范围已裁剪 ({num}->{clamped})")
        cleaned[key] = clamped

    sanitize('best_val_acc', 0.0, 100.0)
    sanitize('final_val_acc', 0.0, 100.0)
    for sparsity_key in ('final_connection_sparsity', 'final_filter_sparsity'):
        if sparsity_key in cleaned:
            sanitize(sparsity_key, 0.0, 1.0)

    is_dirty = any(issues)
    notes = '; '.join(issues)
    if is_dirty:
        cleaned['_cleaning_notes'] = issues
    return cleaned, is_dirty, notes


def _load_cached_experiments(include_dirty: bool = False) -> List[Dict[str, Any]]:
    if not CACHE_DB_PATH.exists():
        return []
    conn = sqlite3.connect(CACHE_DB_PATH)
    cursor = conn.cursor()
    if include_dirty:
        cursor.execute("SELECT path, dir_name, summary_json, has_history, has_detail, is_dirty, dirty_reason FROM experiments")
    else:
        cursor.execute("SELECT path, dir_name, summary_json, has_history, has_detail, is_dirty, dirty_reason FROM experiments WHERE is_dirty IS NULL OR is_dirty = 0")
    rows = cursor.fetchall()
    conn.close()
    results = []
    for path, dir_name, summary_json, has_history, has_detail, is_dirty, dirty_reason in rows:
        summary = {}
        if summary_json:
            try:
                summary = json.loads(summary_json)
            except json.JSONDecodeError:
                summary = {}
        results.append({
            'path': path,
            'dir_name': dir_name,
            'summary': summary,
            'history': {},
            'detail': {},
            'has_history': bool(has_history),
            'has_detail': bool(has_detail),
            'is_dirty': bool(is_dirty),
            'dirty_reason': dirty_reason,
        })
    return results


def _select_top_experiments(exps: List[Dict[str, Any]], limit: int) -> List[Dict[str, Any]]:
    if limit <= 0:
        return exps
    sorted_list = sorted(
        exps,
        key=lambda e: e.get('summary', {}).get('best_val_acc') or 0.0,
        reverse=True
    )
    return sorted_list[:limit]


def _find_experiment_dirs(*search_roots: str) -> List[Path]:
    """在多个根目录下递归查找含 summary.json 的实验目录（去重）"""
    seen = set()
    results = []
    for root in search_roots:
        rp = Path(root)
        if not rp.exists():
            continue
        for sj in rp.rglob('summary.json'):
            d = sj.parent.resolve()
            if d not in seen:
                seen.add(d)
                results.append(d)
    results.sort(key=lambda p: p.name)
    return results


def load_experiment(exp_dir: Path) -> Dict[str, Any]:
    """加载一个实验目录的全部数据"""
    data: Dict[str, Any] = {'path': str(exp_dir), 'dir_name': exp_dir.name}

    sp = exp_dir / 'summary.json'
    if sp.exists():
        with open(sp, 'r', encoding='utf-8') as f:
            data['summary'] = json.load(f)

    hp = exp_dir / 'training_history.json'
    if hp.exists():
        with open(hp, 'r', encoding='utf-8') as f:
            data['history'] = json.load(f)

    dp = exp_dir / 'final_detail.json'
    if dp.exists():
        with open(dp, 'r', encoding='utf-8') as f:
            data['detail'] = json.load(f)

    cp = exp_dir / 'config.yaml'
    if not cp.exists():
        cp = exp_dir / 'config.json'
    if cp.exists():
        if cp.suffix == '.yaml':
            try:
                import yaml
                with open(cp, 'r', encoding='utf-8') as f:
                    data['config'] = yaml.safe_load(f)
            except Exception:
                pass
        else:
            with open(cp, 'r', encoding='utf-8') as f:
                data['config'] = json.load(f)

    return data


def resolve_experiment(name: str, search_roots: List[str]) -> Optional[Path]:
    """通过名称或路径解析出实验目录"""
    p = Path(name)
    if p.is_dir() and (p / 'summary.json').exists():
        return p
    for root in search_roots:
        candidate = Path(root) / name
        if candidate.is_dir() and (candidate / 'summary.json').exists():
            return candidate
        for sj in Path(root).rglob('summary.json'):
            if sj.parent.name == name:
                return sj.parent
    return None


# ──────────────────────────────────────────────
#  命令: ingest
# ──────────────────────────────────────────────

def cmd_ingest(search_roots: List[str]):
    """增量汇总实验数据到缓存数据库"""
    dirs = _find_experiment_dirs(*search_roots)
    if not dirs:
        print("未找到任何可汇总的实验目录")
        return

    conn = _ensure_db()
    cur = conn.cursor()
    ingested = skipped = dirty = 0

    print(f"\n{'='*90}")
    print(f"  实验数据汇总（共 {len(dirs)} 个目录）")
    print(f"{'='*90}")

    for d in dirs:
        checksum = _compute_checksum(d)
        cur.execute("SELECT checksum FROM experiments WHERE path=?", (str(d),))
        row = cur.fetchone()
        if row and row[0] == checksum:
            skipped += 1
            continue

        exp = load_experiment(d)
        summary = exp.get('summary')
        if not summary:
            print(f"  [WARN] 跳过 {d}: 缺少 summary.json")
            continue

        cleaned, is_dirty, notes = _clean_summary(summary)
        cur.execute(
            """
            REPLACE INTO experiments
            (path, dir_name, summary_json, has_history, has_detail,
             last_ingested, checksum, is_dirty, dirty_reason)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(d),
                d.name,
                json.dumps(cleaned, ensure_ascii=False),
                1 if exp.get('history') else 0,
                1 if exp.get('detail') else 0,
                datetime.now().isoformat(),
                checksum,
                1 if is_dirty else 0,
                notes,
            )
        )
        ingested += 1
        if is_dirty:
            dirty += 1
            print(f"  [DIRTY] {d}: {notes or '数据异常'}")
        else:
            print(f"  [OK] {d}")

    conn.commit()
    conn.close()

    print(f"\n  汇总完成：新增/更新 {ingested} 个目录，跳过 {skipped} 个未变化目录，标记脏数据 {dirty} 个。\n")


# ──────────────────────────────────────────────
#  命令: list
# ──────────────────────────────────────────────

def cmd_list(search_roots: List[str]):
    """列出所有实验"""
    cached_all = _load_cached_experiments(include_dirty=True)
    use_cache = bool(cached_all)

    if use_cache:
        clean = [e for e in cached_all if not e.get('is_dirty')]
        dirty_count = len([e for e in cached_all if e.get('is_dirty')])
        experiments = clean or cached_all
        print(f"[INFO] 从缓存加载 {len(experiments)} 个实验，脏数据 {dirty_count} 个已默认过滤")
    else:
        dirs = _find_experiment_dirs(*search_roots)
        if not dirs:
            print("未找到任何实验（已搜索: " + ", ".join(search_roots) + "）")
            return
        experiments = []
        for d in dirs:
            exp = load_experiment(d)
            exp['path'] = str(d)
            exp['dir_name'] = d.name
            experiments.append(exp)

    rows = []
    for exp in experiments:
        summary = exp.get('summary', {})
        name = summary.get('experiment_name', exp.get('dir_name', Path(exp.get('path', '')).name))
        rows.append({
            'name': name,
            'best_acc': summary.get('best_val_acc', 0),
            'final_acc': summary.get('final_val_acc', 0),
            'epochs': summary.get('actual_epochs', summary.get('total_epochs', '?')),
            'conn_sp': summary.get('final_connection_sparsity', 0),
            'filt_sp': summary.get('final_filter_sparsity', 0),
            'nan': summary.get('nan_terminated', False),
            'hist': exp.get('has_history', bool(exp.get('history'))),
            'detail': exp.get('has_detail', bool(exp.get('detail'))),
            'path': exp.get('path'),
        })

    rows.sort(key=lambda x: x['best_acc'], reverse=True)

    print(f"\n{'='*110}")
    print(f"  实验列表  （共 {len(rows)} 个）")
    print(f"{'='*110}")
    hdr = (f"{'#':>3}  {'实验名称':<36} {'BestAcc':>8} {'FinalAcc':>8} "
           f"{'Epochs':>6} {'ConnSp':>7} {'FiltSp':>7} {'NaN':>4} {'Hist':>4} {'Detail':>6}")
    print(hdr)
    print('-' * 110)
    for i, r in enumerate(rows, 1):
        nan_s = 'Y' if r['nan'] else ''
        hist_s = 'Y' if r['hist'] else ''
        det_s = 'Y' if r['detail'] else ''
        print(f"{i:>3}  {r['name']:<36} {r['best_acc']:>7.2f}% {r['final_acc']:>7.2f}% "
              f"{r['epochs']:>6} {r['conn_sp']:>7.4f} {r['filt_sp']:>7.4f} "
              f"{nan_s:>4} {hist_s:>4} {det_s:>6}")
    print(f"{'='*110}\n")


# ──────────────────────────────────────────────
#  命令: compare
# ──────────────────────────────────────────────

def cmd_compare(exp_names: List[str], search_roots: List[str], output_dir: Optional[str]):
    """多实验横向对比"""
    exps = []
    for n in exp_names:
        d = resolve_experiment(n, search_roots)
        if d is None:
            print(f"  [WARN] 跳过 {n}: 找不到实验目录")
            continue
        exps.append(load_experiment(d))

    if len(exps) < 2:
        print("至少需要 2 个实验来进行对比")
        return

    _print_compare_table(exps)

    if output_dir:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        _plot_compare_curves(exps, out)
        _plot_compare_bar(exps, out)
        _save_compare_json(exps, out)
        print(f"\n  对比结果已保存到: {out}")


def _print_compare_table(exps: List[Dict]):
    """控制台输出对比表"""
    names = [e.get('summary', {}).get('experiment_name', e['dir_name'])[:24] for e in exps]
    cw = max(16, max(len(n) for n in names) + 2)

    print(f"\n{'='*(14 + cw * len(names))}")
    print("  实验对比")
    print(f"{'='*(14 + cw * len(names))}")
    print(f"{'指标':<14}" + "".join(f"{n:>{cw}}" for n in names))
    print('-' * (14 + cw * len(names)))

    metrics = [
        ('最佳准确率(%)', 'best_val_acc', '.2f'),
        ('最终准确率(%)', 'final_val_acc', '.2f'),
        ('最佳Epoch', 'best_epoch', 'd'),
        ('实际Epoch数', 'actual_epochs', 'd'),
        ('连接稀疏度', 'final_connection_sparsity', '.4f'),
        ('Filter稀疏度', 'final_filter_sparsity', '.4f'),
        ('被动死亡数', 'total_passive_deaths', 'd'),
        ('学习率', 'learning_rate', '.5f'),
        ('NaN终止', 'nan_terminated', ''),
        ('进化提前停止', 'evolution_stopped_early', ''),
    ]

    for label, key, fmt in metrics:
        row = f"{label:<14}"
        for e in exps:
            v = e.get('summary', {}).get(key)
            if v is None:
                formatted = '-'
            elif isinstance(v, bool):
                formatted = '是' if v else '否'
            elif fmt:
                try:
                    formatted = f"{v:{fmt}}"
                except Exception:
                    formatted = str(v)
            else:
                formatted = str(v)
            row += f"{formatted:>{cw}}"
        print(row)

    # 逐类精度（如果存在）
    first_pca = None
    for e in exps:
        pca = e.get('summary', {}).get('final_per_class_acc')
        if pca:
            first_pca = pca
            break
    if first_pca:
        print('-' * (14 + cw * len(names)))
        for cls in first_pca.keys():
            row = f"{cls:<14}"
            for e in exps:
                pca = e.get('summary', {}).get('final_per_class_acc', {})
                v = pca.get(cls)
                row += f"{f'{v:.2f}%' if v is not None else '-':>{cw}}"
            print(row)

    print(f"{'='*(14 + cw * len(names))}\n")


def _plot_compare_curves(exps: List[Dict], out: Path):
    """多实验训练曲线对比图"""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print("  [WARN] 需要 matplotlib 生成图表")
        return

    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

    histories = {}
    for e in exps:
        h = e.get('history', {}).get('history')
        name = e.get('summary', {}).get('experiment_name', e['dir_name'])[:20]
        if h:
            histories[name] = h

    if not histories:
        print("  [WARN] 无训练历史数据，跳过曲线图")
        return

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))

    panels = [
        (axes[0, 0], 'val_acc', 'Validation Accuracy (%)', True),
        (axes[0, 1], 'val_loss', 'Validation Loss', False),
        (axes[1, 0], 'train_loss', 'Training Loss', False),
        (axes[1, 1], 'connection_sparsity', 'Connection Sparsity', False),
    ]

    for ax, key, ylabel, mark_best in panels:
        for name, hist in histories.items():
            epochs = [r['epoch'] for r in hist]
            vals = [r.get(key, 0) for r in hist]
            ax.plot(epochs, vals, label=name, linewidth=1.5)
            if mark_best:
                best_i = max(range(len(vals)), key=lambda i: vals[i])
                ax.annotate(f'{vals[best_i]:.1f}%',
                            xy=(epochs[best_i], vals[best_i]),
                            fontsize=8, ha='center', va='bottom')
        ax.set_xlabel('Epoch')
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    plt.suptitle('Experiment Comparison', fontsize=14)
    plt.tight_layout()
    plt.savefig(out / 'compare_curves.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [OK] {out / 'compare_curves.png'}")


def _plot_compare_bar(exps: List[Dict], out: Path):
    """最佳准确率柱状图"""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return

    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

    names = [e.get('summary', {}).get('experiment_name', e['dir_name'])[:20] for e in exps]
    best_accs = [e.get('summary', {}).get('best_val_acc', 0) for e in exps]
    final_accs = [e.get('summary', {}).get('final_val_acc', 0) for e in exps]

    import numpy as np
    x = np.arange(len(names))
    w = 0.35

    fig, ax = plt.subplots(figsize=(max(8, len(names) * 1.5), 6))
    b1 = ax.bar(x - w / 2, best_accs, w, label='Best Val Acc', color='steelblue', alpha=0.85)
    b2 = ax.bar(x + w / 2, final_accs, w, label='Final Val Acc', color='coral', alpha=0.85)

    for bar, val in zip(b1, best_accs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                f'{val:.1f}%', ha='center', va='bottom', fontsize=8)
    for bar, val in zip(b2, final_accs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                f'{val:.1f}%', ha='center', va='bottom', fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=30, ha='right', fontsize=8)
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Best vs Final Validation Accuracy')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(out / 'compare_bar.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [OK] {out / 'compare_bar.png'}")


def _save_compare_json(exps: List[Dict], out: Path):
    """保存对比数据 JSON（便于 AI 分析）"""
    rows = []
    for e in exps:
        s = e.get('summary', {})
        rows.append({
            'experiment_name': s.get('experiment_name', e['dir_name']),
            'best_val_acc': s.get('best_val_acc'),
            'final_val_acc': s.get('final_val_acc'),
            'best_epoch': s.get('best_epoch'),
            'actual_epochs': s.get('actual_epochs'),
            'final_connection_sparsity': s.get('final_connection_sparsity'),
            'final_filter_sparsity': s.get('final_filter_sparsity'),
            'total_passive_deaths': s.get('total_passive_deaths'),
            'nan_terminated': s.get('nan_terminated'),
            'evolution_stopped_early': s.get('evolution_stopped_early'),
            'final_per_class_acc': s.get('final_per_class_acc'),
            'learning_rate': s.get('learning_rate'),
            'target_filter_ratio': s.get('target_filter_ratio'),
            'connection_prune_ratio': s.get('connection_prune_ratio'),
            'training_time_seconds': s.get('training_time_seconds'),
            'path': e.get('path'),
        })
    with open(out / 'compare_data.json', 'w', encoding='utf-8') as f:
        json.dump({'_meta': {'generated_at': datetime.now().isoformat(), 'version': '3.0'},
                   'experiments': rows}, f, ensure_ascii=False, indent=2)
    print(f"  [OK] {out / 'compare_data.json'}")


# ──────────────────────────────────────────────
#  命令: report
# ──────────────────────────────────────────────

def cmd_report(exp_name: str, search_roots: List[str], output_path: Optional[str]):
    """单实验详细报告"""
    d = resolve_experiment(exp_name, search_roots)
    if d is None:
        print(f"找不到实验: {exp_name}")
        return

    exp = load_experiment(d)
    s = exp.get('summary', {})
    det = exp.get('detail', {})
    hist_data = exp.get('history', {})

    lines = []
    lines.append("=" * 70)
    lines.append(f"  实验报告: {s.get('experiment_name', exp_name)}")
    lines.append("=" * 70)

    lines.append("\n## 训练结果")
    lines.append(f"  最佳验证准确率:  {s.get('best_val_acc', 0):.2f}% (Epoch {s.get('best_epoch', '?')})")
    lines.append(f"  最终验证准确率:  {s.get('final_val_acc', 0):.2f}%")
    lines.append(f"  最终验证Loss:    {s.get('final_val_loss', '?')}")
    lines.append(f"  实际训练轮数:    {s.get('actual_epochs', '?')} / {s.get('total_epochs', '?')}")
    lines.append(f"  NaN终止:         {'是' if s.get('nan_terminated') else '否'}")
    lines.append(f"  进化提前停止:    {'是' if s.get('evolution_stopped_early') else '否'}")
    lines.append(f"  训练时长:        {s.get('training_time_seconds', 0):.0f} 秒")

    lines.append("\n## 稀疏度与进化")
    lines.append(f"  最终连接稀疏度:  {s.get('final_connection_sparsity', 0):.4f}")
    lines.append(f"  最终Filter稀疏度: {s.get('final_filter_sparsity', 0):.4f}")
    lines.append(f"  被动死亡总数:    {s.get('total_passive_deaths', 0)}")

    lines.append("\n## 超参数")
    lines.append(f"  学习率:          {s.get('learning_rate', '?')}")
    lines.append(f"  连接剪枝率:      {s.get('connection_prune_ratio', '?')}")
    lines.append(f"  目标Filter比例:  {s.get('target_filter_ratio', '?')}")
    lines.append(f"  剪枝强度:        {s.get('target_prune_intensity', '?')}")

    pca = s.get('final_per_class_acc')
    if pca:
        lines.append("\n## 逐类准确率")
        for cls, acc in pca.items():
            lines.append(f"  {cls:<20} {acc:.2f}%")

    cm = det.get('confusion_matrix')
    cn = det.get('class_names', [])
    if cm and cn:
        lines.append("\n## 混淆矩阵")
        lines.append(f"  {'':>15}" + "".join(f"{c:>12}" for c in cn))
        for i, row in enumerate(cm):
            lines.append(f"  {cn[i] if i < len(cn) else '?':>15}" +
                          "".join(f"{v:>12}" for v in row))

    arch = det.get('architecture_snapshot')
    if arch:
        lines.append("\n## 架构快照（含稀疏度的层）")
        for layer in arch:
            sp = layer.get('sparsity')
            if sp is not None and sp > 0:
                lines.append(f"  {layer['name']:<40} out_ch={layer['out_channels']:<5} "
                              f"sparsity={sp:.4f}")

    hist = hist_data.get('history', [])
    if hist:
        lines.append(f"\n## 训练历史概要 ({len(hist)} epochs)")
        peak_epoch = max(hist, key=lambda r: r.get('val_acc', 0))
        lines.append(f"  峰值 Epoch {peak_epoch['epoch']}: val_acc={peak_epoch['val_acc']:.2f}%")
        last = hist[-1]
        lines.append(f"  末尾 Epoch {last['epoch']}: val_acc={last['val_acc']:.2f}% "
                      f"conn_sp={last.get('connection_sparsity', 0):.4f}")

    lines.append("\n" + "=" * 70)

    report_text = "\n".join(lines)
    print(report_text)

    if output_path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, 'w', encoding='utf-8') as f:
            f.write(report_text)
        print(f"\n  报告已保存到: {out}")


# ──────────────────────────────────────────────
#  命令: curves
# ──────────────────────────────────────────────

def cmd_curves(exp_names: List[str], search_roots: List[str], output_dir: str):
    """训练曲线可视化"""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print("需要 matplotlib 才能生成图表")
        return

    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    for name in exp_names:
        d = resolve_experiment(name, search_roots)
        if d is None:
            print(f"  [WARN] 跳过 {name}: 找不到")
            continue
        exp = load_experiment(d)
        hist = exp.get('history', {}).get('history', [])
        if not hist:
            print(f"  [WARN] {name}: 无 training_history.json")
            continue

        exp_name = exp.get('summary', {}).get('experiment_name', name)
        _plot_single_curves(hist, exp_name, exp.get('history', {}).get('class_names', []), out)


def _plot_single_curves(hist: List[Dict], exp_name: str,
                        class_names: List[str], out: Path):
    """为单个实验生成完整训练曲线"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    epochs = [r['epoch'] for r in hist]
    safe_name = exp_name.replace('/', '_').replace('\\', '_')[:40]

    fig, axes = plt.subplots(2, 3, figsize=(20, 10))

    # 1. Loss
    ax = axes[0, 0]
    ax.plot(epochs, [r['train_loss'] for r in hist], label='Train', linewidth=1.2)
    ax.plot(epochs, [r['val_loss'] for r in hist], label='Val', linewidth=1.2)
    ax.set_title('Loss')
    ax.set_xlabel('Epoch')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 2. Accuracy
    ax = axes[0, 1]
    ax.plot(epochs, [r['train_acc'] for r in hist], label='Train', linewidth=1.2)
    ax.plot(epochs, [r['val_acc'] for r in hist], label='Val', linewidth=1.2)
    best_r = max(hist, key=lambda r: r.get('val_acc', 0))
    ax.axhline(y=best_r['val_acc'], color='r', linestyle='--', alpha=0.4, label=f"Best={best_r['val_acc']:.1f}%")
    ax.set_title('Accuracy (%)')
    ax.set_xlabel('Epoch')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 3. Sparsity
    ax = axes[0, 2]
    conn_sp = [r.get('connection_sparsity', 0) for r in hist]
    filt_sp = [r.get('filter_sparsity', 0) for r in hist]
    ax.plot(epochs, conn_sp, label='Connection', linewidth=1.2)
    ax.plot(epochs, filt_sp, label='Filter', linewidth=1.2)
    ax.set_title('Sparsity')
    ax.set_xlabel('Epoch')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 4. Learning Rate
    ax = axes[1, 0]
    ax.plot(epochs, [r.get('lr', 0) for r in hist], linewidth=1.2, color='green')
    ax.set_title('Learning Rate')
    ax.set_xlabel('Epoch')
    ax.grid(True, alpha=0.3)

    # 5. Passive Deaths per Epoch
    ax = axes[1, 1]
    deaths = [r.get('passive_deaths', 0) for r in hist]
    ax.bar(epochs, deaths, alpha=0.7, color='salmon')
    ax.set_title('Passive Deaths / Epoch')
    ax.set_xlabel('Epoch')
    ax.grid(True, alpha=0.3)

    # 6. Per-class Accuracy
    ax = axes[1, 2]
    if hist[0].get('per_class_acc') and class_names:
        for cls in class_names:
            vals = [r.get('per_class_acc', {}).get(cls, 0) for r in hist]
            ax.plot(epochs, vals, label=cls, linewidth=1.2)
        ax.set_title('Per-Class Val Accuracy (%)')
        ax.set_xlabel('Epoch')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    else:
        ax.text(0.5, 0.5, 'No per-class data', ha='center', va='center', transform=ax.transAxes)
        ax.set_title('Per-Class Val Accuracy')

    plt.suptitle(f'Training Curves: {exp_name}', fontsize=14)
    plt.tight_layout()
    fname = out / f'curves_{safe_name}.png'
    plt.savefig(fname, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [OK] {fname}")


# ──────────────────────────────────────────────
#  命令: confusion
# ──────────────────────────────────────────────

def cmd_confusion(exp_names: List[str], search_roots: List[str], output_dir: str):
    """混淆矩阵可视化"""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("需要 matplotlib + numpy 才能生成图表")
        return

    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    for name in exp_names:
        d = resolve_experiment(name, search_roots)
        if d is None:
            print(f"  [WARN] 跳过 {name}: 找不到")
            continue
        exp = load_experiment(d)
        det = exp.get('detail', {})
        cm = det.get('confusion_matrix')
        cn = det.get('class_names', [])
        if not cm or not cn:
            print(f"  [WARN] {name}: 无 final_detail.json 或无混淆矩阵")
            continue

        exp_name = exp.get('summary', {}).get('experiment_name', name)
        safe_name = exp_name.replace('/', '_').replace('\\', '_')[:40]

        cm_arr = np.array(cm)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        # 绝对数量
        im1 = ax1.imshow(cm_arr, interpolation='nearest', cmap='Blues')
        ax1.set_title('Confusion Matrix (counts)')
        ax1.set_xticks(range(len(cn)))
        ax1.set_yticks(range(len(cn)))
        ax1.set_xticklabels(cn, rotation=45, ha='right')
        ax1.set_yticklabels(cn)
        ax1.set_xlabel('Predicted')
        ax1.set_ylabel('True')
        fig.colorbar(im1, ax=ax1, fraction=0.046)
        for i in range(len(cn)):
            for j in range(len(cn)):
                ax1.text(j, i, str(cm_arr[i, j]), ha='center', va='center',
                         color='white' if cm_arr[i, j] > cm_arr.max() / 2 else 'black')

        # 归一化
        row_sums = cm_arr.sum(axis=1, keepdims=True)
        cm_norm = np.divide(cm_arr, row_sums, where=row_sums != 0, out=np.zeros_like(cm_arr, dtype=float))
        im2 = ax2.imshow(cm_norm, interpolation='nearest', cmap='Blues', vmin=0, vmax=1)
        ax2.set_title('Confusion Matrix (normalized)')
        ax2.set_xticks(range(len(cn)))
        ax2.set_yticks(range(len(cn)))
        ax2.set_xticklabels(cn, rotation=45, ha='right')
        ax2.set_yticklabels(cn)
        ax2.set_xlabel('Predicted')
        ax2.set_ylabel('True')
        fig.colorbar(im2, ax=ax2, fraction=0.046)
        for i in range(len(cn)):
            for j in range(len(cn)):
                ax2.text(j, i, f'{cm_norm[i, j]:.2f}', ha='center', va='center',
                         color='white' if cm_norm[i, j] > 0.5 else 'black')

        plt.suptitle(f'Confusion Matrix: {exp_name}', fontsize=13)
        plt.tight_layout()
        fname = out / f'confusion_{safe_name}.png'
        plt.savefig(fname, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  [OK] {fname}")


# ──────────────────────────────────────────────
#  命令: hpo
# ──────────────────────────────────────────────

def cmd_hpo(hpo_dir: str, output_dir: Optional[str]):
    """HPO 调优结果分析"""
    hpo_path = Path(hpo_dir)
    if not hpo_path.exists():
        print(f"HPO 目录不存在: {hpo_dir}")
        return

    # 读取 hpo_summary.json
    summary_path = hpo_path / 'hpo_summary.json'
    if summary_path.exists():
        with open(summary_path, 'r', encoding='utf-8') as f:
            hpo_summary = json.load(f)
        print(f"\n  HPO Summary 已存在: {summary_path}")
        print(f"  Best Acc: {hpo_summary.get('best_result', {}).get('val_acc', '?')}")
        print(f"  Trials: {hpo_summary.get('study_info', {}).get('n_trials', '?')}")

    # 收集所有 trial 目录
    trials = []
    for td in sorted(hpo_path.iterdir()):
        if td.is_dir() and (td / 'summary.json').exists():
            exp = load_experiment(td)
            trials.append(exp)

    if not trials:
        print(f"  在 {hpo_dir} 中未找到 trial 数据")
        return

    print(f"\n{'='*100}")
    print(f"  HPO Trial 分析 ({len(trials)} trials)")
    print(f"{'='*100}")
    print(f"{'#':>3} {'Trial名称':<30} {'BestAcc':>8} {'FinalAcc':>8} "
          f"{'ConnSp':>7} {'FiltSp':>7} {'NaN':>4} {'有历史':>6}")
    print('-' * 100)

    accs = []
    for i, t in enumerate(trials, 1):
        s = t.get('summary', {})
        ba = s.get('best_val_acc', 0)
        accs.append(ba)
        has_h = 'Y' if t.get('history') else ''
        nan_s = 'Y' if s.get('nan_terminated') else ''
        print(f"{i:>3} {s.get('experiment_name', t['dir_name']):<30} {ba:>7.2f}% "
              f"{s.get('final_val_acc', 0):>7.2f}% {s.get('final_connection_sparsity', 0):>7.4f} "
              f"{s.get('final_filter_sparsity', 0):>7.4f} {nan_s:>4} {has_h:>6}")

    if accs:
        import statistics
        print(f"\n  统计: mean={statistics.mean(accs):.2f}%, "
              f"max={max(accs):.2f}%, min={min(accs):.2f}%, "
              f"std={statistics.stdev(accs):.2f}%" if len(accs) > 1 else "")
    print(f"{'='*100}\n")

    if output_dir:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        # 对所有 trial 进行曲线绘制
        histories = {}
        for t in trials:
            h = t.get('history', {}).get('history')
            name = t.get('summary', {}).get('experiment_name', t['dir_name'])[:20]
            if h:
                histories[name] = h

        if histories:
            _plot_hpo_overview(trials, histories, out)


def _plot_hpo_overview(trials: List[Dict], histories: Dict, out: Path):
    """HPO 综合图"""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        return

    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

    fig, axes = plt.subplots(1, 3, figsize=(20, 6))

    # 1. 所有 trial 的 val_acc 曲线叠加
    ax = axes[0]
    for name, hist in histories.items():
        epochs = [r['epoch'] for r in hist]
        vals = [r.get('val_acc', 0) for r in hist]
        ax.plot(epochs, vals, linewidth=0.8, alpha=0.6)
    ax.set_title(f'All Trials Val Accuracy ({len(histories)} trials)')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Val Acc (%)')
    ax.grid(True, alpha=0.3)

    # 2. 排序后的 best_acc 柱状图
    accs = sorted(
        [(t.get('summary', {}).get('experiment_name', t['dir_name'])[:15],
          t.get('summary', {}).get('best_val_acc', 0)) for t in trials],
        key=lambda x: x[1], reverse=True)
    names = [a[0] for a in accs]
    vals = [a[1] for a in accs]
    ax = axes[1]
    colors = ['steelblue' if v > 80 else 'coral' if v < 50 else 'gold' for v in vals]
    ax.barh(range(len(names)), vals, color=colors, alpha=0.8)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=7)
    ax.set_xlabel('Best Val Acc (%)')
    ax.set_title('Trial Ranking')
    ax.invert_yaxis()
    ax.grid(axis='x', alpha=0.3)

    # 3. 超参数相关性（lr vs best_acc）
    ax = axes[2]
    lrs = [t.get('summary', {}).get('learning_rate', 0) for t in trials]
    baccs = [t.get('summary', {}).get('best_val_acc', 0) for t in trials]
    ax.scatter(lrs, baccs, alpha=0.7, s=40, color='teal')
    ax.set_xlabel('Learning Rate')
    ax.set_ylabel('Best Val Acc (%)')
    ax.set_title('LR vs Accuracy')
    ax.grid(True, alpha=0.3)

    plt.suptitle('HPO Overview', fontsize=14)
    plt.tight_layout()
    fname = out / 'hpo_overview.png'
    plt.savefig(fname, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [OK] {fname}")


# ──────────────────────────────────────────────
#  命令: full
# ──────────────────────────────────────────────

def cmd_full(search_roots: List[str], output_dir: str):
    """全量分析"""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 60)
    print("  全量实验分析")
    print("=" * 60)

    # 1. 列表
    cmd_list(search_roots)

    # 2. 收集所有实验（优先缓存）
    cached = _load_cached_experiments(include_dirty=False)
    if cached:
        print(f"[INFO] 使用缓存中的 {len(cached)} 条实验摘要")
        all_exps = cached
    else:
        dirs = _find_experiment_dirs(*search_roots)
        if not dirs:
            print("  无实验数据")
            return
        all_exps = []
        for d in dirs:
            exp = load_experiment(d)
            exp['path'] = str(d)
            exp['dir_name'] = d.name
            all_exps.append(exp)

    # 3. 全局对比（如果 > 1）
    if len(all_exps) >= 2:
        print("\n--- 全局对比 ---")
        compare_subset = _select_top_experiments(all_exps, COMPARE_DISPLAY_LIMIT)
        if len(all_exps) > COMPARE_DISPLAY_LIMIT:
            print(f"[INFO] 仅展示前 {COMPARE_DISPLAY_LIMIT} 个实验的对比（按 best_val_acc 排名）")
        _print_compare_table(compare_subset)

        # 曲线/柱状图使用已经加载的子集，如果没有历史则尝试按需加载
        curve_ready = []
        for exp in compare_subset:
            if exp.get('history', {}).get('history'):
                curve_ready.append(exp)
            elif exp.get('path'):
                loaded = load_experiment(Path(exp['path']))
                loaded['path'] = exp.get('path')
                loaded['dir_name'] = exp.get('dir_name', Path(exp['path']).name)
                curve_ready.append(loaded)

        if len(curve_ready) >= 2:
            _plot_compare_curves(curve_ready, out)
        else:
            print("  [WARN] 对比曲线需要至少 2 个包含训练历史的实验")

        _plot_compare_bar(compare_subset, out)
        _save_compare_json(compare_subset, out)

    # 4. 每个实验的 curves + confusion
    plot_targets = _select_top_experiments(all_exps, PLOT_LIMIT)
    if len(all_exps) > PLOT_LIMIT:
        print(f"\n[INFO] 仅为 top {PLOT_LIMIT} 个实验生成详细曲线/混淆矩阵")
    for stub in plot_targets:
        exp = stub
        if not exp.get('history', {}).get('history') or not exp.get('detail'):
            if exp.get('path'):
                exp = load_experiment(Path(exp['path']))
                exp['path'] = stub.get('path')
                exp['dir_name'] = stub.get('dir_name', Path(stub.get('path', '')).name)
        hist = exp.get('history', {}).get('history', [])
        name = exp.get('summary', {}).get('experiment_name', exp.get('dir_name', 'unknown'))
        cn = exp.get('history', {}).get('class_names', [])
        if hist:
            print(f"\n--- 训练曲线: {name} ---")
            _plot_single_curves(hist, name, cn, out)

        det = exp.get('detail', {})
        cm = det.get('confusion_matrix')
        if cm and det.get('class_names'):
            print(f"\n--- 混淆矩阵: {name} ---")
            # 直接绘制而非递归调用 cmd_confusion
            cmd_confusion([exp['path']], search_roots, str(out))

    # 5. 保存完整的机器可读数据
    full_data = {
        '_meta': {
            'generated_at': datetime.now().isoformat(),
            'version': '3.0',
            'search_roots': search_roots,
            'total_experiments': len(all_exps),
        },
        'experiments': [],
    }
    for exp in all_exps:
        entry = {
            'summary': exp.get('summary', {}),
            'has_history': bool(exp.get('history', {}).get('history')),
            'has_detail': bool(exp.get('detail')),
            'history_epochs': len(exp.get('history', {}).get('history', [])),
        }
        full_data['experiments'].append(entry)

    with open(out / 'full_analysis.json', 'w', encoding='utf-8') as f:
        json.dump(full_data, f, ensure_ascii=False, indent=2)
    print(f"\n  [OK] {out / 'full_analysis.json'}")
    print(f"\n  全量分析完成，结果保存到: {out}\n")


# ──────────────────────────────────────────────
#  CLI
# ──────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='LNN 实验数据分析工具 v3.0',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python src/tools/analyze_experiments.py ingest
  python src/tools/analyze_experiments.py list
  python src/tools/analyze_experiments.py compare exp1 exp2 -o ./analysis
  python src/tools/analyze_experiments.py report exp_name
  python src/tools/analyze_experiments.py curves exp1 exp2 -o ./analysis
  python src/tools/analyze_experiments.py confusion exp1 -o ./analysis
  python src/tools/analyze_experiments.py hpo --hpo-dir experiments_archive/hpo_xxx -o ./analysis
  python src/tools/analyze_experiments.py full -o ./analysis
        """)

    parser.add_argument('command',
                        choices=['ingest', 'list', 'compare', 'report', 'curves', 'confusion', 'hpo', 'full'],
                        help='分析命令')
    parser.add_argument('experiments', nargs='*', default=[], help='实验名称或路径')
    parser.add_argument('-d', '--experiments-dir', type=str, default='./experiments',
                        help='实验目录（默认 ./experiments）')
    parser.add_argument('-a', '--archive-dir', type=str, default='./experiments_archive',
                        help='归档目录（默认 ./experiments_archive）')
    parser.add_argument('-x', '--extra-roots', nargs='*', default=[],
                        help='额外扫描的目录（可传服务器同步目录，支持多个路径）')
    parser.add_argument('--no-auto-server-roots', action='store_true',
                        help='禁用对 `服务器训练实验数据/` 的自动扫描')
    parser.add_argument('-o', '--output', type=str, default=None, help='输出目录')
    parser.add_argument('--hpo-dir', type=str, default=None, help='HPO 结果目录（hpo 命令使用）')

    args = parser.parse_args()
    auto_roots = [] if args.no_auto_server_roots else _detect_server_roots()
    roots = _normalize_roots([args.experiments_dir, args.archive_dir, *auto_roots, *args.extra_roots])

    if auto_roots and not args.no_auto_server_roots:
        print(f"[INFO] 自动包含服务器目录: {', '.join(auto_roots)}")

    if not roots:
        print("未提供任何实验目录，请使用 --experiments-dir/--archive-dir/--extra-roots 指定路径")
        return

    if args.command == 'ingest':
        cmd_ingest(roots)

    elif args.command == 'list':
        cmd_list(roots)

    elif args.command == 'compare':
        if len(args.experiments) < 2:
            print("compare 命令至少需要 2 个实验名称")
            return
        cmd_compare(args.experiments, roots, args.output)

    elif args.command == 'report':
        if not args.experiments:
            print("report 命令需要指定实验名称")
            return
        cmd_report(args.experiments[0], roots, args.output)

    elif args.command == 'curves':
        if not args.experiments:
            print("curves 命令需要指定实验名称")
            return
        if not args.output:
            args.output = './analysis_output'
        cmd_curves(args.experiments, roots, args.output)

    elif args.command == 'confusion':
        if not args.experiments:
            print("confusion 命令需要指定实验名称")
            return
        if not args.output:
            args.output = './analysis_output'
        cmd_confusion(args.experiments, roots, args.output)

    elif args.command == 'hpo':
        hpo_dir = args.hpo_dir
        if not hpo_dir:
            if args.experiments:
                hpo_dir = args.experiments[0]
            else:
                print("hpo 命令需要 --hpo-dir 或指定路径")
                return
        cmd_hpo(hpo_dir, args.output)

    elif args.command == 'full':
        if not args.output:
            args.output = './analysis_output'
        cmd_full(roots, args.output)


if __name__ == '__main__':
    main()
