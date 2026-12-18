"""Experiment mining utilities for thesis artifacts.

Provides:
  * comparison: export表5-2所需的核心指标.
  * sparsity-plot: 绘制图5-4 (稀疏度 vs 准确率).
  * collapsed-list: 追踪 best-final 精度坍塌的实验.
  * summary: 输出策略级均值/中位数.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# 设置 matplotlib 正常显示中文和负号
plt.rcParams['font.family'] = ['Microsoft YaHei']
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC', 'WenQuanYi Zen Hei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


FAMILY_KEYS = {
    "connection": "hpo_connection",
    "neuron": "hpo_neuron",
    "unified": "hpo_unified",
}

FAMILY_ORDER = ["connection", "neuron", "unified"]
FAMILY_LABELS = {
    "connection": "连接级进化",
    "neuron": "神经元级进化",
    "unified": "统一级进化",
}


def load_records(analysis_file: Path) -> pd.DataFrame:
    with analysis_file.open(encoding="utf-8") as f:
        data = json.load(f)["experiments"]
    rows = []
    for exp in data:
        summary = exp.get("summary") or {}
        save_dir = (summary.get("save_dir") or "").lower()
        family = _family_of(save_dir)
        if family is None:
            continue
        rows.append(
            {
                "family": family,
                "final_acc": summary.get("final_val_acc"),
                "best_acc": summary.get("best_val_acc"),
                "conn_sparsity": summary.get("final_connection_sparsity"),
                "filt_sparsity": summary.get("final_filter_sparsity"),
                "training_time": summary.get("training_time_seconds"),
                "path": summary.get("save_dir"),
                "per_class": summary.get("final_per_class_acc"),
                "final_params": summary.get("final_params"),
                "initial_params": summary.get("initial_params"),
                "compression_ratio": summary.get("compression_ratio"),
                "reduction_pct": summary.get("parameter_reduction_pct"),
            }
        )
    df = pd.DataFrame(rows)
    for column in ("final_acc", "best_acc", "conn_sparsity", "filt_sparsity", "training_time", "final_params", "initial_params", "compression_ratio", "reduction_pct"):
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")
    return df.dropna(subset=["final_acc", "conn_sparsity"])


def _family_of(path: str) -> Optional[str]:
    for name, key in FAMILY_KEYS.items():
        if key in path:
            return name
    return None


def _label_family(family: str) -> str:
    return FAMILY_LABELS.get(family, family)


def _stable_records(df: pd.DataFrame, collapse_gap: float = 5.0) -> pd.DataFrame:
    cleaned = df.copy()
    cleaned = cleaned.replace([np.inf, -np.inf], np.nan)
    cleaned = cleaned.dropna(subset=["family", "final_acc", "conn_sparsity"])
    cleaned["collapsed"] = (cleaned["best_acc"] - cleaned["final_acc"]).fillna(0) >= collapse_gap
    cleaned = cleaned[~cleaned["collapsed"]].copy()

    keep_mask = pd.Series(True, index=cleaned.index)
    for family, group in cleaned.groupby("family"):
        if group.empty:
            continue
        for column in ("final_acc", "conn_sparsity", "training_time"):
            series = group[column].dropna()
            if len(series) < 4:
                continue
            q1 = series.quantile(0.25)
            q3 = series.quantile(0.75)
            iqr = q3 - q1
            if not math.isfinite(iqr) or iqr == 0:
                continue
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            keep_mask.loc[group.index] &= group[column].isna() | group[column].between(lower, upper)

    cleaned = cleaned[keep_mask].copy()
    cleaned["family_label"] = cleaned["family"].map(_label_family)
    return cleaned


def _family_statistics(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for family, group in df.groupby("family"):
        rows.append(
            {
                "family": family,
                "family_label": _label_family(family),
                "count": len(group),
                "mean_acc": group["final_acc"].mean(),
                "std_acc": group["final_acc"].std(ddof=0) if len(group) > 1 else 0.0,
                "mean_conn": group["conn_sparsity"].mean(),
                "std_conn": group["conn_sparsity"].std(ddof=0) if len(group) > 1 else 0.0,
                "mean_time": group["training_time"].mean(),
                "std_time": group["training_time"].std(ddof=0) if len(group) > 1 else 0.0,
                "mean_params": group["final_params"].mean(),
                "std_params": group["final_params"].std(ddof=0) if len(group) > 1 else 0.0,
            }
        )
    stats = pd.DataFrame(rows)
    if stats.empty:
        return stats
    stats["family"] = pd.Categorical(stats["family"], categories=FAMILY_ORDER, ordered=True)
    return stats.sort_values("family").reset_index(drop=True)


def best_per_strategy(df: pd.DataFrame) -> pd.DataFrame:
    idx = df.groupby("family")["final_acc"].idxmax()
    return df.loc[idx].reset_index(drop=True)


def export_comparison(df: pd.DataFrame, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = ["策略", "最终准确率", "连接稀疏度", "Filter稀疏度", "训练时间(秒)", "实验路径"]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for _, row in df.iterrows():
            writer.writerow([
                _label_family(row["family"]),
                row["final_acc"],
                row["conn_sparsity"],
                row["filt_sparsity"],
                row["training_time"],
                row["path"],
            ])


def plot_sparsity(df: pd.DataFrame, out_path: Path, collapse_gap: float = 5.0) -> None:
    df = _stable_records(df, collapse_gap=collapse_gap)
    if df.empty:
        raise ValueError("No stable experiment records remain after cleaning.")
    stats = _family_statistics(df)
    sns.set_style("whitegrid")
    plt.figure(figsize=(7, 5))
    palette = {"connection": "#1f77b4", "neuron": "#ff7f0e", "unified": "#2ca02c"}
    sns.scatterplot(
        data=df,
        x="conn_sparsity",
        y="final_acc",
        hue="family",
        palette=palette,
        s=42,
        alpha=0.28,
        edgecolor="none",
        legend=False,
    )
    ax = plt.gca()
    for _, row in stats.iterrows():
        family = row["family"]
        color = palette.get(str(family), "#333333")
        ax.errorbar(
            row["mean_conn"],
            row["mean_acc"],
            xerr=row["std_conn"],
            yerr=row["std_acc"],
            fmt="o",
            color=color,
            ecolor=color,
            elinewidth=1.2,
            capsize=4,
            markersize=9,
            markeredgecolor="black",
            markeredgewidth=0.5,
            label=f"{row['family_label']}（n={int(row['count'])}）",
        )
    corr = df["conn_sparsity"].corr(df["final_acc"])
    plt.text(0.02, 0.02, f"皮尔逊相关系数 r = {corr:.2f}\n已过滤坍塌实验与 IQR 异常值", transform=ax.transAxes)
    plt.xlabel("最终连接稀疏度")
    plt.ylabel("验证准确率 (%)")
    plt.title("图5-4 稳健稀疏度-准确率权衡")
    plt.legend(frameon=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=320, bbox_inches="tight")
    plt.close()


def plot_accuracy_distribution(df: pd.DataFrame, out_path: Path, collapse_gap: float = 5.0) -> None:
    cleaned = _stable_records(df, collapse_gap=collapse_gap)
    if cleaned.empty:
        raise ValueError("No stable experiment records remain after cleaning.")
    sns.set_style("whitegrid")
    plt.figure(figsize=(7.2, 5.2))
    order = [family for family in FAMILY_ORDER if family in cleaned["family"].unique()]
    palette = {"connection": "#1f77b4", "neuron": "#ff7f0e", "unified": "#2ca02c"}
    ax = sns.violinplot(
        data=cleaned,
        x="family",
        y="final_acc",
        hue="family",
        order=order,
        inner=None,
        cut=0,
        palette=palette,
        alpha=0.22,
    )
    sns.boxplot(
        data=cleaned,
        x="family",
        y="final_acc",
        order=order,
        width=0.22,
        showcaps=True,
        boxprops={"facecolor": "white", "alpha": 0.75},
        whiskerprops={"linewidth": 1.1},
        medianprops={"color": "#222222", "linewidth": 1.5},
        showfliers=False,
        ax=ax,
    )
    sns.stripplot(
        data=cleaned,
        x="family",
        y="final_acc",
        hue="family",
        order=order,
        palette=palette,
        size=4.5,
        alpha=0.55,
        jitter=0.14,
        ax=ax,
    )
    if ax.legend_ is not None:
        ax.legend_.remove()
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([_label_family(item) for item in order])
    ax.set_xlabel("策略")
    ax.set_ylabel("验证准确率 (%)")
    ax.set_title("图5-6 多次重复实验准确率分布（清洗后）")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=320, bbox_inches="tight")
    plt.close()


def plot_time_accuracy_tradeoff(df: pd.DataFrame, out_path: Path, collapse_gap: float = 5.0) -> None:
    cleaned = _stable_records(df, collapse_gap=collapse_gap)
    if cleaned.empty:
        raise ValueError("No stable experiment records remain after cleaning.")
    stats = _family_statistics(cleaned)
    sns.set_style("whitegrid")
    plt.figure(figsize=(7.4, 5.2))
    palette = {"connection": "#1f77b4", "neuron": "#ff7f0e", "unified": "#2ca02c"}
    ax = plt.gca()
    for _, row in stats.iterrows():
        family = row["family"]
        color = palette.get(str(family), "#333333")
        marker_size = 180
        if pd.notna(row["mean_params"]) and row["mean_params"] > 0:
            marker_size = 80 + 140 * (row["mean_params"] / stats["mean_params"].max())
        ax.scatter(
            row["mean_time"] / 60.0 if pd.notna(row["mean_time"]) else np.nan,
            row["mean_acc"],
            s=marker_size,
            color=color,
            alpha=0.85,
            edgecolors="black",
            linewidths=0.6,
            label=f"{row['family_label']}（n={int(row['count'])}）",
        )
        ax.errorbar(
            row["mean_time"] / 60.0 if pd.notna(row["mean_time"]) else np.nan,
            row["mean_acc"],
            xerr=(row["std_time"] / 60.0) if pd.notna(row["std_time"]) else None,
            yerr=row["std_acc"],
            ecolor=color,
            elinewidth=1.1,
            capsize=4,
            fmt="none",
        )
    ax.set_xlabel("训练时间（分钟）")
    ax.set_ylabel("验证准确率 (%)")
    ax.set_title("图5-7 训练时间-准确率权衡（气泡大小≈最终参数量）")
    ax.legend(frameon=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=320, bbox_inches="tight")
    plt.close()


def export_collapsed(df: pd.DataFrame, out_path: Path, gap: float = 5.0) -> None:
    subset = df[(df["best_acc"] - df["final_acc"]) >= gap]
    subset = subset.sort_values(by="family")
    subset.to_csv(out_path, index=False, encoding="utf-8")


def summarize(df: pd.DataFrame) -> None:
    for family, group in df.groupby("family"):
        acc_mean = group["final_acc"].mean()
        acc_median = group["final_acc"].median()
        time_median = group["training_time"].median()
        print(
            f"{family:10s} | count={len(group):3d} | avg_acc={acc_mean:6.2f} | "
            f"median_acc={acc_median:6.2f} | median_time={time_median:8.1f}s"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Experiment data mining helpers.")
    parser.add_argument(
        "--analysis-file",
        default=Path("analysis_output/full_analysis.json"),
        type=Path,
        help="Path to aggregated analysis JSON",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    comparison = subparsers.add_parser("comparison", help="Export表5-2数据")
    comparison.add_argument("--out", type=Path, default=Path("analysis_output/table5_2.csv"))

    sparsity = subparsers.add_parser("sparsity-plot", help="生成图5-4")
    sparsity.add_argument("--out", type=Path, default=Path("analysis_output/fig5_4_sparsity_vs_accuracy.png"))
    sparsity.add_argument("--collapse-gap", type=float, default=5.0)

    accuracy_dist = subparsers.add_parser("accuracy-distribution", help="生成图5-6")
    accuracy_dist.add_argument("--out", type=Path, default=Path("analysis_output/fig5_6_accuracy_distribution.png"))
    accuracy_dist.add_argument("--collapse-gap", type=float, default=5.0)

    time_tradeoff = subparsers.add_parser("time-accuracy-plot", help="生成图5-7")
    time_tradeoff.add_argument("--out", type=Path, default=Path("analysis_output/fig5_7_time_vs_accuracy.png"))
    time_tradeoff.add_argument("--collapse-gap", type=float, default=5.0)

    collapsed = subparsers.add_parser("collapsed-list", help="导出坍塌实验清单")
    collapsed.add_argument("--out", type=Path, default=Path("analysis_output/collapsed_runs.csv"))
    collapsed.add_argument("--gap", type=float, default=5.0)

    subparsers.add_parser("summary", help="打印策略级统计")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = load_records(args.analysis_file)
    if args.command == "comparison":
        export_comparison(best_per_strategy(df), args.out)
        print(f"[experiment_tools] Saved comparison table to {args.out}")
    elif args.command == "sparsity-plot":
        plot_sparsity(df, args.out, collapse_gap=args.collapse_gap)
        print(f"[experiment_tools] Saved plot to {args.out}")
    elif args.command == "accuracy-distribution":
        plot_accuracy_distribution(df, args.out, collapse_gap=args.collapse_gap)
        print(f"[experiment_tools] Saved plot to {args.out}")
    elif args.command == "time-accuracy-plot":
        plot_time_accuracy_tradeoff(df, args.out, collapse_gap=args.collapse_gap)
        print(f"[experiment_tools] Saved plot to {args.out}")
    elif args.command == "collapsed-list":
        export_collapsed(df, args.out, gap=args.gap)
        print(f"[experiment_tools] Saved collapsed list to {args.out}")
    elif args.command == "summary":
        summarize(df)


if __name__ == "__main__":
    main()
