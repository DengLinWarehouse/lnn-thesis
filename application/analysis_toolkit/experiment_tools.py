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
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# 设置matplotlib正常显示中文和负号
plt.rcParams['font.sans-serif'] = ['SimHei']  # 指定默认字体为黑体
plt.rcParams['axes.unicode_minus'] = False   # 解决保存图像时负号'-'显示为方块的问题


FAMILY_KEYS = {
    "connection": "hpo_connection",
    "neuron": "hpo_neuron",
    "unified": "hpo_unified",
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
            }
        )
    df = pd.DataFrame(rows)
    return df.dropna(subset=["final_acc", "conn_sparsity"])


def _family_of(path: str) -> Optional[str]:
    for name, key in FAMILY_KEYS.items():
        if key in path:
            return name
    return None


def best_per_strategy(df: pd.DataFrame) -> pd.DataFrame:
    idx = df.groupby("family")["final_acc"].idxmax()
    return df.loc[idx].reset_index(drop=True)


def export_comparison(df: pd.DataFrame, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = ["family", "final_acc", "conn_sparsity", "filt_sparsity", "training_time", "path"]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for _, row in df.iterrows():
            writer.writerow([row[h] for h in header])


def plot_sparsity(df: pd.DataFrame, out_path: Path, collapse_gap: float = 5.0) -> None:
    df = df.copy()
    df["collapsed"] = (df["best_acc"] - df["final_acc"]).fillna(0) >= collapse_gap
    sns.set_style("whitegrid")
    plt.figure(figsize=(7, 5))
    palette = {"connection": "#1f77b4", "neuron": "#ff7f0e", "unified": "#2ca02c"}
    markers = {True: "X", False: "o"}
    sns.scatterplot(
        data=df,
        x="conn_sparsity",
        y="final_acc",
        hue="family",
        style="collapsed",
        palette=palette,
        markers=markers,
        s=65,
        edgecolor="k",
        linewidth=0.3,
    )
    corr = df["conn_sparsity"].corr(df["final_acc"])
    plt.text(0.02, 0.02, f"Pearson r = {corr:.2f}", transform=plt.gca().transAxes)
    plt.xlabel("最终连接稀疏度")
    plt.ylabel("验证准确率 (%)")
    plt.title("图5-4 稀疏度 vs 准确率")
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
    elif args.command == "collapsed-list":
        export_collapsed(df, args.out, gap=args.gap)
        print(f"[experiment_tools] Saved collapsed list to {args.out}")
    elif args.command == "summary":
        summarize(df)


if __name__ == "__main__":
    main()
