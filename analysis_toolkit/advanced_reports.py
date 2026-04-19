"""Advanced analytics helpers to mine experiment value for the thesis."""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

plt.rcParams["font.family"] = ["Microsoft YaHei"]
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "WenQuanYi Zen Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


FAMILY_KEYS = {
    "connection": "hpo_connection",
    "neuron": "hpo_neuron",
    "unified": "hpo_unified",
}

HISTORY_METRICS = {
    "train_acc": {"lower": 0.0, "upper": 100.0},
    "val_acc": {"lower": 0.0, "upper": 100.0},
    "train_loss": {"lower": 0.0, "upper": None},
    "val_loss": {"lower": 0.0, "upper": None},
    "connection_sparsity": {"lower": 0.0, "upper": 1.0},
    "filter_sparsity": {"lower": 0.0, "upper": 1.0},
}

FAMILY_LABELS = {
    "connection": "连接级进化",
    "neuron": "神经元级进化",
    "unified": "统一级进化",
}

PARAM_LABELS = {
    "connection_prune_ratio": "连接剪枝率",
    "target_filter_ratio": "目标 Filter 比例",
    "target_prune_intensity": "目标剪枝强度",
    "learning_rate": "学习率",
}


# -------------------------------------------------
# Common loaders
# -------------------------------------------------
def load_full_df(analysis_file: Path) -> pd.DataFrame:
    with analysis_file.open(encoding="utf-8") as f:
        raw = json.load(f)["experiments"]
    rows = []
    for exp in raw:
        summary = exp.get("summary") or {}
        save_dir = summary.get("save_dir") or ""
        family = detect_family(save_dir.lower())
        rows.append(
            {
                "family": family,
                "save_dir": save_dir,
                "experiment_name": summary.get("experiment_name"),
                "best_acc": summary.get("best_val_acc"),
                "final_acc": summary.get("final_val_acc"),
                "best_val_loss": summary.get("best_val_loss"),
                "final_val_loss": summary.get("final_val_loss"),
                "best_epoch": summary.get("best_epoch"),
                "total_epochs": summary.get("total_epochs"),
                "connection_sparsity": summary.get("final_connection_sparsity"),
                "filter_sparsity": summary.get("final_filter_sparsity"),
                "training_time": summary.get("training_time_seconds"),
                "learning_rate": summary.get("learning_rate"),
                "target_filter_ratio": summary.get("target_filter_ratio"),
                "target_prune_intensity": summary.get("target_prune_intensity"),
                "connection_prune_ratio": summary.get("connection_prune_ratio"),
                "collapsed": collapse_flag(summary),
            }
        )
    return pd.DataFrame(rows)


def detect_family(path: str) -> Optional[str]:
    for key, needle in FAMILY_KEYS.items():
        if needle in path:
            return key
    return None


def collapse_flag(summary: Dict) -> bool:
    best = summary.get("best_val_acc")
    final = summary.get("final_val_acc")
    if best is None or final is None:
        return False
    return (best - final) >= 5.0


def to_path_list(paths: Iterable[str]) -> List[Path]:
    return [Path(p).expanduser().resolve() for p in paths]


def _family_label(family: Optional[str]) -> str:
    if not family:
        return "未知策略"
    return FAMILY_LABELS.get(family, family)


# -------------------------------------------------
# History cleaning / smoothing
# -------------------------------------------------
def _strip_seed_suffix(name: str) -> str:
    if not name:
        return "experiment"
    label = re.sub(r"[_-]?seed\d+$", "", name, flags=re.IGNORECASE)
    label = re.sub(r"[_-]?trial\d+$", "", label, flags=re.IGNORECASE)
    label = re.sub(r"[_-]?\d{6,}$", "", label)
    return label or name


def _format_group_label(label: str) -> str:
    alias = {
        "base": "基线模型",
        "filter": "神经元级进化",
        "sparse": "连接级进化",
        "unified": "统一级进化",
    }
    if label in alias:
        return alias[label]
    tokens = [token for token in re.split(r"[_\-\s]+", label) if token]
    if not tokens:
        return label
    return " ".join(token.upper() if len(token) <= 4 else token.capitalize() for token in tokens)


def _coerce_series(frame: pd.DataFrame, key: str) -> pd.Series:
    series = pd.to_numeric(frame.get(key), errors="coerce")
    bounds = HISTORY_METRICS.get(key, {})
    lower = bounds.get("lower")
    upper = bounds.get("upper")
    if lower is not None or upper is not None:
        series = series.clip(lower=lower, upper=upper)
    return series


def _smooth_series(values: pd.Series, key: str, window: int = 5, ema_alpha: float = 0.35) -> pd.Series:
    if values.empty:
        return values
    smoothed = values.astype(float).replace([np.inf, -np.inf], np.nan)
    smoothed = smoothed.interpolate(limit_direction="both")
    smoothed = smoothed.rolling(window=window, center=True, min_periods=1).median()
    smoothed = smoothed.ewm(alpha=ema_alpha, adjust=False).mean()
    bounds = HISTORY_METRICS.get(key, {})
    lower = bounds.get("lower")
    upper = bounds.get("upper")
    if lower is not None or upper is not None:
        smoothed = smoothed.clip(lower=lower, upper=upper)
    return smoothed


def _robust_epoch_stats(values: List[float], trim_ratio: float = 0.2) -> Dict[str, float]:
    arr = np.asarray([float(v) for v in values if v is not None and math.isfinite(float(v))], dtype=float)
    if arr.size == 0:
        return {"center": np.nan, "low": np.nan, "high": np.nan, "count": 0}
    arr.sort()
    if arr.size >= 5 and trim_ratio > 0:
        trim = min(int(arr.size * trim_ratio), max((arr.size - 1) // 2, 0))
        if trim > 0 and (arr.size - 2 * trim) >= 2:
            arr = arr[trim: arr.size - trim]
    center = float(np.median(arr))
    low = float(np.percentile(arr, 25)) if arr.size > 1 else center
    high = float(np.percentile(arr, 75)) if arr.size > 1 else center
    return {"center": center, "low": low, "high": high, "count": int(arr.size)}


def _prepare_history_frame(exp_dir: Path) -> pd.DataFrame:
    history = load_training_history(exp_dir)
    if history.empty:
        return history
    prepared = history.copy()
    prepared["epoch"] = pd.to_numeric(prepared["epoch"], errors="coerce")
    prepared = prepared.dropna(subset=["epoch"]).sort_values("epoch").drop_duplicates("epoch", keep="last")
    prepared["epoch"] = prepared["epoch"].astype(int)
    for metric in HISTORY_METRICS:
        prepared[metric] = _coerce_series(prepared, metric)
    cols = ["epoch"] + list(HISTORY_METRICS.keys())
    return prepared[cols]


def _group_history_dirs(exp_dirs: List[Path]) -> Dict[str, List[Path]]:
    grouped: Dict[str, List[Path]] = defaultdict(list)
    for exp_dir in exp_dirs:
        grouped[_strip_seed_suffix(exp_dir.name)].append(exp_dir)
    return dict(grouped)


def _aggregate_histories(exp_dirs: List[Path], trim_ratio: float = 0.2) -> pd.DataFrame:
    histories = [_prepare_history_frame(exp_dir) for exp_dir in exp_dirs]
    histories = [history for history in histories if not history.empty]
    if not histories:
        return pd.DataFrame()

    max_epoch = max(int(history["epoch"].max()) for history in histories)
    rows = []
    for epoch in range(1, max_epoch + 1):
        row: Dict[str, float] = {"epoch": epoch, "samples": 0}
        for metric in HISTORY_METRICS:
            values = []
            for history in histories:
                match = history.loc[history["epoch"] == epoch, metric]
                if not match.empty:
                    value = match.iloc[0]
                    if pd.notna(value):
                        values.append(float(value))
            stats = _robust_epoch_stats(values, trim_ratio=trim_ratio)
            row[f"{metric}_center"] = stats["center"]
            row[f"{metric}_low"] = stats["low"]
            row[f"{metric}_high"] = stats["high"]
            row["samples"] = max(int(row["samples"]), stats["count"])
        rows.append(row)

    aggregated = pd.DataFrame(rows)
    for metric in HISTORY_METRICS:
        for suffix in ("center", "low", "high"):
            column = f"{metric}_{suffix}"
            aggregated[column] = _smooth_series(aggregated[column], metric)
    return aggregated


# -------------------------------------------------
# Commands
# -------------------------------------------------
def family_summary(analysis_file: Path, out_path: Path) -> pd.DataFrame:
    df = load_full_df(analysis_file)
    if df.empty:
        print("[advanced_reports] No experiments found.")
        return pd.DataFrame()
    agg_rows = []
    for family, group in df.groupby("family"):
        if family is None:
            continue
        agg_rows.append(
            {
                "策略": _family_label(family),
                "实验次数": len(group),
                "坍塌实验数": int(group["collapsed"].sum()),
                "坍塌比例(%)": round(group["collapsed"].mean() * 100, 2),
                "平均准确率": round(group["final_acc"].mean(), 3),
                "准确率中位数": round(group["final_acc"].median(), 3),
                "平均训练时间(秒)": round(group["training_time"].mean(), 1),
                "训练时间中位数(秒)": round(group["training_time"].median(), 1),
                "平均连接稀疏度": round(group["connection_sparsity"].mean(), 4),
                "平均Filter稀疏度": round(group["filter_sparsity"].mean(), 4),
                "准确率标准差": round(group["final_acc"].std(ddof=0), 3),
            }
        )
    out_df = pd.DataFrame(agg_rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"[advanced_reports] Saved family summary to {out_path}")
    return out_df


def cmd_family_summary(args: argparse.Namespace) -> None:
    family_summary(args.analysis_file, args.out)


def training_curves(
    exp_dirs: List[Path],
    out_path: Path,
    trim_ratio: float = 0.2,
    show_raw: bool = False,
) -> None:
    if not exp_dirs:
        print("[advanced_reports] Provide at least one experiment directory.")
        return
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
    grouped_dirs = _group_history_dirs(exp_dirs)
    palette = sns.color_palette("Set2", len(grouped_dirs))
    plotted = 0

    for (group_key, members), color in zip(grouped_dirs.items(), palette):
        aggregated = _aggregate_histories(members, trim_ratio=trim_ratio)
        if aggregated.empty:
            print(f"[warning] No training_history.json in {group_key}")
            continue

        label = _format_group_label(group_key)
        plotted += 1

        if show_raw:
            for exp_dir in members:
                raw = _prepare_history_frame(exp_dir)
                if raw.empty:
                    continue
                axes[0].plot(raw["epoch"], raw["val_acc"], color=color, alpha=0.12, linewidth=0.8)
                axes[1].plot(raw["epoch"], raw["val_loss"], color=color, alpha=0.12, linewidth=0.8)
                axes[2].plot(raw["epoch"], raw["connection_sparsity"], color=color, alpha=0.10, linewidth=0.8)

        epochs = aggregated["epoch"]
        axes[0].plot(epochs, aggregated["train_acc_center"], label=f"{label}-训练集", color=color, linestyle="-", linewidth=1.6)
        axes[0].plot(epochs, aggregated["val_acc_center"], label=f"{label}-验证集", color=color, linestyle="--", linewidth=2.0)
        axes[0].fill_between(
            epochs,
            aggregated["val_acc_low"],
            aggregated["val_acc_high"],
            color=color,
            alpha=0.10,
        )

        axes[1].plot(epochs, aggregated["train_loss_center"], label=f"{label}-训练集", color=color, linestyle="-", linewidth=1.6)
        axes[1].plot(epochs, aggregated["val_loss_center"], label=f"{label}-验证集", color=color, linestyle="--", linewidth=2.0)
        axes[1].fill_between(
            epochs,
            aggregated["val_loss_low"],
            aggregated["val_loss_high"],
            color=color,
            alpha=0.10,
        )

        axes[2].plot(epochs, aggregated["connection_sparsity_center"], label=f"{label}-连接稀疏度", color=color, linestyle="-", linewidth=1.8)
        axes[2].plot(epochs, aggregated["filter_sparsity_center"], label=f"{label}-Filter稀疏度", color=color, linestyle="--", linewidth=1.8)

    axes[0].set_title("准确率")
    axes[0].set_xlabel("训练轮次")
    axes[0].set_ylabel("准确率 (%)")
    axes[1].set_title("损失值")
    axes[1].set_xlabel("训练轮次")
    axes[1].set_ylabel("损失")
    axes[2].set_title("稀疏度")
    axes[2].set_xlabel("训练轮次")
    axes[2].set_ylabel("比例")
    axes[2].set_ylim(0.0, 1.0)

    if plotted == 0:
        plt.close(fig)
        print("[advanced_reports] No valid training histories found.")
        return

    axes[0].legend(fontsize=8, ncol=2)
    axes[2].legend(fontsize=8, ncol=2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.suptitle("训练曲线对比（稳健聚合 + 平滑）", fontsize=14)
    fig.savefig(out_path, dpi=320)
    plt.close(fig)
    print(f"[advanced_reports] Saved training curves to {out_path}")


def cmd_training_curves(args: argparse.Namespace) -> None:
    exp_dirs = to_path_list(args.exp_dirs)
    training_curves(exp_dirs, args.out, trim_ratio=args.trim_ratio, show_raw=args.show_raw)


def load_training_history(exp_dir: Path) -> pd.DataFrame:
    history_path = exp_dir / "training_history.json"
    if not history_path.exists():
        return pd.DataFrame()
    with history_path.open(encoding="utf-8") as f:
        raw = json.load(f).get("history", [])
    if not raw:
        return pd.DataFrame()
    return pd.DataFrame(raw)


def confusion_report(exp_dir: Path, out_path: Path) -> None:
    exp_dir = exp_dir.expanduser().resolve()
    detail_path = exp_dir / "final_detail.json"
    if not detail_path.exists():
        print(f"[advanced_reports] final_detail.json not found in {exp_dir}")
        return
    with detail_path.open(encoding="utf-8") as f:
        detail = json.load(f)
    matrix = np.array(detail.get("confusion_matrix"))
    class_names = detail.get("class_names") or [f"类别{i}" for i in range(matrix.shape[0])]
    df = pd.DataFrame(matrix, index=class_names, columns=class_names)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(df, annot=True, fmt=".0f", cmap="Blues", ax=ax)
    ax.set_xlabel("预测类别")
    ax.set_ylabel("真实类别")
    ax.set_title(f"混淆矩阵 - {exp_dir.name}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=320, bbox_inches="tight")
    plt.close(fig)

    metrics = confusion_metrics(matrix)
    metrics_path = out_path.with_suffix(".csv")
    pd.DataFrame(metrics).to_csv(metrics_path, index=False, encoding="utf-8-sig")
    print(f"[advanced_reports] Saved confusion heatmap to {out_path} and metrics to {metrics_path}")


def cmd_confusion(args: argparse.Namespace) -> None:
    confusion_report(Path(args.exp_dir), args.out)


def confusion_metrics(matrix: np.ndarray) -> List[Dict[str, float]]:
    metrics = []
    f1_scores = []
    total = matrix.sum()
    classes = matrix.shape[0]
    for idx in range(classes):
        tp = matrix[idx, idx]
        fp = matrix[:, idx].sum() - tp
        fn = matrix[idx, :].sum() - tp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        f1_scores.append(f1)
        metrics.append({"类别": idx, "精确率": precision, "召回率": recall, "F1值": f1})
    macro_f1 = sum(f1_scores) / classes if classes else 0
    metrics.append({"类别": "宏平均", "精确率": np.nan, "召回率": np.nan, "F1值": macro_f1})
    metrics.append({"类别": "总体准确率", "精确率": total and np.trace(matrix) / total, "召回率": np.nan, "F1值": np.nan})
    return metrics


def hyper_scatter(analysis_file: Path, family: str, x_param: str, out_path: Path, trendline: bool = False) -> None:
    df = load_full_df(analysis_file)
    df = df[df["family"] == family]
    if df.empty:
        print(f"[advanced_reports] No experiments for family '{family}'.")
        return
    x = x_param
    if x not in df.columns:
        raise ValueError(f"Parameter {x} not found in summary.")
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.scatterplot(data=df, x=x, y="final_acc", hue=df["collapsed"].map({True: "坍塌", False: "稳定"}), ax=ax)
    ax.set_xlabel(PARAM_LABELS.get(x, x))
    ax.set_ylabel("最终准确率 (%)")
    ax.set_title(f"{_family_label(family)} - {PARAM_LABELS.get(x, x)}与准确率关系（n={len(df)}）")
    if trendline:
        sns.regplot(data=df, x=x, y="final_acc", scatter=False, ax=ax, color="gray")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=320, bbox_inches="tight")
    plt.close(fig)
    print(f"[advanced_reports] Saved hyper scatter to {out_path}")


def cmd_hyper_scatter(args: argparse.Namespace) -> None:
    hyper_scatter(args.analysis_file, args.family, args.x_param, args.out, args.trendline)


# -------------------------------------------------
# CLI
# -------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Extended analytics scripts.")
    sub = parser.add_subparsers(dest="command", required=True)

    family = sub.add_parser("family-summary", help="Aggregate stats per strategy family.")
    family.add_argument("--analysis-file", type=Path, default=Path("analysis_output/full_analysis.json"))
    family.add_argument("--out", type=Path, default=Path("analysis_output/family_summary.csv"))
    family.set_defaults(func=cmd_family_summary)

    curves = sub.add_parser("training-curves", help="Plot training/validation curves for experiments.")
    curves.add_argument("--exp-dirs", nargs="+", required=True, help="Experiment directories containing training_history.json")
    curves.add_argument("--out", type=Path, default=Path("analysis_output/training_curves.png"))
    curves.add_argument("--trim-ratio", type=float, default=0.2, help="Per-epoch trimmed ratio for repeated-run aggregation")
    curves.add_argument("--show-raw", action="store_true", help="Overlay raw validation curves with low alpha")
    curves.set_defaults(func=cmd_training_curves)

    confusion = sub.add_parser("confusion", help="Draw confusion matrix from final_detail.json")
    confusion.add_argument("--exp-dir", required=True, help="Experiment directory containing final_detail.json")
    confusion.add_argument("--out", type=Path, default=Path("analysis_output/confusion_matrix.png"))
    confusion.set_defaults(func=cmd_confusion)

    hyper = sub.add_parser("hyper-scatter", help="Visualize hyperparameter vs accuracy for a family.")
    hyper.add_argument("--analysis-file", type=Path, default=Path("analysis_output/full_analysis.json"))
    hyper.add_argument("--family", choices=list(FAMILY_KEYS.keys()), required=True)
    hyper.add_argument("--x-param", default="connection_prune_ratio")
    hyper.add_argument("--trendline", action="store_true")
    hyper.add_argument("--out", type=Path, default=Path("analysis_output/hyper_scatter.png"))
    hyper.set_defaults(func=cmd_hyper_scatter)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
