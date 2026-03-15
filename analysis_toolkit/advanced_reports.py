"""Advanced analytics helpers to mine experiment value for the thesis."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False


FAMILY_KEYS = {
    "connection": "hpo_connection",
    "neuron": "hpo_neuron",
    "unified": "hpo_unified",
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
                "family": family,
                "experiments": len(group),
                "collapsed_runs": int(group["collapsed"].sum()),
                "collapse_rate(%)": round(group["collapsed"].mean() * 100, 2),
                "avg_acc": round(group["final_acc"].mean(), 3),
                "median_acc": round(group["final_acc"].median(), 3),
                "avg_training_time(s)": round(group["training_time"].mean(), 1),
                "median_training_time(s)": round(group["training_time"].median(), 1),
                "avg_conn_sparsity": round(group["connection_sparsity"].mean(), 4),
                "avg_filter_sparsity": round(group["filter_sparsity"].mean(), 4),
                "acc_std": round(group["final_acc"].std(ddof=0), 3),
            }
        )
    out_df = pd.DataFrame(agg_rows).sort_values("family")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"[advanced_reports] Saved family summary to {out_path}")
    return out_df


def cmd_family_summary(args: argparse.Namespace) -> None:
    family_summary(args.analysis_file, args.out)


def training_curves(exp_dirs: List[Path], out_path: Path) -> None:
    if not exp_dirs:
        print("[advanced_reports] Provide at least one experiment directory.")
        return
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
    palette = sns.color_palette("Set2", len(exp_dirs))
    for idx, (exp_dir, color) in enumerate(zip(exp_dirs, palette)):
        history = load_training_history(exp_dir)
        if history.empty:
            print(f"[warning] No training_history.json in {exp_dir}")
            continue
        label = exp_dir.name
        axes[0].plot(history["epoch"], history["train_acc"], label=f"{label}-train", color=color, linestyle="-")
        axes[0].plot(history["epoch"], history["val_acc"], label=f"{label}-val", color=color, linestyle="--")
        axes[1].plot(history["epoch"], history["train_loss"], label=f"{label}-train", color=color, linestyle="-")
        axes[1].plot(history["epoch"], history["val_loss"], label=f"{label}-val", color=color, linestyle="--")
        axes[2].plot(history["epoch"], history["connection_sparsity"], label=f"{label}-conn", color=color, linestyle="-")
        axes[2].plot(history["epoch"], history["filter_sparsity"], label=f"{label}-filter", color=color, linestyle="--")

    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("%")
    axes[1].set_title("Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[2].set_title("Sparsity")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Ratio")

    axes[0].legend(fontsize=8)
    axes[2].legend(fontsize=8)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.suptitle("训练曲线对比", fontsize=14)
    fig.savefig(out_path, dpi=320)
    plt.close(fig)
    print(f"[advanced_reports] Saved training curves to {out_path}")


def cmd_training_curves(args: argparse.Namespace) -> None:
    exp_dirs = to_path_list(args.exp_dirs)
    training_curves(exp_dirs, args.out)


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
    class_names = detail.get("class_names") or [f"class_{i}" for i in range(matrix.shape[0])]
    df = pd.DataFrame(matrix, index=class_names, columns=class_names)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(df, annot=True, fmt=".0f", cmap="Blues", ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix - {exp_dir.name}")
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
    total = matrix.sum()
    classes = matrix.shape[0]
    for idx in range(classes):
        tp = matrix[idx, idx]
        fp = matrix[:, idx].sum() - tp
        fn = matrix[idx, :].sum() - tp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        metrics.append({"class": idx, "precision": precision, "recall": recall, "f1": f1})
    macro_f1 = sum(m["f1"] for m in metrics) / classes if classes else 0
    metrics.append({"class": "macro", "precision": np.nan, "recall": np.nan, "f1": macro_f1})
    metrics.append({"class": "overall_acc", "precision": total and np.trace(matrix) / total, "recall": np.nan, "f1": np.nan})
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
    sns.scatterplot(data=df, x=x, y="final_acc", hue=df["collapsed"].map({True: "collapsed", False: "stable"}), ax=ax)
    ax.set_xlabel(x)
    ax.set_ylabel("Final Accuracy (%)")
    ax.set_title(f"{family} - {x} vs Accuracy (n={len(df)})")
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
