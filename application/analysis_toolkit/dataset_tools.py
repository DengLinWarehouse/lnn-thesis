"""Dataset analysis utilities for the pneumonia CT thesis.

Functions:
    - count_images: scan dataset directories and compute counts/percentages.
    - save_counts_csv: persist counts to CSV for documentation.
    - plot_distribution: render 图5-1 style bar chart (with optional examples).

CLI:
    python dataset_tools.py summary --data-root data/input_data --out analysis_output/dataset_counts.csv
    python dataset_tools.py plot --data-root data/input_data --out analysis_output/fig5_1.png
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from PIL import Image

# 全局字体设置，确保中文/负号正常显示
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


@dataclass
class ClassStats:
    label: str
    count: int
    percent: float
    sample_path: Optional[Path]


def _iter_image_files(cls_path: Path) -> Iterable[Path]:
    for file in cls_path.rglob("*"):
        if file.suffix.lower() in IMAGE_EXTS:
            yield file


def count_images(data_root: Path) -> List[ClassStats]:
    if not data_root.exists():
        raise FileNotFoundError(f"Dataset root not found: {data_root}")
    results: List[ClassStats] = []
    total = 0
    temp_counts = {}
    temp_samples = {}
    for cls_path in sorted(p for p in data_root.iterdir() if p.is_dir()):
        files = list(_iter_image_files(cls_path))
        count = len(files)
        sample = files[0] if files else None
        temp_counts[cls_path.name] = count
        temp_samples[cls_path.name] = sample
        total += count
    if total == 0:
        raise ValueError(f"No images found under {data_root}")
    for label in sorted(temp_counts):
        count = temp_counts[label]
        percent = count / total * 100
        results.append(ClassStats(label, count, percent, temp_samples[label]))
    return results


def save_counts_csv(stats: List[ClassStats], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["label", "count", "percent"])
        for item in stats:
            writer.writerow([item.label, item.count, f"{item.percent:.4f}"])


def plot_distribution(
    stats: List[ClassStats],
    out_path: Path,
    title: str = "图5-1 数据集分布与示例",
    show_examples: bool = True,
) -> None:
    df = pd.DataFrame([{"label": s.label, "count": s.count, "percent": s.percent} for s in stats])
    sns.set_style("whitegrid")

    if show_examples:
        fig = plt.figure(figsize=(9, 5), constrained_layout=True)
        gs = fig.add_gridspec(2, 3)
        ax_bar = fig.add_subplot(gs[:, :2])
    else:
        fig, ax_bar = plt.subplots(figsize=(6, 4))

    palette = sns.color_palette("deep", len(df))
    sns.barplot(
        data=df,
        x="label",
        y="count",
        hue="label",
        palette=palette,
        dodge=False,
        ax=ax_bar,
        legend=False,
    )
    ax_bar.set_xlabel("类别")
    ax_bar.set_ylabel("图像数量")
    ax_bar.set_title(title)
    for idx, row in df.iterrows():
        ax_bar.text(idx, row["count"] * 1.01, f"{row['count']} ({row['percent']:.2f}%)", ha="center", va="bottom")

    if show_examples:
        example_axes = [fig.add_subplot(gs[0, 2]), fig.add_subplot(gs[1, 2])]
        for ax, stat in zip(example_axes, stats):
            _draw_example(ax, stat)
        if len(stats) > 2:
            fig.text(0.73, 0.02, "其余类别示例可通过 --examples 单独保存。", fontsize=8)

    fig.text(0.02, 0.02, f"数据源：{_infer_dataset_root(stats)}", fontsize=8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=320, bbox_inches="tight")
    plt.close(fig)


def _draw_example(ax, stat: ClassStats) -> None:
    if not stat.sample_path or not stat.sample_path.exists():
        ax.axis("off")
        ax.set_title(f"{stat.label} (无示例)")
        return
    img = Image.open(stat.sample_path)
    cmap = "gray" if img.mode != "RGB" else None
    ax.imshow(img, cmap=cmap)
    ax.set_title(f"{stat.label} 示例", fontsize=9)
    ax.axis("off")


def _infer_dataset_root(stats: List[ClassStats]) -> str:
    parents = {s.sample_path.parents[1] for s in stats if s.sample_path and len(s.sample_path.parents) >= 2}
    return str(parents.pop()) if len(parents) == 1 else "data/input_data"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dataset cleaning & visualization helpers.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    summary = subparsers.add_parser("summary", help="Count images per class and save CSV.")
    summary.add_argument("--data-root", type=Path, default=Path("data/input_data"))
    summary.add_argument("--out", type=Path, default=Path("analysis_output/dataset_counts.csv"))

    plot = subparsers.add_parser("plot", help="Render 图5-1 style distribution figure.")
    plot.add_argument("--data-root", type=Path, default=Path("data/input_data"))
    plot.add_argument("--out", type=Path, default=Path("analysis_output/fig5_1_dataset_distribution.png"))
    plot.add_argument("--no-examples", action="store_true", help="Disable embedding example images.")
    plot.add_argument("--title", default="图5-1 数据集分布与示例")

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stats = count_images(args.data_root)
    if args.command == "summary":
        save_counts_csv(stats, args.out)
        print(f"[dataset_tools] Saved counts to {args.out}")
    elif args.command == "plot":
        plot_distribution(stats, args.out, title=args.title, show_examples=not args.no_examples)
        print(f"[dataset_tools] Saved figure to {args.out}")


if __name__ == "__main__":
    main()
