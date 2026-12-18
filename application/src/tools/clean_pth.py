# -*- coding: utf-8 -*-
"""
清理 .pth 模型权重文件
=======================

扫描 experiments/ 和 experiments_archive/ 下的所有 .pth 文件并删除，
仅保留 summary.json、配置文件、报告等轻量文件，方便从服务器下载实验数据。

使用方式:
    # 预览（只列出文件，不删除）
    python -m tools.clean_pth

    # 确认删除
    python -m tools.clean_pth --confirm

    # 指定扫描目录
    python -m tools.clean_pth --confirm --dirs experiments experiments_archive

    # 也清理 .pt 和 .ckpt 文件
    python -m tools.clean_pth --confirm --ext pth pt ckpt

创建日期: 2026-02-14
"""

import os
import argparse
from pathlib import Path


PROJECT_ROOT = Path(__file__).parent.parent.parent


def scan_files(dirs: list, extensions: list) -> list:
    """扫描指定目录下的所有目标文件"""
    found = []
    for d in dirs:
        dir_path = PROJECT_ROOT / d
        if not dir_path.exists():
            continue
        for root, _, files in os.walk(dir_path):
            for f in files:
                if any(f.endswith(f'.{ext}') for ext in extensions):
                    found.append(Path(root) / f)
    return sorted(found)


def format_size(size_bytes: int) -> str:
    if size_bytes >= 1 << 30:
        return f"{size_bytes / (1 << 30):.1f} GB"
    if size_bytes >= 1 << 20:
        return f"{size_bytes / (1 << 20):.1f} MB"
    if size_bytes >= 1 << 10:
        return f"{size_bytes / (1 << 10):.1f} KB"
    return f"{size_bytes} B"


def main():
    parser = argparse.ArgumentParser(
        description='清理实验目录中的 .pth 模型权重文件',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python -m tools.clean_pth               # 预览
  python -m tools.clean_pth --confirm     # 删除
  python -m tools.clean_pth --confirm --ext pth pt ckpt
        """,
    )
    parser.add_argument('--confirm', action='store_true',
                        help='确认删除（不带此参数只预览）')
    parser.add_argument('--dirs', nargs='+',
                        default=['experiments', 'experiments_archive'],
                        help='扫描目录列表 (默认: experiments experiments_archive)')
    parser.add_argument('--ext', nargs='+', default=['pth'],
                        help='要清理的文件扩展名 (默认: pth)')
    
    args = parser.parse_args()
    
    print(f"\n扫描目录: {', '.join(args.dirs)}")
    print(f"目标扩展名: {', '.join(f'.{e}' for e in args.ext)}")
    print()
    
    files = scan_files(args.dirs, args.ext)
    
    if not files:
        print("未找到目标文件。")
        return
    
    total_size = 0
    for f in files:
        size = f.stat().st_size
        total_size += size
        rel = f.relative_to(PROJECT_ROOT)
        print(f"  {'[DEL]' if args.confirm else '[---]'} {rel}  ({format_size(size)})")
    
    print(f"\n共 {len(files)} 个文件, 总计 {format_size(total_size)}")
    
    if not args.confirm:
        print("\n这是预览模式，未删除任何文件。")
        print("确认删除请添加 --confirm 参数:")
        print(f"  python -m tools.clean_pth --confirm --ext {' '.join(args.ext)}")
        return
    
    deleted = 0
    freed = 0
    for f in files:
        size = f.stat().st_size
        f.unlink()
        deleted += 1
        freed += size
    
    print(f"\n已删除 {deleted} 个文件, 释放 {format_size(freed)}")


if __name__ == '__main__':
    main()
