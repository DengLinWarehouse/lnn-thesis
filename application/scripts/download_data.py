# -*- coding: utf-8 -*-
"""
数据集下载脚本
==============

自动下载并解压肺炎 CT 影像数据集到 data/input_data/。

数据集包含 3 类胸部 X 射线影像：
  - COVID/           (~1200 张)
  - NORMAL/          (~1341 张)
  - Viral_Pneumonia/ (~1345 张)

使用方式（在项目根目录执行）:
    python scripts/download_data.py
    python scripts/download_data.py --url https://your-mirror.com/input_data.zip
    python scripts/download_data.py --output ./data/input_data

创建日期: 2026-03-03
"""

import os
import sys
import zipfile
import argparse
import urllib.request
from pathlib import Path

DEFAULT_URL = ''  # 请通过 --url 参数指定下载地址
EXPECTED_SUBDIRS = ['COVID', 'NORMAL', 'Viral_Pneumonia']


def download(url: str, dest: Path) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"[DOWNLOAD] {url}")
    print(f"       ->  {dest}")
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=30) as resp:
            total = int(resp.headers.get('Content-Length', 0))
            downloaded = 0
            with open(dest, 'wb') as f:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total > 0:
                        pct = downloaded * 100 / total
                        print(f"\r  [{pct:5.1f}%] {downloaded/1024/1024:.1f}/{total/1024/1024:.1f} MB",
                              end='', flush=True)
                    else:
                        print(f"\r  {downloaded/1024/1024:.1f} MB", end='', flush=True)
            print()
        return True
    except Exception as e:
        print(f"\n[ERROR] {e}")
        if dest.exists():
            dest.unlink()
        return False


def extract(zip_path: Path, extract_to: Path) -> bool:
    print(f"[EXTRACT] {zip_path} -> {extract_to}")
    try:
        with zipfile.ZipFile(str(zip_path), 'r') as zf:
            zf.extractall(str(extract_to))
        return True
    except Exception as e:
        print(f"[ERROR] {e}")
        return False


def verify(data_dir: Path) -> bool:
    for sub in EXPECTED_SUBDIRS:
        d = data_dir / sub
        if not d.is_dir():
            print(f"[WARN] Missing: {d}")
            return False
        count = len(list(d.iterdir()))
        print(f"  {sub}: {count} files")
    return True


def main():
    parser = argparse.ArgumentParser(description='下载肺炎 CT 影像数据集')
    parser.add_argument('--url', default=DEFAULT_URL, help='下载地址')
    parser.add_argument('--output', default=None, help='数据输出目录')
    parser.add_argument('--keep-zip', action='store_true', help='保留 zip 文件')
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    data_dir = Path(args.output) if args.output else project_root / 'data' / 'input_data'
    data_dir = data_dir.resolve()

    if data_dir.is_dir() and any(data_dir.iterdir()):
        print(f"[OK] Data already exists: {data_dir}")
        verify(data_dir)
        return

    zip_path = data_dir.with_suffix('.zip')

    if not zip_path.exists():
        if not args.url:
            print("[ERROR] 未指定下载地址。请使用 --url 参数：")
            print(f"  python scripts/download_data.py --url https://your-oss.com/input_data.zip")
            print(f"\n  或手动将数据放到: {data_dir}")
            sys.exit(1)
        if not download(args.url, zip_path):
            print("\n  下载失败。请手动下载数据集并解压到:")
            print(f"  {data_dir}")
            sys.exit(1)

    if not extract(zip_path, data_dir.parent):
        sys.exit(1)

    if verify(data_dir):
        print(f"\n[OK] 数据集准备完成: {data_dir}")
    else:
        print(f"\n[WARN] 数据解压完成但目录结构可能不完整，请检查: {data_dir}")

    if not args.keep_zip and zip_path.exists():
        zip_path.unlink()
        print(f"[OK] Cleaned up: {zip_path}")


if __name__ == '__main__':
    main()
