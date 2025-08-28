"""
CIFAR-100 数据集加载器及常用数据增强（支持可复现切分与归一化可配置）。

功能要点：
- 支持从配置选择归一化方案（imagenet/cifar）。
- 通过传入 seed，确保 train/val 的随机划分可复现。
- 保持与现有调用兼容的同时，增强可配置性与注释可读性。
"""
from __future__ import annotations

from typing import Tuple, Optional

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def make_cifar100_loaders(
    path: str,
    batch_size: int,
    *,
    num_workers: int = 4,
    download: bool = False,
    normalization: str = "imagenet",
    seed: Optional[int] = None,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    构建 CIFAR-100 训练/验证/测试三个 DataLoader。

    参数说明：
    - path: 数据集路径
    - batch_size: 批次大小
    - num_workers: DataLoader 工作线程数
    - download: 若本地不存在是否下载
    - normalization: 归一化方案（"imagenet" 或 "cifar"），默认 imagenet
    - seed: 用于 train/val 可复现划分的随机种子；为 None 时使用全局种子

    返回：
    - (dl_train, dl_val, dl_test)
    """
    # 选择归一化统计量
    if normalization.lower() == "cifar":
        # CIFAR-100 官方统计（与常用实现保持一致）：
        # 均值: [0.5071, 0.4867, 0.4408]; 方差: [0.2675, 0.2565, 0.2761]
        normalize = transforms.Normalize(mean=[0.5071, 0.4867, 0.4408], std=[0.2675, 0.2565, 0.2761])
    else:
        # 默认使用 ImageNet 统计，实践中具有良好稳定性
        normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    # 训练/测试时的数据增强与预处理
    train_tfm = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        normalize,
    ])
    test_tfm = transforms.Compose([
        transforms.ToTensor(),
        normalize,
    ])

    # 加载数据集
    train = datasets.CIFAR100(path, train=True, transform=train_tfm, download=download)
    test = datasets.CIFAR100(path, train=False, transform=test_tfm, download=download)

    # 从训练集中划分验证集（固定 5000 样本或 10% 取较大者）
    val_size = max(5000, int(0.1 * len(train)))
    train_size = len(train) - val_size

    # 为确保可复现性，构造独立的 Generator，并结合外部传入的种子
    if seed is None:
        # 若外部未显式传入，则使用当前 PyTorch 初始种子
        manual_seed = int(torch.initial_seed() % (2**31))
    else:
        manual_seed = int(seed)
    g = torch.Generator()
    g.manual_seed(manual_seed)

    train_set, val_set = torch.utils.data.random_split(train, [train_size, val_size], generator=g)

    # DataLoader 构建
    dl_train = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    dl_val = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    dl_test = DataLoader(test, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    return dl_train, dl_val, dl_test


