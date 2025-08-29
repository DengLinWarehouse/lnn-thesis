"""
CIFAR-100 dataset loader shared by Baseline pipeline.
"""
from __future__ import annotations

from typing import Tuple, Optional

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def make_cifar100_loaders(
    path: str,
    batch_size: int,
    num_workers: int = 4,
    download: bool = False,
    *,
    normalization: str = "imagenet",
    seed: Optional[int] = None,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """构建 CIFAR-100 DataLoader，支持归一化方案与可复现划分。

    参数：
    - normalization: "imagenet" 或 "cifar"；默认 imagenet。
    - seed: 若提供，将用于 train/val 划分的随机种子，确保可复现。
    """
    if normalization.lower() == "cifar":
        normalize = transforms.Normalize(mean=[0.5071, 0.4867, 0.4408], std=[0.2675, 0.2565, 0.2761])
    else:
        normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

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

    train = datasets.CIFAR100(path, train=True, transform=train_tfm, download=download)
    test = datasets.CIFAR100(path, train=False, transform=test_tfm, download=download)

    val_size = max(5000, int(0.1 * len(train)))
    train_size = len(train) - val_size

    if seed is None:
        manual_seed = int(torch.initial_seed() % (2**31))
    else:
        manual_seed = int(seed)
    g = torch.Generator()
    g.manual_seed(manual_seed)
    train_set, val_set = torch.utils.data.random_split(train, [train_size, val_size], generator=g)

    dl_train = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    dl_val = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    dl_test = DataLoader(test, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    return dl_train, dl_val, dl_test


