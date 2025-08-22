"""
CIFAR-100 dataset loader shared by Baseline pipeline.
"""
from __future__ import annotations

from typing import Tuple

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def make_cifar100_loaders(path: str, batch_size: int, num_workers: int = 4, download: bool = False) -> Tuple[DataLoader, DataLoader, DataLoader]:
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
    # Split a small val from train
    val_size = max(5000, int(0.1 * len(train)))
    train_size = len(train) - val_size
    train_set, val_set = torch.utils.data.random_split(train, [train_size, val_size])
    dl_train = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    dl_val = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    dl_test = DataLoader(test, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    return dl_train, dl_val, dl_test


