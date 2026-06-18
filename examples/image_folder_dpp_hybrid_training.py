"""通用 ImageFolder + DPPHybridResNet50 训练示例。

该示例展示下游应用如何只依赖 Core 包完成最小训练闭环，不绑定肺炎影像、论文实验或前端演示。
数据目录需符合 torchvision.datasets.ImageFolder 约定：每个类别一个子目录。
"""

import argparse
import random
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset, random_split
from torchvision import datasets, transforms

from dynamic_physical_pruning import (
    AdaptiveEvolutionScheduler,
    ConfigLoader,
    ConfigValidator,
    DPPHybridResNet50,
    DynamicPruningTrainer,
    ValidationLevel,
)


class TransformSubset(Dataset):
    """为 random_split 后的子集绑定独立 transform。

    torchvision 的 Subset 会共享同一个 ImageFolder 实例；训练集和验证集需要不同增强策略，
    因此这里复用 indices，但用两个 ImageFolder 实例分别持有 train/val transform。
    """

    def __init__(self, dataset: Dataset, indices: list[int]):
        self.dataset = dataset
        self.indices = indices

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int):
        return self.dataset[self.indices[index]]


def build_transforms(input_size: int, augmentation: Dict[str, Any]) -> Tuple[transforms.Compose, transforms.Compose]:
    """根据配置构建训练和验证 transform。

    Args:
        input_size: 输入图像边长。
        augmentation: 数据增强配置，支持 enabled/random_crop/random_flip。

    Returns:
        训练 transform 与验证 transform。
    """

    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    if augmentation.get("enabled", True):
        train_steps = []
        if augmentation.get("random_crop", True):
            train_steps.append(transforms.RandomResizedCrop(input_size))
        else:
            train_steps.append(transforms.Resize((input_size, input_size)))
        if augmentation.get("random_flip", True):
            train_steps.append(transforms.RandomHorizontalFlip())
        train_steps.extend([transforms.ToTensor(), normalize])
        train_transform = transforms.Compose(train_steps)
    else:
        train_transform = transforms.Compose([
            transforms.Resize((input_size, input_size)),
            transforms.ToTensor(),
            normalize,
        ])

    val_transform = transforms.Compose([
        transforms.Resize((input_size, input_size)),
        transforms.ToTensor(),
        normalize,
    ])
    return train_transform, val_transform


def resolve_device(config: Dict[str, Any]) -> str:
    """解析训练设备。

    Args:
        config: Core 配置字典。

    Returns:
        `cuda` 或 `cpu`。当前示例不启用 AMP，避免把最小示例扩展成完整训练框架。
    """

    requested = str(config.get("device", {}).get("type", "auto")).lower()
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("配置要求使用 cuda，但当前环境 torch.cuda.is_available() 为 False。")
    return requested


def build_loaders(config: Dict[str, Any]) -> Tuple[DataLoader, DataLoader, int, list[str]]:
    """从 ImageFolder 构建训练和验证 DataLoader。

    Args:
        config: Core 配置字典，读取 data.data_root、data.train_ratio、data.batch_size 等字段。

    Returns:
        train_loader、val_loader、推断类别数和类别名列表。
    """

    data_cfg = config.get("data", {})
    data_root = Path(data_cfg.get("data_root", "./data"))
    if not data_root.exists():
        raise FileNotFoundError(f"data.data_root 不存在: {data_root}")

    input_size = int(data_cfg.get("input_size", 224))
    train_transform, val_transform = build_transforms(input_size, data_cfg.get("augmentation", {}))

    train_dataset = datasets.ImageFolder(str(data_root), transform=train_transform)
    val_dataset = datasets.ImageFolder(str(data_root), transform=val_transform)
    if train_dataset.class_to_idx != val_dataset.class_to_idx:
        raise RuntimeError("训练集和验证集的 class_to_idx 不一致。")
    if len(train_dataset) < 2:
        raise ValueError("ImageFolder 至少需要 2 张图片才能拆分训练/验证集。")

    train_ratio = float(data_cfg.get("train_ratio", 0.9))
    if not 0.0 < train_ratio < 1.0:
        raise ValueError("data.train_ratio 必须在 (0, 1) 范围内。")

    train_len = max(1, int(len(train_dataset) * train_ratio))
    val_len = len(train_dataset) - train_len
    if val_len <= 0:
        train_len = len(train_dataset) - 1
        val_len = 1

    seed = int(config.get("experiment", {}).get("seed", 42))
    index_dataset = list(range(len(train_dataset)))
    train_indices, val_indices = random_split(
        index_dataset,
        [train_len, val_len],
        generator=torch.Generator().manual_seed(seed),
    )

    train_subset = TransformSubset(train_dataset, list(train_indices))
    val_subset = TransformSubset(val_dataset, list(val_indices))

    num_workers = int(config.get("device", {}).get("num_workers", 0))
    if num_workers < 0:
        num_workers = 0
    batch_size = int(data_cfg.get("batch_size", 32))
    pin_memory = torch.cuda.is_available()

    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader, len(train_dataset.classes), train_dataset.classes


def build_optimizer(model: nn.Module, config: Dict[str, Any]) -> torch.optim.Optimizer:
    """根据 Core 配置创建优化器。

    Args:
        model: 待训练模型。
        config: Core 配置字典。

    Returns:
        PyTorch optimizer。示例支持 Adam 与 SGD，覆盖 Core 默认配置里的主要字段。
    """

    opt_cfg = config.get("training", {}).get("optimizer", {})
    opt_type = str(opt_cfg.get("type", "Adam")).lower()
    lr = float(opt_cfg.get("lr", 1e-3))
    weight_decay = float(opt_cfg.get("weight_decay", 0.0))

    if opt_type == "adam":
        betas = tuple(float(x) for x in opt_cfg.get("betas", [0.9, 0.999]))
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay, betas=betas)
    if opt_type == "sgd":
        return torch.optim.SGD(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
            momentum=float(opt_cfg.get("momentum", 0.9)),
            nesterov=bool(opt_cfg.get("nesterov", False)),
        )
    raise ValueError(f"示例暂不支持 optimizer.type={opt_cfg.get('type')!r}。")


def build_lr_scheduler(optimizer: torch.optim.Optimizer, config: Dict[str, Any], epochs: int):
    """根据配置创建学习率调度器。

    Args:
        optimizer: 优化器。
        config: Core 配置字典。
        epochs: 训练轮数。

    Returns:
        PyTorch scheduler 或 None。示例只实现常见调度器，避免隐藏配置字段被静默忽略。
    """

    scheduler_cfg = config.get("training", {}).get("scheduler", {})
    scheduler_type = str(scheduler_cfg.get("type", "cosine")).lower()
    if scheduler_type in {"none", "disabled", "null"}:
        return None
    if scheduler_type == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=int(scheduler_cfg.get("T_max") or epochs),
            eta_min=float(scheduler_cfg.get("eta_min", 1e-5)),
        )
    if scheduler_type == "step":
        return torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=int(scheduler_cfg.get("step_size", 30)),
            gamma=float(scheduler_cfg.get("gamma", 0.1)),
        )
    raise ValueError(f"示例暂不支持 training.scheduler.type={scheduler_cfg.get('type')!r}。")


def build_evolution_scheduler(config: Dict[str, Any], epochs: int) -> AdaptiveEvolutionScheduler:
    """创建动态物理剪枝进化调度器。

    Args:
        config: Core 配置字典。
        epochs: 训练轮数。

    Returns:
        AdaptiveEvolutionScheduler 实例。
    """

    training_cfg = config.get("training", {})
    evolution_cfg = config.get("evolution", {})
    scheduler_cfg = evolution_cfg.get("scheduler", {})
    pruning_cfg = evolution_cfg.get("pruning", {})
    growth_cfg = evolution_cfg.get("growth", {})
    warmup_cfg = training_cfg.get("warmup", {})
    cooldown_cfg = training_cfg.get("cooldown", {})

    return AdaptiveEvolutionScheduler(
        total_epochs=epochs,
        exploration_ratio=float(scheduler_cfg.get("exploration_ratio", 0.3)),
        convergence_ratio=float(scheduler_cfg.get("convergence_ratio", 0.5)),
        exploration_prune_ratio=float(pruning_cfg.get("connection_ratio", 0.05)),
        exploration_grow_ratio=float(growth_cfg.get("connection_ratio", 0.03)),
        warmup_epochs=int(warmup_cfg.get("epochs", 5)) if warmup_cfg.get("enabled", True) else 0,
        cooldown_epochs=int(cooldown_cfg.get("epochs", 0)) if cooldown_cfg.get("enabled", False) else 0,
        separate_filter_connection=True,
        filter_prune_multiplier=0.5,
    )


def validate_config(config: Dict[str, Any]) -> None:
    """运行 Core 配置校验，遇到 ERROR 立即退出。

    Args:
        config: Core 配置字典。
    """

    validator = ConfigValidator()
    results = validator.validate(config)
    if any(result.level == ValidationLevel.ERROR for result in results):
        validator.print_results(results)
        raise SystemExit("配置校验失败。")


def parse_args() -> argparse.Namespace:
    """解析命令行参数。

    Returns:
        argparse Namespace。
    """

    parser = argparse.ArgumentParser(description="ImageFolder + DPPHybridResNet50 下游训练示例")
    parser.add_argument("--config", default="base/default.yaml", help="Core 配置文件路径，默认使用内置 base/default.yaml")
    parser.add_argument("--data-root", required=True, help="ImageFolder 数据根目录，每个类别一个子目录")
    parser.add_argument("--epochs", type=int, help="覆盖 training.epochs")
    parser.add_argument("--batch-size", type=int, help="覆盖 data.batch_size")
    parser.add_argument("--save-dir", help="覆盖 output.save_dir")
    parser.add_argument("--experiment-name", help="覆盖 experiment.name")
    return parser.parse_args()


def main() -> None:
    """运行最小下游训练流程。"""

    args = parse_args()
    overrides: Dict[str, Any] = {"data.data_root": args.data_root}
    if args.epochs is not None:
        overrides["training.epochs"] = args.epochs
    if args.batch_size is not None:
        overrides["data.batch_size"] = args.batch_size
    if args.save_dir is not None:
        overrides["output.save_dir"] = args.save_dir
    if args.experiment_name is not None:
        overrides["experiment.name"] = args.experiment_name

    config = ConfigLoader().load(args.config, overrides=overrides)
    validate_config(config)

    seed = int(config.get("experiment", {}).get("seed", 42))
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    train_loader, val_loader, inferred_num_classes, class_names = build_loaders(config)
    configured_num_classes = int(config.get("data", {}).get("num_classes", inferred_num_classes))
    if configured_num_classes != inferred_num_classes:
        raise ValueError(
            "data.num_classes 与 ImageFolder 推断类别数不一致: "
            f"config={configured_num_classes}, image_folder={inferred_num_classes}, classes={class_names}"
        )

    device = resolve_device(config)
    epochs = int(config.get("training", {}).get("epochs", 100))
    model = DPPHybridResNet50(
        num_classes=inferred_num_classes,
        in_channels=int(config.get("model", {}).get("in_channels", 3)),
    )
    optimizer = build_optimizer(model, config)
    criterion = nn.CrossEntropyLoss()
    lr_scheduler = build_lr_scheduler(optimizer, config, epochs)
    evolution_scheduler = build_evolution_scheduler(config, epochs)

    early_cfg = config.get("training", {}).get("early_stopping", {})
    output_cfg = config.get("output", {})
    trainer = DynamicPruningTrainer(
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        train_loader=train_loader,
        val_loader=val_loader,
        evolution_scheduler=evolution_scheduler,
        lr_scheduler=lr_scheduler,
        model_type="dpp_hybrid",
        device=device,
        save_dir=output_cfg.get("save_dir", "./experiments"),
        experiment_name=config.get("experiment", {}).get("name"),
        early_stopping_patience=int(early_cfg.get("patience", 0)) if early_cfg.get("enabled", False) else 0,
        evolution_config=config.get("evolution", {}),
        evolution_enabled=bool(config.get("evolution", {}).get("enabled", True)),
    )

    summary = trainer.train(
        num_epochs=epochs,
        save_best=bool(output_cfg.get("save_best", True)),
        save_every=int(output_cfg.get("save_interval", 0)),
    )
    print("训练完成，类别顺序:", class_names)
    print("训练摘要:", summary)


if __name__ == "__main__":
    main()
