"""最小 DPPHybrid 动态物理剪枝示例。

该示例只使用随机张量验证 API 形态，不绑定任何具体数据集。
"""

import torch

from dynamic_physical_pruning import DPPHybridResNet50


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = DPPHybridResNet50(num_classes=3, in_channels=3).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    model.attach_importance_hooks()
    x = torch.randn(2, 3, 224, 224, device=device)
    y = model(x)
    loss = y.mean()
    loss.backward()

    stats = model.evolve(
        optimizer,
        connection_prune_ratio=0.01,
        connection_grow_ratio=0.01,
        filter_grow_ratio=0.02,
        target_filter_ratio=0.02,
        target_prune_intensity=0.8,
    )
    print(stats)
    model.detach_importance_hooks()


if __name__ == "__main__":
    main()
