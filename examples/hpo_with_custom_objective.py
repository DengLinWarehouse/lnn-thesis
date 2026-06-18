"""AutoHPO 注入式 objective 示例。

请从仓库根目录运行：`python examples/hpo_with_custom_objective.py`。
真实项目中，把 `fake_train_once` 替换为自己的训练函数即可。
"""

from dynamic_physical_pruning.hpo import run_hpo


def fake_train_once(overrides, trial):
    """兼容旧版 objective：只接收 Optuna 采样出的扁平 overrides。"""
    # 示例目标函数：偏好较小学习率和适中的目标 Filter 比例。
    lr = overrides.get("training.optimizer.lr", 0.001)
    target_ratio = overrides.get("evolution.budget_targeted.target_filter_ratio", 0.05)
    return {
        "best_val_acc": 1.0 - abs(target_ratio - 0.05) - abs(lr - 0.001),
        "final_val_acc": 0.95 - abs(target_ratio - 0.05),
    }


if __name__ == "__main__":
    run_hpo(
        search_space="configs/hpo/dpp_hybrid_search_space.yaml",
        objective_fn=fake_train_once,
        n_trials=3,
        output_dir="experiments/hpo_demo",
        # 示例使用内存 storage，避免 YAML 中的持久化 SQLite 路径依赖本地目录预先存在。
        storage="sqlite:///:memory:",
    )
    print("HPO audit artifacts written to experiments/hpo_demo")
