# 验证记录

验证时间：2026-06-17

## 已执行

```bash
python -m compileall -q /workspace/DynamicPhysicalPruning/DynamicPhysicalPruningCore/src /workspace/DynamicPhysicalPruning/DynamicPhysicalPruningCore/tests /workspace/DynamicPhysicalPruning/DynamicPhysicalPruningCore/examples
```

结果：通过。所有 Python 文件语法检查通过。本次修复后已覆盖核心源码、测试与示例目录。

```bash
python -m venv /workspace/DynamicPhysicalPruning/DynamicPhysicalPruningCore/.venv
/workspace/DynamicPhysicalPruning/DynamicPhysicalPruningCore/.venv/bin/python -m pip install -i https://mirrors.aliyun.com/pypi/simple/ --timeout 120 pytest
/workspace/DynamicPhysicalPruning/DynamicPhysicalPruningCore/.venv/bin/python -m pip install -i https://mirrors.aliyun.com/pypi/simple/ --timeout 120 PyYAML optuna
```

结果：项目 `.venv` 中已成功安装 `pytest 9.1.0`、`PyYAML 6.0.3`、`optuna 4.9.0` 及其轻量依赖。未修改系统 Python。

```bash
/workspace/DynamicPhysicalPruning/DynamicPhysicalPruningCore/.venv/bin/python -m compileall -q /workspace/DynamicPhysicalPruning/DynamicPhysicalPruningCore/src /workspace/DynamicPhysicalPruning/DynamicPhysicalPruningCore/tests /workspace/DynamicPhysicalPruning/DynamicPhysicalPruningCore/examples
```

结果：通过。项目虚拟环境下语法检查通过。

```bash
/workspace/DynamicPhysicalPruning/DynamicPhysicalPruningCore/.venv/bin/python -m pytest -q /workspace/DynamicPhysicalPruning/DynamicPhysicalPruningCore/tests/test_hpo.py
```

结果：通过。已修正顶层导入边界，`Config/HPO` 纯工具 API 不再因为当前环境缺少 `torch` 而被跳过。

```text
7 passed in 1.04s
```

P2 术语治理与文档资产边界整理后复验：

```bash
grep -RInE "unified|Unified|life|Life|sparse|Sparse|统一融合|统一进化|统一级|研究型|研究价值|正式研究|Pneumonia|肺炎|CT_image|ResNet-50" /workspace/DynamicPhysicalPruning/DynamicPhysicalPruningCore/README.md /workspace/DynamicPhysicalPruning/DynamicPhysicalPruningCore/docs /workspace/DynamicPhysicalPruning/DynamicPhysicalPruningCore/configs /workspace/DynamicPhysicalPruning/DynamicPhysicalPruningCore/examples /workspace/DynamicPhysicalPruning/DynamicPhysicalPruningCore/tests /workspace/DynamicPhysicalPruning/DynamicPhysicalPruningCore/src /workspace/DynamicPhysicalPruning/DynamicPhysicalPruningCore/pyproject.toml /workspace/DynamicPhysicalPruning/DynamicPhysicalPruningCore/VALIDATION.md --exclude-dir=__pycache__ --exclude='*.pyc'
```

结果：正式 README、概念文档、配置、示例和默认输出中的旧 `unified/life/sparse` 主口径已清理；剩余命中属于兼容别名、兼容性测试、PyTorch sparse API、正式 sparsity 指标、迁移说明或验证记录。

```bash
/workspace/DynamicPhysicalPruning/DynamicPhysicalPruningCore/.venv/bin/python -m pytest -q /workspace/DynamicPhysicalPruning/DynamicPhysicalPruningCore/tests/test_hpo.py
/workspace/DynamicPhysicalPruning/DynamicPhysicalPruningCore/.venv/bin/python -m compileall -q /workspace/DynamicPhysicalPruning/DynamicPhysicalPruningCore/src /workspace/DynamicPhysicalPruning/DynamicPhysicalPruningCore/tests /workspace/DynamicPhysicalPruning/DynamicPhysicalPruningCore/examples
```

结果：通过。

```text
7 passed in 1.18s
```

## 本次新增/强化的验证覆盖

- `DPPHybridConv2d.grow_filters()`：验证 Filter 生长后 `optimizer.param_groups` 指向新 `connection_weights`，且 Adam state 迁移到新 Parameter。
- `DPPHybridLinear.grow_connections()` / `grow_neurons()`：验证连接和神经元生长后新 Parameter 进入优化器，避免新生结构冻结。
- `DPPConnectionConv2d` / `DPPHybridConv2d`：验证 `dilation` 前向形状，并对 `groups>1` 显式抛出 `NotImplementedError`。
- `AdaptiveEvolutionScheduler`：验证 `cooldown_epochs` 固定结构，不再与熵门控 Finetuning 混淆。
- `EvolutionManager`：验证旧别名 `unified` 映射到 `dpp_hybrid`，并传递预算化定向灭活、被动死亡、stem/fc 开关配置。
- `EvolutionManager` protection gate：新增测试覆盖 `evolution.enabled=false`、连接/Filter 稀疏度上限、稀疏度冷却缩放、准确率骤降暂停与 evolution patience。
- `DPPHybridConv2d.prune_dead_filters()` / budget-targeted pruning：新增 `min_filters` 下限保护测试，避免局部层被被动死亡剪穿。
- `ConfigValidator`：新增 `evolution.protection.*` 字段类型和范围校验测试。
- `get_default_config()`：验证默认配置来源应为仓库 `configs/base/default.yaml`。
- `AutoHPO`：新增 search-space schema 校验、`base_config + overrides` 生成 `effective_config`、ConfigValidator 前置校验、dict objective 指标提取、失败 trial 审计和全失败 study 报告测试。
- 顶层导入边界：验证无 `torch` 环境下仍可导入并运行 Config/HPO 纯工具测试，模型/训练 API 保留为 `torch` 可用后的完整能力。
- P2 术语治理：新增 `开发过程文档/术语治理清单_2026-06-17.md`，统一 DPPUnit / DPPConnection / DPPHybrid 主口径，清理正式文档、配置、源码注释和默认输出中的旧研究阶段表达。
- 文档资产边界：将过程审查文档从 `docs/` 归档到 `开发过程文档/`，`docs/` 仅保留权威概念、指南和 API 文档。

## 受环境限制未完成的验证

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/workspace/DynamicPhysicalPruning/DynamicPhysicalPruningCore/src python -m pytest -q /workspace/DynamicPhysicalPruning/DynamicPhysicalPruningCore/tests/test_imports_and_config.py /workspace/DynamicPhysicalPruning/DynamicPhysicalPruningCore/tests/test_layers_smoke.py /workspace/DynamicPhysicalPruning/DynamicPhysicalPruningCore/tests/test_evolution_protection.py
```

结果：系统 Python 仍未安装 `pytest`，后续验证改用项目 `.venv`；但 `.venv` 缺少 `torch`，依赖 torch 的测试仍无法执行。

```text
/usr/bin/python: No module named pytest
```

```bash
PYTHONPATH=src python - <<'PY'
import dynamic_physical_pruning
PY
```

结果：该记录来自 P1.5 导入边界修正前。当前已允许 `dynamic_physical_pruning` 的 Config/HPO 纯工具 API 在无 `torch` 环境下导入；但模型、训练、张量前向和完整 DPP 剪枝流程仍需安装 `torch` 后验证。

```text
ModuleNotFoundError: No module named 'torch'
```

## 安装依赖记录

直接安装项目 dev 依赖：

```bash
python -m pip install -e '.[dev]'
```

结果：系统 Python 受 PEP 668 `externally-managed-environment` 保护，拒绝直接安装。

改用项目虚拟环境后执行：

```bash
python -m venv /workspace/DynamicPhysicalPruning/DynamicPhysicalPruningCore/.venv
/workspace/DynamicPhysicalPruning/DynamicPhysicalPruningCore/.venv/bin/python -m pip install -e '/workspace/DynamicPhysicalPruning/DynamicPhysicalPruningCore[dev]'
```

结果：使用阿里云镜像下载完整依赖时，`torch` 触发大量 CUDA/aarch64 大包下载，最终在下载 `nvidia_cusparse` 时超时失败。

```text
pip._vendor.urllib3.exceptions.ReadTimeoutError: HTTPSConnectionPool(host='mirrors.aliyun.com', port=443): Read timed out.
```

随后按“先满足 pytest 验证”的最小范围在 `.venv` 中安装 `pytest`、`PyYAML`、`optuna` 成功。

## 后续完整验证命令

在安装完整依赖后执行：

```bash
cd /workspace/DynamicPhysicalPruning/DynamicPhysicalPruningCore
.venv/bin/python -m pip install -e '.[dev]'
.venv/bin/python -m pytest -q
.venv/bin/python examples/minimal_dpp_hybrid_resnet.py
.venv/bin/python examples/hpo_with_custom_objective.py
```

## 2026-06-17 torch 环境补验

用户完成依赖安装后复验：

```bash
.venv/bin/python - <<'PY'
import torch, torchvision
print(torch.__version__)
print(torch.cuda.is_available())
print(torchvision.__version__)
PY
```

结果：`.venv` 可导入 `torch 2.12.1+cu130` 与 `torchvision 0.27.1+cu130`，`torch.cuda.is_available()` 为 `False`，当前验证在 CPU 上执行。

本轮发现并修复：

- `ConfigLoader()` 默认配置目录多上溯一级，导致从仓库根运行时错误解析到 `/workspace/DynamicPhysicalPruning/configs/base/default.yaml`；已修正为定位 `DynamicPhysicalPruningCore/configs/`。
- `tests/test_imports_and_config.py` 引用的 `configs/experiments/dpp_hybrid_budget_targeted.yaml` 缺失；已补充通用 DPPHybrid 预算化定向灭活模板。
- `examples/hpo_with_custom_objective.py` 传入 `storage=None` 时仍会使用 YAML 中 `study.storage`，而持久化 SQLite 目录不存在会失败；示例已改为显式使用内存 storage。

已执行：

```bash
.venv/bin/python -m pytest -q
```

结果：通过。

```text
24 passed, 1 warning in 6.12s
```

已执行：

```bash
.venv/bin/python examples/minimal_dpp_hybrid_resnet.py
```

结果：通过，输出 DPPHybrid evolve 统计；完整输出较大，运行时保存到工具结果文件。

已执行 ImageFolder smoke：临时构造 `/tmp/dpp_imagefolder_smoke/data/{class_a,class_b}`，每类 4 张 PNG，使用 CPU、`batch_size=2`、`epochs=1`、`evolution.enabled=false` 执行：

```bash
.venv/bin/python examples/image_folder_dpp_hybrid_training.py --config /tmp/dpp_imagefolder_smoke/config.yaml --data-root /tmp/dpp_imagefolder_smoke/data --epochs 1 --batch-size 2 --save-dir /tmp/dpp_imagefolder_smoke/experiments
```

结果：通过，产物目录：`/tmp/dpp_imagefolder_smoke/experiments/image_folder_smoke`。类别顺序输出为 `['class_a', 'class_b']`，训练摘要包含 `experiment_dir` 和 `final_sparsity`。

已执行：

```bash
.venv/bin/python examples/hpo_with_custom_objective.py
```

结果：通过，生成审计产物：

- `experiments/hpo_demo/hpo_report.md`
- `experiments/hpo_demo/hpo_summary.json`
- `experiments/hpo_demo/trials.jsonl`
- `experiments/hpo_demo/trials/trial_0000/*`
- `experiments/hpo_demo/trials/trial_0001/*`
- `experiments/hpo_demo/trials/trial_0002/*`

已执行：

```bash
.venv/bin/python -m compileall -q src tests examples
```

结果：通过，无输出。

## 当前结论

- 仓库结构、配置、文档、示例和测试文件已创建并继续去噪；P2 已完成术语治理与过程文档归档。
- Python 语法级验证通过。
- 本次已补齐核心 P0/P1 问题对应测试，并新增 AutoHPO trial 级审计测试。
- 项目 `.venv` 已可导入 `torch 2.12.1+cu130`、`torchvision 0.27.1+cu130`、`pytest`、`PyYAML`、`optuna`。
- 无 `torch` 环境下的 AutoHPO 专项测试已真实执行通过，不再是 skip。
- 依赖 `torch` 的完整 pytest、最小 DPPHybrid 示例、ImageFolder 下游训练 smoke 和 AutoHPO 示例均已执行通过。
- 当前验证使用 CPU；CUDA 不可用，因此 GPU/CUDA 性能与显存行为未验证。
