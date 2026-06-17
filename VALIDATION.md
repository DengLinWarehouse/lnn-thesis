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

结果：测试集合被跳过。

```text
1 skipped in 0.44s
```

原因：`tests/test_hpo.py` 为避免缺少 `torch` 时导入包失败，使用 `pytest.importorskip("torch")`；当前 `.venv` 未安装 `torch`。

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

结果：当前容器未安装 `torch`，因此无法进行包导入和张量前向 smoke test。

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

## 当前结论

- 仓库结构、配置、文档、示例和测试文件已创建并继续去噪。
- Python 语法级验证通过。
- 本次已补齐核心 P0/P1 问题对应测试，并新增 AutoHPO trial 级审计测试。
- 项目 `.venv` 已成功安装 `pytest`、`PyYAML`、`optuna`，但完整 dev 依赖安装因 `torch` / CUDA 大包下载超时未完成。
- 依赖 `torch` 的包导入、层级 smoke、完整 pytest 与示例运行仍需在完整依赖安装成功后继续。
