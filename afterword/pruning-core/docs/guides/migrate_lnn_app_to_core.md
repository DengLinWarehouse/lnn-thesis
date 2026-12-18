# 从 LNN 应用工程迁移到 Dynamic Physical Pruning Core

本文说明如何把 `Pneumonia_CT_image_recognition_based_on_LNN_ResNet` 中的 LNN 算法实现逐步替换为 `DynamicPhysicalPruningCore` 提供的通用 DPP API。

迁移目标不是把肺炎影像工程整体搬进 Core，而是让应用工程停止维护第二份算法核心：

- Core 负责动态物理剪枝算法、参考网络、调度、训练辅助、配置/HPO 与通用监控；
- 应用工程继续负责数据集、论文实验配置、推理服务、前端演示、分析脚本与领域文档。

## 1. 术语与类名映射

| 应用工程旧口径 | Core 新口径 | 说明 |
| --- | --- | --- |
| `Life*` | `DPPUnit*` | Filter / Neuron 级动态物理剪枝 |
| `SparseLife*` | `DPPConnection*` | Connection 级动态物理稀疏 |
| `UnifiedLife*` | `DPPHybrid*` | Filter + Connection 双粒度动态物理剪枝 |
| `LNNTrainer` | `DynamicPruningTrainer` | 通用 DPP 训练器 |
| `LNNVisualizer` | `DynamicPruningVisualizer` | 通用 DPP 可视化工具 |
| `UnifiedEvolutionWrapper` | `DPPHybridEvolutionWrapper` | 双粒度进化包装器 |

## 2. 常见 import 替换

### 2.1 网络级替换

```python
# 旧：应用工程内置实现
from models.lnn import LifeResNet50, SparseLifeResNet50, UnifiedLifeResNet50

# 新：Core 通用实现
from dynamic_physical_pruning import (
    DPPUnitResNet50,
    DPPConnectionResNet50,
    DPPHybridResNet50,
)
```

对应关系：

| 旧 import | 新 import |
| --- | --- |
| `LifeResNet50` | `DPPUnitResNet50` |
| `LifeResNet101` | `DPPUnitResNet101` |
| `SparseLifeResNet50` | `DPPConnectionResNet50` |
| `SparseLifeResNet101` | `DPPConnectionResNet101` |
| `UnifiedLifeResNet50` | `DPPHybridResNet50` |
| `UnifiedLifeResNet101` | `DPPHybridResNet101` |

### 2.2 层级替换

```python
# 旧：Life / SparseLife / UnifiedLife
from models.lnn.core import LifeConv2d, SparseLifeConv2d, UnifiedLifeConv2d

# 新：DPPUnit / DPPConnection / DPPHybrid
from dynamic_physical_pruning import DPPUnitConv2d, DPPConnectionConv2d, DPPHybridConv2d
```

| 旧类名 | 新类名 |
| --- | --- |
| `LifeConv2d` | `DPPUnitConv2d` |
| `LifeLinear` | `DPPUnitLinear` |
| `LifeBatchNorm2d` | `DPPUnitBatchNorm2d` |
| `LifeAdapter` | `DPPUnitAdapter` |
| `SparseLifeConv2d` | `DPPConnectionConv2d` |
| `SparseLifeLinear` | `DPPConnectionLinear` |
| `SparseLifeBatchNorm2d` | `DPPConnectionBatchNorm2d` |
| `SparseLifeAdapter` | `DPPConnectionAdapter` |
| `UnifiedLifeConv2d` | `DPPHybridConv2d` |
| `UnifiedLifeLinear` | `DPPHybridLinear` |
| `UnifiedLifeBatchNorm2d` | `DPPHybridBatchNorm2d` |
| `UnifiedLifeAdapter` | `DPPHybridAdapter` |

## 3. 训练入口迁移建议

应用工程原入口通常是：

```bash
cd Pneumonia_CT_image_recognition_based_on_LNN_ResNet/src
python train.py --config configs/experiments/unified_budget_targeted.yaml
```

迁移后建议保留应用工程的 `src/train.py` 作为领域入口，但内部不再直接 import `src/models/lnn`，而是依赖 Core：

```python
from dynamic_physical_pruning import (
    ConfigLoader,
    ConfigValidator,
    DPPHybridResNet50,
    AdaptiveEvolutionScheduler,
    DynamicPruningTrainer,
)
```

推荐分工：

1. 应用工程 `src/train.py` 负责读取肺炎影像数据、类别映射、论文实验 YAML 与输出目录；
2. Core `DynamicPruningTrainer` 负责训练循环、进化调度、结构演化和实验记录；
3. 应用工程仅保存领域相关结果，例如混淆矩阵、医学标签、论文图表和前端需要的 checkpoint。

## 4. 配置字段迁移

Core 默认配置位于：

```text
<CORE_ROOT>/configs/base/default.yaml
```

应用工程配置不要整体搬进 Core。建议迁移时只复用算法字段，把领域字段留在应用工程。

### 4.1 可迁入 Core 或对齐 Core 的字段

| 配置区域 | 建议 |
| --- | --- |
| `model.type` | 使用 `DPPUnitResNet50` / `DPPConnectionResNet50` / `DPPHybridResNet50` |
| `model.in_channels` | 保留，医学影像 RGB 输入通常为 `3` |
| `data.num_classes` | 应用工程传入，肺炎任务通常为 `3` |
| `training.epochs` | 可直接映射 |
| `training.optimizer.lr` | 可直接映射 |
| `training.warmup.epochs` | 可直接映射到 `AdaptiveEvolutionScheduler` |
| `training.cooldown.epochs` | 可直接映射到 `AdaptiveEvolutionScheduler` |
| `evolution.pruning.connection_ratio` | 可直接映射 |
| `evolution.growth.connection_ratio` | 可直接映射 |
| `evolution.growth.filter_ratio` | 可直接映射 |
| `evolution.passive_death.enabled` | 可直接映射 |
| `evolution.budget_targeted.*` | 可直接映射 |
| `evolution.protection.*` | 可直接映射 |

### 4.2 应留在应用工程的字段

| 字段类型 | 原因 |
| --- | --- |
| 肺炎 CT 数据路径 | 领域数据资产，不属于通用算法库 |
| `COVID` / `NORMAL` / `Viral_Pneumonia` 类别映射 | 领域标签，不属于 Core |
| 论文实验名称和表格编号 | 论文工程资产，不属于 Core |
| 前端展示标签、颜色、接口配置 | 演示系统资产，不属于 Core |
| 服务器路径、下载脚本、数据 zip 处理 | 部署环境资产，不属于 Core |

## 5. 兼容层使用边界

Core 提供 `dynamic_physical_pruning.compat`，可作为短期过渡：

```python
from dynamic_physical_pruning.compat import UnifiedLifeResNet50
```

但兼容层只适合降低迁移初期的改动量，不建议作为长期主接口。新代码应直接使用 `DPP*` 命名，避免论文、配置和代码继续混用两套术语。

当前兼容层主要覆盖网络、层和 block；高层旧名如 `LNNTrainer`、`LNNVisualizer`、`UnifiedEvolutionWrapper` 不应默认假设可用，迁移时应改为：

| 旧高层 API | 新高层 API |
| --- | --- |
| `LNNTrainer` | `DynamicPruningTrainer` |
| `LNNVisualizer` | `DynamicPruningVisualizer` |
| `UnifiedEvolutionWrapper` | `DPPHybridEvolutionWrapper` |

## 6. 迁移步骤

### 阶段 A：只替换 import，不改变实验语义

1. 在应用工程中安装 Core：

   ```bash
   cd <CORE_ROOT>
   .venv/bin/python -m pip install -e .
   ```

2. 在应用工程训练入口中将 `models.lnn` import 替换为 `dynamic_physical_pruning` import；
3. 保持原数据加载、指标、输出目录不变；
4. 先关闭结构进化，验证普通 forward / train loop 是否正常。

### 阶段 B：接入 DPP 进化闭环

1. 启用 `attach_importance_hooks()`；
2. 使用 `AdaptiveEvolutionScheduler` 或 `DynamicPruningTrainer`；
3. 打开保守进化配置：

   ```yaml
   evolution:
     pruning:
       connection_ratio: 0.02
     growth:
       connection_ratio: 0.01
       filter_ratio: 0.01
     protection:
       max_connection_sparsity: 0.35
       max_filter_sparsity: 0.20
       min_filters: 4
   ```

4. 跑 dummy dataset 或小样本 1 epoch；
5. 检查进化事件、稀疏度、optimizer state 和 checkpoint。

### 阶段 C：替换应用工程内置 LNN 实现

1. 将 `src/models/lnn` 标记为 legacy 或删除；
2. 所有训练、推理和分析入口统一依赖 Core；
3. 更新文档中的策略术语；
4. 保留一份迁移验证记录，说明旧实验配置如何映射到新 Core 配置。

## 7. 验收标准

迁移完成前至少需要通过以下检查：

- `DPPUnitResNet50`、`DPPConnectionResNet50`、`DPPHybridResNet50` 均能 forward；
- 每类模型至少完成一次 `evolve()` 后继续 forward；
- optimizer `param_groups` 在剪枝/生长后仍指向当前 Parameter；
- dummy dataset 1 epoch 训练通过；
- checkpoint 可保存、加载并继续推理；
- 关闭进化时训练行为与普通训练路径一致；
- 肺炎影像应用的 `class_to_idx` 与推理端中文标签映射一致；
- 应用工程不再从 `src/models/lnn` 导入核心算法类。

## 8. 不建议迁入 Core 的内容

以下内容应保留在 `Pneumonia_CT_image_recognition_based_on_LNN_ResNet` 或单独归档，不建议进入 Core：

- `frontend/` Next.js 前端；
- `frontend/server/` FastAPI 推理服务；
- `analysis_toolkit/` 论文分析脚本；
- `参考文献/` PDF；
- `LNN_实验指南.md`、`论文任务计划表.md` 等应用/论文过程资产；
- 肺炎 CT 数据下载、服务器路径和具体 checkpoint。

Core 只保留可复用能力，应用工程保留领域任务资产。这样可以避免 Core 再次退化成单一论文项目的代码合集。
