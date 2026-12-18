## 入口脚本与配置参考

本页用于快速回答两个问题：

1) “我应该用哪个入口跑实验？”  
2) “实验配置字段在哪里改？”

---

## 1. 入口脚本选择

### A) `src/train.py`（推荐：论文复现/消融）

- **优势**：YAML 配置继承 + 覆盖参数，实验可版本化、可审计
- **输入**：`src/configs/experiments/*.yaml`
- **适用**：对比实验、消融实验、超参数扫描

命令示例：

```bash
cd src
python train.py --config configs/experiments/unified_budget_targeted.yaml
```

### B) `src/main.py`（推荐：演示/快速跑通）

- **优势**：命令更直观，支持 `train/predict/compare/visualize`
- **适用**：给人展示功能、做端到端演示、快速对比

---

## 2. 配置文件入口

### 默认配置根

- `src/configs/_base_/default.yaml`

字段解释见：`config_fields.md`

### 实验配置（你应该直接用这些）

- `src/configs/experiments/`

建议：每次论文实验对应一个 YAML 文件，避免“改代码/改命令行”导致不可追溯。

---

## 3. 三种策略的配置命名约定

本工程在配置中使用：

- `FilterLifeResNet50/101`：对应 **Life（神经元级）**
- `ConnectionLifeResNet50/101`：对应 **Sparse（连接级）**
- `UnifiedLifeResNet50/101`：对应 **Unified（统一融合）**

> 这是一种“面向配置语义”的命名；具体实现最终映射到 `src/models/lnn/networks/` 下的三套网络。

