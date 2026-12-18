# 文档首页（CT 工程）

本目录是 **“基于 ResNet 的肺炎影像识别（LNN 工程化应用）”** 的文档入口。文档目标是：

- **可复现**：任何人按步骤能复现实验与结果
- **可解释**：关键机制（物理剪枝/生长、统一进化、调度器、被动死亡等）与实现位置能对上
- **可维护**：问题记录、设计决策、配置体系完整，方便持续迭代与论文写作

> 本文档体系以 `DynamicPhysicalSparsity/docs/` 为“原型规范来源”，并把与医学任务相关的工程细节落在本项目。

---

## 推荐阅读路径

1. `../README.md`：项目入口与目录导航
2. `getting_started/quickstart.md`：用 YAML 跑通第一个可复现实验
3. `concepts/overview.md`：LNN 核心概念（物理稀疏/优化器迁移/三阶段调度/统一进化）
4. `tutorials/experiment_protocol.md`：实验复现协议（记录什么、怎么对比、如何产出图表/表格）
5. `concepts/unified_evolution_failure_analysis.md`：统一级“效果不佳”的根因与改进思路（对齐原型经验）

---

## 文档结构

```
docs/
├── index.md
├── getting_started/        # 安装、快速上手、AI协同
├── concepts/               # 核心原理、设计决策、关键机制
├── tutorials/              # 复现实验流程与消融指南
└── api_reference/          # 入口脚本与配置字段参考
```

---

## 文档导航（建议从这里点进去）

### getting_started

- `getting_started/quickstart.md`：第一个可复现实验
- `getting_started/ai_collaboration.md`：与 AI 协同补文档/写论文的建议流程

### concepts

- `concepts/overview.md`：核心概念总览
- `concepts/optimizer_state_migration.md`：优化器状态迁移与愈合期
- `concepts/scheduler_and_phases.md`：三阶段调度与配置字段对照
- `concepts/unified_evolution_failure_analysis.md`：统一级进化失效分析摘要
- `concepts/strategy_definitions.md`：策略定义与术语口径（Base/Life/Sparse/Unified/FA）
- `concepts/dataset_and_splits.md`：数据集、划分与类别映射（必须记录的实验事实）
- `concepts/metrics_and_logging.md`：指标口径与记录规范（论文复现必备）
- `concepts/best_practices.md`：最佳实践清单（从问题记录提炼）

### tutorials

- `tutorials/experiment_protocol.md`：实验复现协议
- `tutorials/ablation_guide.md`：消融实验指南
- `tutorials/report_generation.md`：论文图表/表格产出指南
- `tutorials/pruning_heatmap.md`：物理剪枝热力图与一致性验证

### api_reference

- `api_reference/entrypoints.md`：入口脚本选择与配置入口
- `api_reference/config_fields.md`：配置字段参考（对齐 `default.yaml`）
- `api_reference/experiment_configs.md`：实验配置清单（对齐 `configs/experiments/`）

---

## 现有文档（纳入统一导航）

- **配置系统**
  - `配置系统操作指南.md`
  - `YAML配置系统规划书.md`
- **实验与调优**
  - `../LNN_实验指南.md`
  - `../LNN_调优手册.md`
  - `LNN_统一进化效果不佳根因分析与改进方案.md`
- **问题与修复记录**
  - `问题记录与解决方案.md`
  - `问题修复记录.md`
  - `架构梳理.md`


