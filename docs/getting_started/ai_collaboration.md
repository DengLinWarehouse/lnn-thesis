## 与 AI 协同完善本项目文档（建议流程）

本项目的目标是“论文级可复现实验工程”，与 AI 工具协同时建议遵循：

- **先给结构，再给细节**：先让 AI 理解目录、入口、配置系统，再讨论某个机制
- **以配置为实验事实来源**：论文实验配置以 `src/configs/experiments/*.yaml` 为准
- **以问题记录为工程事实来源**：实现踩坑与修复以 `docs/问题记录与解决方案.md` 为准

---

## 推荐提供给 AI 的最小上下文包

- `README.md`
- `docs/index.md`
- `docs/架构梳理.md`
- `docs/问题记录与解决方案.md`
- `src/configs/_base_/default.yaml`
- `src/configs/experiments/`（你本次要复现/对比的那几份 YAML）

---

## 推荐的提问模板

### 1) 让 AI 补齐概念文档

“请基于 `DynamicPhysicalSparsity/docs/` 的表述风格，为 CT 工程写一份 `docs/concepts/overview.md`。要求：解释物理剪枝/生长、优化器状态迁移、三阶段调度、统一进化顺序，并指出本工程对应实现位置（只写路径，不贴大段代码）。”

### 2) 让 AI 生成实验复现协议

“请根据 `LNN_实验操作指南.md` 的结构，为 CT 工程写 `docs/tutorials/experiment_protocol.md`，输出：实验分组（base/life/sparse/unified/budget-targeted）、每组命令、必须记录的指标字段、产出图表清单、失败排查清单。”

### 3) 让 AI 从问题记录提炼‘最佳实践’

“请阅读 `docs/问题记录与解决方案.md` 和 `docs/问题修复记录.md`，提炼 10 条最佳实践，写入 `docs/concepts/best_practices.md`，每条包含：症状→原因→规避方式→推荐配置参数。”

