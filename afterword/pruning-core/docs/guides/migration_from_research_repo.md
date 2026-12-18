# 从研究工程到核心库的整理说明

本仓库不是对原肺炎影像 ResNet 工程的复制或搬运，而是对其中已经验证的核心技术进行抽象整理。

## 保留内容

保留的代码能力：

- `core/`：DPPUnit、DPPConnection、DPPHybrid 可进化层；
- `blocks/`：三类 Bottleneck 参考实现；
- `networks/`：三类 ResNet 参考网络；
- `schedulers/`：自适应三阶段进化调度器；
- `monitoring/`：拓扑、梯度、有丝分裂、层耦合监控；
- `training/`：通用训练辅助和进化数据收集；
- `visualization/`：实验可视化；
- `config_loader / config_validator`：YAML 配置加载与验证；
- `hpo.py`：模型无关 AutoHPO API。

保留的文档内容：

- 动态物理剪枝方法论；
- 三种进化策略；
- 三阶段调度；
- DPPHybrid 失败根因和预算化定向灭活；
- AutoHPO 设计；
- 新模型迁移指南。

## 删除或不迁移内容

以下内容没有进入新仓库：

- 肺炎 CT/胸片数据集路径和下载逻辑；
- 论文过程计划表、服务器推荐、参考 PDF；
- Next.js + FastAPI 前端演示；
- 旧 `src/main.py` 入口；
- 旧 `training/lnn_trainer.py` 风格配置依赖；
- 项目特定分析报告脚本；
- 大量历史问题记录原文；
- 权重、实验输出、analysis cache。

原因：这些内容属于具体研究项目或历史过程材料，不应污染可复用核心库。

## 整理时做过的关键改动

1. 包名从项目内 `models.lnn` 抽象为 `dynamic_physical_pruning`。
2. 文档从论文任务语境改写为通用方法论语境。
3. 配置模板去掉肺炎数据集默认值，改为 generic image folder。
4. AutoHPO 从子进程绑定训练脚本改为注入式 objective API。
5. 修正 DPPHybrid 单层 evolve 中的未定义变量风险。
6. 修正 DPPHybrid 生长时新 Parameter 未替换 optimizer param_groups 的风险。

## 后续维护原则

- 新仓库只放可复用算法核心；
- 具体任务数据、前端、论文、业务文档放在应用仓库；
- 新增模型适配时，优先写成 examples 或 adapters，不污染 core；
- 所有结构手术必须有测试覆盖 optimizer 状态迁移。
