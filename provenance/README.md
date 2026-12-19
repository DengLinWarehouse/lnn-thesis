# 这些历史从哪里来

[查看全部提交](../journey/history.md) · [下载逐提交映射表](commit-map.tsv) · [分阶段阅读](../journey/milestones.md)

公开仓包含五个独立 Git 根的 91 个派生提交。保留一对一关系、作者时间、提交时间和父子关系，替换身份字段并移除私人材料。映射表左侧是原提交的七位短号，右侧是当前公开版本的完整 SHA。原始对象和完整对照由作者离线保存。空差异和极短的旧标题也保留，以免改变提交图。

| 简称 | 原工程 | 研发提交 | 用途 |
|---|---|---:|---|
| life | LifeNeuralNetwork | 63 | 构想与多分支探索 |
| sparsity | DynamicPhysicalSparsity | 6 | 复杂拓扑和连接级原型 |
| lnn | LNN | 2 | 并行的神经元级实验 |
| app | Pneumonia_CT_image_recognition_based_on_LNN_ResNet | 17 | 识别应用和对照配置 |
| core | DynamicPhysicalPruningCore | 3 | 后期通用化 |

## 8 个原分支与 1 个原标签

分支和标签均加上来源前缀。Life 的原 main 只覆盖 32 次提交，最后一条实验分支包含整段 63 次提交的历史。原标签和该分支指向同一版本。

| 类型 | 新名称 | 末端 |
|---|---|---|
| 分支 | `archive/life/main` | [f48241334d](https://github.com/DengLinWarehouse/lnn-thesis/commit/f48241334df391ddd183cb1e6604baa207dd45db) |
| 分支 | `archive/life/refactor/surgery-flattening-phase1` | [1e5a41d250](https://github.com/DengLinWarehouse/lnn-thesis/commit/1e5a41d2506e54cd5c5ad566a188f0a5bdd48e76) |
| 分支 | `archive/life/生命神经网络-层级-进化` | [6dbadfd84e](https://github.com/DengLinWarehouse/lnn-thesis/commit/6dbadfd84e47a171e4467e771735395f0fe90ced) |
| 分支 | `archive/life/生命神经网络-网络分支-进化` | [86323dc129](https://github.com/DengLinWarehouse/lnn-thesis/commit/86323dc129d5d6e9d1c87321129551010ca0c1e6) |
| 标签 | `archive/life/v4.0-before-surgery-refactor-2025-10-10` | [1e5a41d250](https://github.com/DengLinWarehouse/lnn-thesis/commit/1e5a41d2506e54cd5c5ad566a188f0a5bdd48e76) |
| 分支 | `archive/sparsity/main` | [167db33e2e](https://github.com/DengLinWarehouse/lnn-thesis/commit/167db33e2e4a0e1d811d7ca99782e0ed32bf46c5) |
| 分支 | `archive/lnn/main` | [7c6266d949](https://github.com/DengLinWarehouse/lnn-thesis/commit/7c6266d94916ebfb2f1fa7f449b47e730885b776) |
| 分支 | `archive/app/main` | [8b2e96f6d7](https://github.com/DengLinWarehouse/lnn-thesis/commit/8b2e96f6d7cdd3cb77c909f4994a13e76640210d) |
| 分支 | `archive/core/main` | [e8b64618bb](https://github.com/DengLinWarehouse/lnn-thesis/commit/e8b64618bb9fa5d9c3b0185b1bd28d3bc9dcdab9) |

## 两条阅读路线

用 `git log --first-parent --reverse --oneline main` 看按时间整理的章节。用 `git log --graph --oneline --all --decorate` 展开历史。整理提交使用实际整理时间，每次合并的第二父提交是当时的研发节点。跨仓的时间接续来自文档和内容对照，各仓之间没有虚构原始父子关系。

## 发布处理

公开版保留技术讨论、自述、问题记录和能公开的逐次改动。排除了开题与论文草稿、论文计划原件、参考文献 PDF、个人提示词、备份、缓存和旧自动化工作流等。历史记录中提到的部分文件因而不随公开版分发。旧文档可能使用旧仓链接和当时的术语。改写了个人标识、本机路径和历史数据镜像，清空笔记本输出，更新原创核心包的许可字段，随应用和通用库保留迁入组件的 MIT 声明。旧提交中的 AI 协作信息保留角色说明。后期作者自述与阶段导读经过 AI 辅助整理，按补记处理。

论文写作和答辩材料另有一次独立的 Git 快照，原件仅在私有档案中保留。公开版提供[根据快照重新整理的研究过程](../journey/04-evidence.md)，不发布原始附件，也不把这份补记算作当年的研发提交。混合提示词库没有并入。最终实验原始输出由作者删除。仓库中没有为填补空缺而生成的实验结果。
