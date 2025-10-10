# 🏗️ Surgery模块重构目录

**状态**：Phase 1 - 结构创建中  
**日期**：2025-10-10  
**分支**：refactor-phase1-surgery

---

## 📁 目录结构

```
life_NN/surgery/
├── core/                    # 核心手术操作
│   ├── neuron_operations.py        # 神经元基础操作
│   ├── dimension_synchronizer.py   # 八重同步机制
│   ├── importance_evaluator.py     # 重要性评估
│   ├── surgery_validator.py        # 操作验证
│   ├── surgery_executor.py         # 统一执行器
│   ├── surgery_reporter.py         # 报告生成
│   └── __init__.py                 # 模块导出
│
├── depth_adjustment/        # 深度调整功能
│   ├── health_evaluator.py         # 健康评估（合并3文件）
│   ├── insertion_strategy.py       # 插入策略（合并3文件）
│   ├── layer_factory.py            # 层工厂（合并3文件）
│   ├── coordinator.py              # 主协调器
│   ├── safety_monitor.py           # 安全监控
│   ├── performance_tracker.py      # 性能追踪
│   └── __init__.py
│
├── lifecycle/               # 层级生命周期管理
│   ├── lifecycle_manager.py        # 生命周期管理器
│   ├── birth_manager.py            # 出生管理
│   ├── death_manager.py            # 死亡管理
│   ├── dependency_graph.py         # 依赖图管理
│   └── __init__.py
│
└── balanced_growth/         # 平衡增长策略
    ├── growth_coordinator.py       # 增长协调器
    ├── depth_priority.py           # 深度优先策略
    ├── growth_manager.py           # 增长管理器
    └── __init__.py
```

---

## 🎯 重构目标

| 指标 | 重构前 | 目标值 | 改善 |
|------|--------|--------|------|
| **文件数** | 76个 | 36个 | ↓53% |
| **目录深度** | 7层 | 3层 | ↓57% |
| **Import依赖** | 389个 | <90个 | ↓77% |
| **最大文件行数** | 1317行 | ≤200行 | ↓85% |

---

## 📋 当前进度

### Phase 1 - Step 1: 创建目录结构 ✅
- [x] 创建重构分支
- [x] 创建surgery/目录
- [x] 创建4个子目录
- [x] 创建README说明

### Phase 1 - Step 2: 文件迁移（待确认）
- [ ] 拆分neuron_surgery.py（1317行→7文件）
- [ ] 合并health_evaluator（3→1文件）
- [ ] 合并insertion_finder（3→1文件）
- [ ] 合并layer_factory（3→1文件）
- [ ] 更新所有import路径
- [ ] 运行测试验证

---

## 📚 相关文档

- [重构规范书](../../docs/records/REFACTOR_SPEC.md)
- [设计决策](../../docs/records/DECISIONS.md)
- [迁移指南](../../docs/records/MIGRATION_GUIDE.md)

---

**下一步**：等待用户确认后，开始实际的文件迁移工作。

最后更新：2025-10-10

