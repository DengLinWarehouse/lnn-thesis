# LNN 文档

欢迎阅读 Life Neural Network（生命神经网络）文档！

---

## 快速链接

### 入门指南
- [安装指南](getting_started/installation-zh.md) - 环境配置与依赖要求
- [快速入门](getting_started/quickstart-zh.md) - 5分钟上手教程
- [集成指南](getting_started/integration_guide-zh.md) - LNN 三大法则

### 核心概念
- [架构概览](concepts/overview-zh.md) - 系统架构
- [数学基础](concepts/mathematical_foundations-zh.md) - 理论与公式
- [高级优化](concepts/advanced_optimization-zh.md) - 优化器策略
- [术语表](concepts/glossary-zh.md) - 术语参考

### 教程
- [ResNet 训练](tutorials/resnet_training-zh.md) - 完整的 ResNet 示例
- [实验指南](tutorials/experiments_guide-zh.md) - 运行实验

### API 参考
- [API 索引](api_reference/index-zh.md) - 完整的 API 文档
- [模块](api_reference/modules-zh.md) - 层定义
- [训练](api_reference/training-zh.md) - EvolutionaryOptimizer
- [引擎](api_reference/engine-zh.md) - 调度器与检查点
- [监控](api_reference/monitoring-zh.md) - 健康度指标

---

## 什么是 LNN？

LNN 是一个用于**动态物理稀疏性**的 PyTorch 框架。与使用掩码的传统剪枝方法不同，LNN 通过重塑权重张量来物理移除神经元，从而实现真正的内存节省。

```
传统剪枝:  Weight[100, 100] + Mask → 仍然占用 10,000 个权重的内存
LNN 物理剪枝: Weight[100, 100] → Weight[70, 80] → 内存中仅有 5,600 个权重！
```

## 核心特性

| 特性 | 描述 |
|---------|-------------|
| **物理剪枝** | 通过重塑张量真正移除神经元 |
| **状态迁移** | 无缝处理优化器动量/方差 |
| **Fisher 评分** | 基于重要性的智能剪枝 |
| **有丝分裂** | 带对称扰动的神经元再生 |
| **级联同步** | 多层依赖处理 |
| **ResNet 支持** | ResNet-18/34，必须使用适配器 |
| **健康监控** | THS、DHI、梯度流分析 |

## 快速开始

```python
from lnn import LifeLinear, LifeResNet, EvolutionaryOptimizer

# 创建具有动态稀疏层的模型
model = LifeResNet(num_classes=10, depth=18)

# 包装优化器以实现自动状态迁移
optimizer = torch.optim.Adam(model.parameters())
evo = EvolutionaryOptimizer(optimizer, model)

# 构建依赖链（ResNet 必需）
model.build_chain(evo)

# 带周期性手术的训练
evo.attach_hooks()
for epoch in range(100):
    train_epoch(...)
    evo.prune_global(prune_ratio=0.1)  # 物理剪枝
```

## 文档结构

```
docs/
├── getting_started/
│   ├── installation.md           # 安装指南
│   ├── quickstart.md             # 5分钟入门
│   └── integration_guide.md      # LNN 三大法则
├── concepts/
│   ├── overview.md               # 架构
│   ├── mathematical_foundations.md # 理论
│   ├── advanced_optimization.md  # 策略
│   └── glossary.md               # 术语表
├── tutorials/
│   ├── resnet_training.md        # ResNet 指南
│   └── experiments_guide.md      # 实验指南
├── api_reference/
│   ├── index.md                  # API 概览
│   ├── modules.md                # 层 API
│   ├── training.md               # 训练 API
│   ├── engine.md                 # 引擎 API
│   └── monitoring.md             # 监控 API
└── research/                     # 研究笔记
```

---

## 版本

**当前版本: 2.5.0**

请参阅 [CHANGELOG](../CHANGELOG.md) 了解版本历史。

