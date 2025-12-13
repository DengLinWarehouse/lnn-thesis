# 实验指南

运行 LNN 实验和复现结果的分步指南。

---

## 实验路线图

| 实验 | 目的 | 时间 | 难度 |
|------------|---------|------|------------|
| 阶段 1 | 验证监控（Fisher、梯度） | 5 分钟 | ⭐ |
| 阶段 2 | 验证有丝分裂和分化 | 10 分钟 | ⭐⭐ |
| 阶段 3 | 完整 ResNet 训练 + RCC 分析 | 30-60 分钟 | ⭐⭐⭐ |
| 基线 | 生成对比图表 | 60+ 分钟 | ⭐⭐ |

---

## 阶段 1: 基础监控验证

**目标**: 验证 Fisher 信息和梯度流监控正常工作。

### 运行实验

```bash
cd LNN
conda activate life_nn
python examples/mnist_basic.py
```

### 预期输出

```
Epoch 0 | Loss: 2.3xxx | Acc: 10.xx% | Params: xxx,xxx
[Surgery] Pruned: 20, Grown: 0
Epoch 1 | Loss: 0.5xxx | Acc: 85.xx% | Params: xxx,xxx
...
```

### 需要验证的内容

1. ✅ 训练后 Fisher 分数非零
2. ✅ 剪枝减少参数数量
3. ✅ 手术后准确率保持稳定

### 故障排除

| 问题 | 解决方案 |
|-------|----------|
| Fisher 分数 = 0 | 确保 `model.train()` 且梯度流动 |
| 没有剪枝 | 检查是否在预热阶段 |
| 准确率下降 | 降低 `prune_rate` |

---

## 阶段 2: 有丝分裂验证

**目标**: 验证神经元分裂（有丝分裂）和分化跟踪。

### 设置

```python
from lnn import LifeLinear, EvolutionaryOptimizer, MitosisTracker

model = SimpleModel()
evo = EvolutionaryOptimizer(optimizer, model)

# 设置有丝分裂跟踪
tracker = MitosisTracker(dhi_threshold_fail=0.4, track_duration=200)
tracker.register_hooks(model)
evo.set_mitosis_tracker(tracker)
```

### 运行生长

```python
# 通过有丝分裂生长神经元
grow_stats = evo.grow_global(grow_ratio=0.1, max_neurons=256)
print(f"生长了 {grow_stats['total_grown']} 个神经元")

# 随时间跟踪分化
for epoch in range(10):
    train_epoch(...)
    
    # 更新跟踪器
    tracker.enable_caching()
    with torch.no_grad():
        model(sample_batch)
    tracker.update(model, evo.life_layers, evo.evaluators)
    tracker.disable_caching()
    
    tracker.print_report()
```

### 预期结果

- 父子对之间的余弦相似度应该随时间**下降**
- DHI 应该**增加**（成功时接近 0.7+）
- 失败的对被添加到黑名单

### 解读 DHI

| DHI 值 | 状态 | 动作 |
|-----------|--------|--------|
| > 0.7 | 成功 | 神经元已分化 |
| 0.4 - 0.7 | 进行中 | 继续跟踪 |
| < 0.4 | 失败 | 添加到剪枝黑名单 |

---

## 阶段 3: 完整 ResNet 训练

**目标**: 在 CIFAR-10 上使用完整进化周期训练 LifeResNet。

### 运行

```bash
python examples/cifar_resnet.py
```

### 配置

```python
CONFIG = {
    'epochs': 50,
    'batch_size': 128,
    'lr': 0.1,
    
    # 进化
    'warmup_epochs': 3,
    'cooldown_epochs': 5,
    'surgery_interval_steps': 200,
    'prune_rate': 0.1,
    'grow_rate': 0.05,
    'max_neurons': 512,
}
```

### 预期结果

| 指标 | 目标 |
|--------|--------|
| 最终准确率 | > 90% |
| 参数减少 | 30-50% |
| THS（拓扑健康） | > 0.5 |

### 训练期间监控

```python
from lnn import TopologyMetricsCalculator, GradientFlowMonitor, LayerCouplingAnalyzer

# 设置监控器
metrics = TopologyMetricsCalculator(life_layers, enable_multiscale=True)
grad_monitor = GradientFlowMonitor(model)
rcc = LayerCouplingAnalyzer(model)
rcc.register_hooks()

# 训练期间
for epoch in range(epochs):
    train_epoch(...)
    
    # 计算指标
    entropy = metrics.compute_fisher_entropy()
    min_grad = grad_monitor.get_min_gradient_flow()
    ths = metrics.compute_topology_health_score(min_grad)
    
    print(f"Epoch {epoch}: Entropy={entropy:.4f}, THS={ths:.4f}")
    
    # 定期 RCC 报告
    if epoch % 10 == 0:
        rcc.print_report()
```

### 健康训练指标

| 指标 | 健康范围 | 警告信号 |
|--------|---------------|---------------|
| Fisher 熵 | 0.4 - 0.7 | < 0.3（过于稀疏）或 > 0.8（冗余） |
| THS | > 0.5 | < 0.4 表示结构问题 |
| 梯度流 | > 1e-4 | < 1e-6 表示梯度消失 |
| FSR（每层） | 0.5 - 2.0 | < 0.1（衰减）或 > 10（爆炸） |

---

## 阶段 4: 基线对比

**目标**: 生成发表质量的对比图表。

### 实验设置

```python
experiments = {
    'Static': {
        'model': StandardResNet,
        'pruning': False,
        'growth': False,
    },
    'Mask Pruning': {
        'model': StandardResNet,
        'pruning': True,  # 基于掩码
        'growth': False,
    },
    'LNN': {
        'model': LifeResNet,
        'pruning': True,   # 物理
        'growth': True,    # 有丝分裂
    },
}
```

### 运行对比

```python
from lnn import LNNVisualizer

# 运行所有实验后
viz = LNNVisualizer()

# 对比图
viz.plot_comparison({
    'LNN': 'results/lnn/training_log.csv',
    'Static': 'results/static/training_log.csv',
    'Mask Pruning': 'results/mask/training_log.csv',
}, metric='val_acc', save_path='comparison_accuracy.png')

# 参数演化
viz.plot_parameter_evolution('results/lnn/training_log.csv', 
                              save_path='param_evolution.png')

# 拓扑健康仪表板
viz.plot_topology_health_dashboard('results/lnn/training_log.csv',
                                    save_path='topology_dashboard.png')
```

### 预期对比结果

| 方法 | 最终准确率 | 参数量 | 内存 |
|--------|-----------|------------|--------|
| Static | 95.2% | 11.2M | 100% |
| Mask Pruning | 94.8% | 11.2M (5.6M 活跃) | 100% |
| **LNN** | 94.5-95.5% | 4-6M | **40-60%** |

关键洞察: LNN 以**真正的**内存减少达到相似准确率。

---

## 超参数调优指南

### 推荐起点

| 参数 | MNIST | CIFAR-10 | ImageNet |
|-----------|-------|----------|----------|
| `prune_rate` | 0.1 | 0.05-0.1 | 0.03-0.05 |
| `grow_rate` | 0.05 | 0.03-0.05 | 0.02-0.03 |
| `healing_steps` | 100 | 200 | 500 |
| `fisher_beta` | 0.99 | 0.99 | 0.999 |
| `max_neurons` | 256 | 512 | 1024 |

### 调优策略

1. **保守开始**: 低速率，长愈合期
2. **监控 THS**: 应保持在 0.5 以上
3. **观察熵**: 应保持在 0.4-0.7 范围
4. **检查准确率**: 不应下降超过 1-2%

### 常见调整

| 观察 | 调整 |
|-------------|------------|
| 准确率不稳定 | 增加 `healing_steps` |
| 剪枝过慢 | 增加 `prune_rate` |
| 网络爆炸 | 降低 `grow_rate`，添加 `max_neurons` |
| Fisher 熵过高 | 更激进的剪枝 |
| Fisher 熵过低 | 更多生长或更少剪枝 |

---

## 日志和可视化

### 训练日志格式

```csv
Epoch,Step,Loss,Params,Pruned,Grown,Entropy,THS,val_acc
0,0,2.302,1200000,0,0,0.65,0.55,10.2
0,100,0.523,1180000,20,0,0.62,0.58,85.3
...
```

### 生成可视化

```python
from lnn import LNNVisualizer

viz = LNNVisualizer()

# 一体化仪表板
viz.plot_topology_health_dashboard('training_log.csv', 'dashboard.png')

# 单独图表
viz.plot_triple_metrics('training_log.csv', 'metrics.png')
viz.plot_parameter_evolution('training_log.csv', 'params.png')
viz.plot_dhi_evolution(tracker.dhi_history, 'dhi.png')
```

---

## 下一步

- [数学基础](../concepts/mathematical_foundations-zh.md) - 理解理论
- [高级优化](../concepts/advanced_optimization-zh.md) - 微调训练
- [API 参考](../api_reference/) - 详细 API 文档

