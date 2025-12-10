# Phase 1: 基础监控模块使用指南

## 概述

Phase 1 实现了 LNN v2.4 的基础监控功能，包括：
- ✅ Fisher 信息熵计算（神经元级 + 层级）
- ✅ 梯度流强度监控
- ✅ 自适应进化衰减调度
- ✅ Checkpoint 管理
- ✅ 可视化工具

## 快速开始

### 1. 运行示例

```bash
cd .
python experiments/phase1_monitoring_example.py
```

### 2. 查看结果

训练完成后，检查以下文件：
- `experiments/phase1_mnist/training_log.csv` - 完整训练日志
- `experiments/phase1_mnist/triple_metrics.png` - Entropy-Loss-Accuracy 三联图
- `experiments/phase1_mnist/param_evolution.png` - 参数量演化曲线
- `experiments/phase1_mnist/dashboard.png` - 拓扑健康度仪表板
- `experiments/phase1_mnist/gradient_flow.png` - 梯度流演化图
- `experiments/phase1_mnist/schedule.png` - 衰减策略可视化
- `experiments/phase1_mnist/best_model.pt` - 最优模型

### 3. Checkpoints

所有 checkpoint 保存在：
```
checkpoints/phase1_example/
├── checkpoint_epoch_0000.pt
├── checkpoint_epoch_0005.pt
├── ...
└── checkpoints_metadata.json
```

## 模块说明

### 1. TopologyMetricsCalculator

**位置：** `src/monitoring/topology_metrics.py`

**核心功能：**
```python
from src.monitoring.topology_metrics import TopologyMetricsCalculator

# 初始化（可启用多时间尺度）
metrics = TopologyMetricsCalculator(
    life_layers=optimizer_wrapper.life_layers,
    enable_multiscale=True,
    beta_short=0.9,   # 短期 Fisher EMA
    beta_long=0.999   # 长期 Fisher EMA
)

# 计算度量
fisher_entropy = metrics.compute_fisher_entropy()
layer_entropy = metrics.compute_layer_entropy()
ths = metrics.compute_topology_health_score(min_gradient_flow)

# 多时间尺度 Fisher（需要在每个 batch 后调用）
metrics.update_multiscale_fisher()

# 获取摘要
stats = metrics.get_summary_stats()
```

### 2. GradientFlowMonitor

**位置：** `src/monitoring/gradient_flow.py`

**核心功能：**
```python
from src.monitoring.gradient_flow import GradientFlowMonitor

# 初始化
grad_monitor = GradientFlowMonitor(
    model=model,
    gradient_vanish_threshold=1e-6,
    gradient_explode_threshold=100.0
)

# 在 backward() 后、step() 前调用
grad_monitor.compute_gradient_flow()

# 获取统计
min_flow = grad_monitor.get_min_gradient_flow()
avg_flow = grad_monitor.get_avg_gradient_flow()
anomalies = grad_monitor.detect_gradient_anomalies()

# 打印报告
grad_monitor.print_report()

# 绘图
grad_monitor.plot_gradient_flow(save_path='gradient_flow.png')
```

### 3. AdaptiveEvolutionScheduler

**位置：** `src/schedulers/evolution_scheduler.py`

**核心功能：**
```python
from src.schedulers.evolution_scheduler import AdaptiveEvolutionScheduler

# 初始化
scheduler = AdaptiveEvolutionScheduler(
    total_epochs=100,
    base_prune_rate=0.1,
    base_grow_rate=0.1,
    explore_phase_ratio=0.3,    # 30% 探索期
    finetune_phase_ratio=0.8     # 80% 开始精调
)

# 每个 epoch 获取配置
config = scheduler.get_rates(epoch, current_fisher_entropy)
# 返回: {'prune_rate', 'grow_rate', 'surgery_interval', 'phase', 'description'}

# 判断是否执行手术
if scheduler.should_perform_surgery(global_step, config):
    optimizer_wrapper.prune_global(config['prune_rate'])
    optimizer_wrapper.grow_global(config['grow_rate'])

# 打印报告
scheduler.print_report()

# 可视化衰减策略
scheduler.plot_schedule(save_path='schedule.png')
```

### 4. CheckpointManager

**位置：** `src/schedulers/checkpoint_manager.py`

**核心功能：**
```python
from src.schedulers.checkpoint_manager import CheckpointManager

# 初始化
ckpt_mgr = CheckpointManager(
    save_dir='./checkpoints/my_experiment',
    checkpoint_interval=5,
    max_checkpoints=20,
    metrics_weights={'val_acc': 0.6, 'param_efficiency': 0.2, 'ths': 0.2}
)

# 保存 checkpoint
if ckpt_mgr.should_save(epoch):
    ckpt_mgr.save_checkpoint(
        epoch=epoch,
        model=model,
        optimizer=optimizer,
        metrics={
            'train_loss': train_loss,
            'val_loss': val_loss,
            'val_acc': val_acc,
            'total_params': total_params,
            'fisher_entropy': fisher_entropy,
            'ths': ths
        }
    )

# 选择最优 checkpoint
best_ckpts = ckpt_mgr.select_best_checkpoint(criterion='composite', top_k=3)

# 导出最优模型
ckpt_mgr.export_best_model('best_model.pt', criterion='composite')

# 加载 checkpoint
ckpt_mgr.load_checkpoint('checkpoint_epoch_0010.pt', model, optimizer)
```

### 5. LNNVisualizer

**位置：** `src/analysis/visualization.py`

**核心功能：**
```python
from src.analysis.visualization import LNNVisualizer

visualizer = LNNVisualizer(figsize=(15, 10), dpi=150)

# Entropy-Loss-Accuracy 三联图
visualizer.plot_triple_metrics('training_log.csv', save_path='triple_metrics.png')

# 参数量演化
visualizer.plot_parameter_evolution('training_log.csv', save_path='param_evolution.png')

# 拓扑健康度仪表板
visualizer.plot_topology_health_dashboard('training_log.csv', save_path='dashboard.png')

# 多实验对比
log_files = {
    'LNN v2.3': 'exp1_log.csv',
    'LNN v2.4': 'exp2_log.csv',
    'Static': 'baseline_log.csv'
}
visualizer.plot_comparison(log_files, metric='val_acc', save_path='comparison.png')
```

## 训练日志格式

CSV 文件包含以下列：
```csv
Epoch,train_loss,train_acc,val_loss,val_acc,Params,Pruned,Grown,
fisher_entropy,layer_entropy,ths,min_grad_flow,avg_grad_flow,
phase,prune_rate,grow_rate
```

## 性能提示

### 多时间尺度 Fisher

**开销：** 中等（每个 batch 额外存储两组 Fisher 分数）

**建议：**
- 小模型（<5M 参数）：始终启用
- 大模型（>50M 参数）：考虑禁用或仅在关键层启用

### 梯度流监控

**开销：** 低（只记录梯度范数）

**建议：** 始终启用，用于调试和异常检测

### 可视化

**开销：** 零（训练后生成）

**建议：** 每次训练结束后运行

## 常见问题

### Q1: ImportError: No module named 'matplotlib'

**解决：**
```bash
pip install matplotlib seaborn
```

### Q2: Fisher 熵始终为 0

**原因：** Fisher evaluator 未正确初始化或未 attach hook

**解决：**
```python
# 确保在训练开始前 attach
optimizer_wrapper.attach_hooks()
```

### Q3: Checkpoint 占用空间过大

**解决：**
- 减少 `checkpoint_interval`（例如从 5 改为 10）
- 减少 `max_checkpoints`（例如从 20 改为 10）
- 仅保存模型权重（不保存 optimizer state）

### Q4: 衰减策略不符合预期

**调试：**
```python
# 可视化衰减曲线
scheduler.plot_schedule(save_path='schedule_debug.png')

# 打印每个 epoch 的配置
config = scheduler.get_rates(epoch, entropy)
print(config)
```

## 下一步

完成 Phase 1 后，可以进入：
- **Phase 2**：实现 MitosisTracker（分化验证）
- **Phase 3**：实现 RCC（层间耦合分析）
- **实验**：在 CIFAR-10 和 ResNet 上验证

## 参考文档

- 《LNN 高级优化策略 v2.4》
- 《LNN 核心算法实现规范》
- 《LNN 文档更新日志》

