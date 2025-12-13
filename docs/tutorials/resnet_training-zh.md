# 使用动态稀疏性训练 ResNet

本教程演示如何使用 LNN 的动态物理稀疏性功能在 CIFAR-10 上训练 ResNet 模型。

---

## 前提条件

```bash
pip install lnn torch torchvision tqdm
```

---

## 1. 理解 LifeResNet 架构

### 1.1 关键组件

```python
from lnn.models import LifeResNet, LifeResNetBlock, LifeAdapter
```

| 组件 | 描述 |
|-----------|-------------|
| `LifeConv2d` | 动态稀疏卷积 |
| `LifeBatchNorm2d` | 与卷积剪枝同步的 BatchNorm |
| `LifeAdapter` | 跳跃连接的强制 1x1 投影 |
| `LifeResNetBlock` | 带适配器的完整残差块 |
| `LifeResNet` | 完整的 ResNet-18/34 实现 |

### 1.2 强制适配器模式

与标准 ResNet 中快捷投影是可选的不同，LNN 始终使用适配器:

```
Input -> [Conv1-BN-ReLU] -> [Conv2-BN] -> (+) -> ReLU -> Output
          |                               ^
          |__________[Adapter]____________|
```

这确保当主分支改变维度时，跳跃连接能够适应。

---

## 2. 基本训练设置

### 2.1 创建模型

```python
from lnn import LifeResNet, EvolutionaryOptimizer
import torch
import torch.nn as nn
import torch.optim as optim

# 为 CIFAR-10 创建 LifeResNet-18
model = LifeResNet(
    num_classes=10,
    depth=18,
    in_channels=3,
    base_channels=64
).cuda()

print(model.get_architecture_summary())
```

### 2.2 设置优化器

```python
# 标准带动量的 SGD
optimizer = optim.SGD(
    model.parameters(),
    lr=0.1,
    momentum=0.9,
    weight_decay=5e-4
)

# 学习率调度器
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=200)

# 损失函数
criterion = nn.CrossEntropyLoss()
```

### 2.3 创建进化包装器

```python
evo = EvolutionaryOptimizer(optimizer, model)

# 关键: 构建级联同步的依赖链
model.build_chain(evo)

# 附加 Fisher 重要性钩子
evo.attach_hooks()
```

---

## 3. 带手术的训练循环

### 3.1 配置

```python
CONFIG = {
    'epochs': 200,
    'warmup_epochs': 5,      # 不进行手术
    'cooldown_epochs': 20,   # 不进行手术
    'surgery_interval': 200, # 手术之间的步数
    'prune_rate': 0.1,       # 10% 剪枝
    'grow_rate': 0.05,       # 5% 生长
    'max_neurons': 512,      # 每层上限
}
```

### 3.2 训练步骤

```python
def train_epoch(epoch, model, evo, loader, criterion, optimizer, config):
    model.train()
    
    is_warmup = epoch < config['warmup_epochs']
    is_cooldown = epoch >= (config['epochs'] - config['cooldown_epochs'])
    
    for i, (inputs, targets) in enumerate(loader):
        inputs, targets = inputs.cuda(), targets.cuda()
        
        # 前向和反向
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        
        # 手术决策
        is_surgery_time = (
            not is_warmup and
            not is_cooldown and
            i > 0 and
            i % config['surgery_interval'] == 0
        )
        
        if is_surgery_time:
            # 剪枝低重要性神经元
            prune_stats = evo.prune_global(prune_ratio=config['prune_rate'])
            
            # 生长高重要性神经元（带上限）
            grow_stats = evo.grow_global(
                grow_ratio=config['grow_rate'],
                max_neurons=config['max_neurons']
            )
            
            print(f"[手术] 剪枝 {prune_stats['total_pruned']}, "
                  f"生长 {grow_stats['total_grown']}")
```

---

## 4. 依赖链说明

### 4.1 为什么需要它

当 `Conv2` 剪枝输出通道时:
1. `Conv2` 输出维度改变
2. `BN2` 必须同步（通道更少）
3. `Adapter` 必须同步（与 Conv2 相同的输出通道）
4. 下一个块的 `Conv1` 必须同步输入通道

### 4.2 build_chain 如何工作

```python
# build_chain 注册内容的简化视图:

# 初始层
evo.register_bn(model.conv1, model.bn1)

# 对于每个块:
for block in model.layer1:
    # 输入同步: 前一层 -> block.conv1
    evo.chain_layers(prev_master, block.conv1)
    evo.chain_layers(prev_master, block.adapter.projection)
    
    # 内部同步
    evo.register_bn(block.conv1, block.bn1)
    evo.chain_layers(block.conv1, block.conv2)
    evo.register_bn(block.conv2, block.bn2)
    
    # 输出同步: conv2 -> adapter (主从关系)
    evo.register_adapter(block.conv2, block.adapter)
    
    prev_master = block.conv2

# 最终过渡
evo.chain_layers(prev_master, model.fc)
```

---

## 5. 监控训练健康

### 5.1 拓扑健康分数

```python
from lnn import TopologyMetricsCalculator, GradientFlowMonitor

# 设置监控器
life_layers = model.get_life_layers()
metrics = TopologyMetricsCalculator(life_layers, enable_multiscale=True)
grad_monitor = GradientFlowMonitor(model)

# 训练期间
grad_monitor.compute_gradient_flow()
metrics.update_multiscale_fisher()

# 计算 THS
min_grad_flow = grad_monitor.get_min_gradient_flow()
ths = metrics.compute_topology_health_score(min_grad_flow)
print(f"THS: {ths:.4f}")
```

### 5.2 参数演化

```python
def log_epoch_stats(epoch, model, initial_params):
    current_params = sum(p.numel() for p in model.parameters())
    compression = initial_params / current_params
    
    print(f"Epoch {epoch}: "
          f"参数量 = {current_params:,} "
          f"(压缩比: {compression:.2f}x)")
```

---

## 6. 检查点管理

```python
from lnn import CheckpointManager

manager = CheckpointManager(
    save_dir='checkpoints/',
    checkpoint_interval=10,
    max_checkpoints=10,
    metrics_weights={
        'val_acc': 0.6,
        'param_efficiency': 0.2,
        'ths': 0.2
    }
)

# 训练期间保存
metrics = {
    'val_acc': val_accuracy,
    'total_params': count_params(model),
    'ths': ths
}
manager.save(model, optimizer, epoch, metrics)

# 训练后: 选择最佳
best = manager.select_best_checkpoint('composite')
manager.export_best_model('best_model.pt')
```

---

## 7. 完整训练脚本

参见 `examples/cifar_resnet.py` 获取完整、可运行的训练脚本。

```bash
cd LNN
python examples/cifar_resnet.py
```

---

## 8. 预期结果

### 8.1 CIFAR-10 上的 ResNet-18

| 指标 | 标准 ResNet | LifeResNet（进化后） |
|--------|-----------------|------------------------------|
| 参数量 | 11.2M | 4-6M |
| 测试准确率 | 95.2% | 94.5-95.5% |
| 训练时间 | 1x | 1.1-1.3x |

### 8.2 参数演化曲线

典型训练显示:
1. **预热**: 参数稳定
2. **探索**: 快速剪枝/生长，参数减少
3. **收敛**: 逐步稳定
4. **微调**: 参数固定

---

## 技巧与故障排除

### 常见问题

| 问题 | 原因 | 解决方案 |
|-------|-------|----------|
| 手术后 NaN 损失 | 零方差初始化 | 检查 OptimizerPatcher |
| 维度不匹配 | 缺少链注册 | 调用 `model.build_chain(evo)` |
| 训练非常慢 | 手术过于频繁 | 增加 surgery_interval |
| 准确率下降 | 过度剪枝 | 降低 prune_rate 或添加熵门控 |

### 最佳实践

1. **始终使用预热**: 3-5 个 epoch 不进行手术
2. **始终使用冷却**: 训练的 10-20% 用于微调
3. **监控 THS**: 应保持在 0.4 以上
4. **平衡剪枝/生长**: 剪枝率 > 生长率防止爆炸
5. **使用 max_neurons 上限**: 防止无界增长

---

## 下一步

- [数学基础](./mathematical_foundations-zh.md)
- [高级优化](./advanced_optimization-zh.md)
- [API 参考](../api_reference/)

