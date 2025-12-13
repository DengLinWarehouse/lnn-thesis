# 集成指南: LNN 三大法则

本指南介绍如何将 LNN 集成到你的自定义模型中。遵循这**三大法则**是动态稀疏训练成功的关键。

> **快速摘要:**
> 1. **原子替换**: 用 Life 层替换标准层
> 2. **依赖注册**: 注册所有层依赖关系
> 3. **愈合阶段控制**: 手术后允许恢复时间

---

## 概述

将标准 PyTorch 模型转换为 LNN 需要三个步骤:

```python
# 步骤 1: 替换层 (nn.Linear → LifeLinear)
# 步骤 2: 包装优化器并注册依赖
# 步骤 3: 添加带愈合阶段控制的手术逻辑
```

**违反任何一条法则都会导致训练失败！**

---

## 法则 1: 原子替换

用对应的 Life 版本替换所有可训练层。

| PyTorch | LNN | 备注 |
|---------|-----|-------|
| `nn.Linear` | `LifeLinear` | 完全兼容 |
| `nn.Conv2d` | `LifeConv2d` | 完全兼容 |
| `nn.BatchNorm2d` | `LifeBatchNorm2d` | **必须替换**以实现通道同步 |

### 示例: VGG 块

```python
# 之前
class VGGBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.bn = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU()

# 之后
from lnn import LifeConv2d, LifeBatchNorm2d

class LifeVGGBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = LifeConv2d(in_ch, out_ch, 3, padding=1)  # 已替换
        self.bn = LifeBatchNorm2d(out_ch)                     # 已替换
        self.relu = nn.ReLU()
```

---

## 法则 2: 依赖注册

LNN **不会**自动推断层关系。你必须手动注册依赖关系，以确保手术期间的级联同步。

### 2.1 简单链 (A → B)

当层 A 的输出直接馈入层 B 时:

```python
wrapper.chain_layers(layer_A, layer_B)
```

**效果**: 当层 A 剪枝输出神经元时，层 B 自动剪枝对应的输入权重。

### 2.2 BatchNorm 依赖

BatchNorm 通道必须与前面的卷积匹配:

```python
wrapper.register_bn(conv_layer, bn_layer)
```

### 2.3 残差连接（关键！）

对于 `y = x + F(x)` 结构，如果 F(x) 改变了维度，如何保持与 x 的兼容性？

**解决方案: 强制适配器模式**

```python
from lnn import LifeAdapter

class LifeResNetBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = LifeConv2d(in_ch, out_ch, 3, stride=stride, padding=1)
        self.bn1 = LifeBatchNorm2d(out_ch)
        self.conv2 = LifeConv2d(out_ch, out_ch, 3, padding=1)
        self.bn2 = LifeBatchNorm2d(out_ch)
        
        # 跳跃连接的强制适配器
        self.adapter = LifeAdapter(in_ch, out_ch, stride=stride)
    
    def forward(self, x):
        identity = self.adapter(x)  # 适配维度
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = F.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        
        return F.relu(identity + out)
```

注册适配器依赖:

```python
# Conv2 是主层 (MASTER), Adapter 是从属层 (SLAVE)
wrapper.register_adapter(block.conv2, block.adapter)
```

### 2.4 完整示例: ResNet 链

```python
def build_chain(model, wrapper):
    """为 ResNet 构建完整的依赖链。"""
    
    # 1. 初始 conv → BN
    wrapper.register_bn(model.conv1, model.bn1)
    
    current_master = model.conv1
    
    # 2. 处理每个阶段
    for stage in [model.layer1, model.layer2, model.layer3, model.layer4]:
        for block in stage:
            # 链接前一层 → block.conv1
            wrapper.chain_layers(current_master, block.conv1)
            
            # 链接前一层 → 适配器输入
            wrapper.chain_layers(current_master, block.adapter.projection)
            
            # 块内部依赖
            wrapper.register_bn(block.conv1, block.bn1)
            wrapper.chain_layers(block.conv1, block.conv2)
            wrapper.register_bn(block.conv2, block.bn2)
            
            # 适配器同步 (conv2 是主层)
            wrapper.register_adapter(block.conv2, block.adapter)
            
            current_master = block.conv2
    
    # 3. 最终分类器
    wrapper.chain_layers(current_master, model.fc)
```

---

## 法则 3: 愈合阶段控制

**永远不要在上一次手术后立即执行手术！**

优化器需要时间来适应新的参数空间。

### 推荐配置

| 参数 | 推荐值 | 描述 |
|-----------|-------------------|-------------|
| `HEALING_STEPS` | 100-500 | 下次手术前的步数 |
| 愈合期学习率 | 正常的 50% | 可选: 逐步预热 |
| EDHI 评估 | 暂停 | 允许自由探索 |

### 实现

```python
steps_since_surgery = 0
HEALING_STEPS = 200

for epoch in range(total_epochs):
    for batch_idx, (inputs, targets) in enumerate(dataloader):
        # ... 前向 / 反向 / 步进 ...
        steps_since_surgery += 1
        
        # 手术条件
        is_epoch_end = (batch_idx == len(dataloader) - 1)
        is_healed = (steps_since_surgery >= HEALING_STEPS)
        is_not_warmup = (epoch >= WARMUP_EPOCHS)
        is_not_cooldown = (epoch < total_epochs - COOLDOWN_EPOCHS)
        
        if is_epoch_end and is_healed and is_not_warmup and is_not_cooldown:
            stats = wrapper.prune_global(prune_ratio=0.1)
            
            if stats['total_pruned'] > 0:
                steps_since_surgery = 0  # 重置计数器
                print(f"手术完成。进入 {HEALING_STEPS} 步愈合阶段。")
```

---

## 完整集成检查清单

训练前，请验证:

- [ ] 所有 `nn.Linear` → `LifeLinear`
- [ ] 所有 `nn.Conv2d` → `LifeConv2d`
- [ ] 所有 `nn.BatchNorm2d` → `LifeBatchNorm2d`
- [ ] 创建了 `EvolutionaryOptimizer` 包装器
- [ ] 为所有顺序依赖调用了 `chain_layers()`
- [ ] 为所有 Conv-BN 对调用了 `register_bn()`
- [ ] 为残差连接创建了 `LifeAdapter`
- [ ] 为所有适配器依赖调用了 `register_adapter()`
- [ ] 在训练循环中实现了 `HEALING_STEPS` 控制
- [ ] (可选) 集成了 `MitosisTracker`
- [ ] (可选) 集成了 `AdaptiveEvolutionScheduler`

---

## 快速调试

| 症状 | 原因 | 解决方案 |
|---------|-------|----------|
| `RuntimeError: size mismatch` | 缺少依赖 | 检查 `chain_layers` / `register_bn` |
| Loss = NaN | Adam 方差 = 0 | 验证 OptimizerPatcher 版本 |
| 准确率急剧下降 | 手术过于激进 | 降低 `prune_rate`，增加 `HEALING_STEPS` |
| 没有剪枝发生 | 处于预热/冷却阶段 | 检查调度器阶段 |

---

## 下一步

- [ResNet 训练教程](../tutorials/resnet_training-zh.md) - 完整训练示例
- [高级优化](../concepts/advanced_optimization-zh.md) - 优化器策略
- [API 参考](../api_reference/modules-zh.md) - 详细 API 文档

