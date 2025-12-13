# API 参考: 模块

支持动态物理稀疏性的核心神经网络模块。

---

## LifeLinear

具有物理调整大小能力的动态稀疏全连接层。

```python
class LifeLinear(nn.Module):
    """
    可物理调整大小的线性层。
    
    与标准 nn.Linear 不同，此层可以在训练期间通过剪枝和生长
    动态改变其权重矩阵形状。
    
    Args:
        in_features: 每个输入样本的大小
        out_features: 每个输出样本的大小
        bias: 如果为 True，添加可学习的偏置（默认: True）
    
    Attributes:
        weight: 形状为 (out_features, in_features) 的可学习权重
        bias: 如果 bias=True，形状为 (out_features) 的可学习偏置
        evaluator: 用于重要性评分的 FisherImportanceEvaluator
    
    Example:
        >>> layer = LifeLinear(784, 256)
        >>> x = torch.randn(32, 784)
        >>> output = layer(x)  # 形状: [32, 256]
        >>> 
        >>> # 剪枝到 200 个神经元
        >>> keep_indices = torch.arange(200)
        >>> layer.prune_out_dim(optimizer, keep_indices)
        >>> print(layer.out_features)  # 200
    """
```

### 方法

#### `prune_out_dim(optimizer, keep_indices)`

物理移除输出神经元。

| 参数 | 类型 | 描述 |
|-----------|------|-------------|
| `optimizer` | `torch.optim.Optimizer` | 用于状态迁移的优化器 |
| `keep_indices` | `torch.Tensor` 或 `list` | 要保留的神经元索引 |

**返回**: 剪枝的神经元数量 (int)

```python
# 只保留神经元 0, 5, 10, 15, 20
keep_indices = torch.tensor([0, 5, 10, 15, 20])
n_pruned = layer.prune_out_dim(optimizer, keep_indices)
```

#### `grow_out_dim(optimizer, n_new, strategy='noise', parent_indices=None, noise_scale=0.01)`

物理添加输出神经元。

| 参数 | 类型 | 描述 |
|-----------|------|-------------|
| `optimizer` | `torch.optim.Optimizer` | 用于状态迁移的优化器 |
| `n_new` | `int` | 要添加的神经元数量 |
| `strategy` | `str` | 'noise' 或 'mitosis'（默认: 'noise'） |
| `parent_indices` | `torch.Tensor` | 有丝分裂的父神经元索引 |
| `noise_scale` | `float` | 初始化噪声的缩放 |

**返回**: 生长的神经元数量 (int)

```python
# 随机生长
layer.grow_out_dim(optimizer, n_new=10)

# 有丝分裂生长（分裂特定神经元）
parent_indices = torch.tensor([0, 5, 10])
layer.grow_out_dim(optimizer, n_new=3, strategy='mitosis', 
                   parent_indices=parent_indices)
```

#### `prune_in_dim(optimizer, keep_indices)`

级联操作: 剪枝输入维度（由上游层自动调用）。

#### `grow_in_dim(optimizer, n_new, strategy='noise', parent_indices=None)`

级联操作: 生长输入维度。

---

## LifeConv2d

动态稀疏 2D 卷积层。

```python
class LifeConv2d(nn.Module):
    """
    可物理调整大小的 2D 卷积层。
    
    支持训练期间的动态通道剪枝和生长。
    
    Args:
        in_channels: 输入通道数
        out_channels: 输出通道数
        kernel_size: 卷积核大小
        stride: 卷积步长（默认: 1）
        padding: 添加到输入的填充（默认: 0）
        bias: 如果为 True，添加可学习偏置（默认: True）
    
    Example:
        >>> conv = LifeConv2d(3, 64, kernel_size=3, padding=1)
        >>> x = torch.randn(4, 3, 32, 32)
        >>> output = conv(x)  # 形状: [4, 64, 32, 32]
    """
```

### 方法

#### `prune_out_channels(optimizer, keep_indices)`

物理移除输出通道。

```python
keep_indices = torch.tensor([0, 2, 4, 6, 8])
conv.prune_out_channels(optimizer, keep_indices)
```

#### `grow_out_channels(optimizer, n_new, strategy='noise')`

物理添加输出通道。

#### `prune_in_channels(optimizer, keep_indices)`

级联操作: 剪枝输入通道。

#### `grow_in_channels(optimizer, n_new)`

级联操作: 生长输入通道。

---

## LifeBatchNorm2d

支持动态通道变化的批归一化层。

```python
class LifeBatchNorm2d(nn.Module):
    """
    与 LifeConv2d 通道变化同步的 BatchNorm2d。
    
    Args:
        num_features: 特征（通道）数量
        eps: 为数值稳定性添加的值（默认: 1e-5）
        momentum: 运行统计动量（默认: 0.1）
        affine: 可学习的仿射参数（默认: True）
        track_running_stats: 跟踪运行均值/方差（默认: True）
    """
```

### 方法

#### `prune_channels(keep_indices)`

移除通道以匹配卷积剪枝。

```python
bn.prune_channels(keep_indices)
```

#### `grow_channels(n_new)`

添加通道以匹配卷积生长。

```python
bn.grow_channels(n_new=10)
```

---

## LifeAdapter

残差连接的强制适配器。

```python
class LifeAdapter(nn.Module):
    """
    用于跳跃连接维度匹配的 1x1 投影。
    
    始终存在（即使 in_channels == out_channels）以支持
    残差网络中的动态结构进化。
    
    Args:
        in_channels: 输入通道数
        out_channels: 输出通道数
        stride: 空间下采样的步长（默认: 1）
    
    Initialization:
        - 如果 in_channels == out_channels 且 stride == 1: 单位矩阵初始化
        - 否则: Kaiming 初始化
    
    Example:
        >>> adapter = LifeAdapter(64, 128, stride=2)
        >>> x = torch.randn(4, 64, 32, 32)
        >>> out = adapter(x)  # 形状: [4, 128, 16, 16]
    """
```

### 方法

#### `sync_prune_output(optimizer, keep_indices)`

与主分支输出剪枝同步。

#### `sync_grow_output(optimizer, n_new)`

与主分支输出生长同步。

#### `sync_prune_input(optimizer, keep_indices)`

与前一层输出剪枝同步。

#### `sync_grow_input(optimizer, n_new)`

与前一层输出生长同步。

---

## LifeResNetBlock

带强制适配器的完整残差块。

```python
class LifeResNetBlock(nn.Module):
    """
    残差块结构:
    
        Input -> [Conv1-BN-ReLU] -> [Conv2-BN] -> (+) -> ReLU -> Output
                  |                               ^
                  |__________[Adapter]____________|
    
    Args:
        in_channels: 输入通道
        out_channels: 输出通道（块输出维度）
        stride: 下采样步长（默认: 1）
    
    Attributes:
        conv1, bn1: 第一个卷积 + 批归一化
        conv2, bn2: 第二个卷积 + 批归一化
        adapter: 跳跃连接适配器
    """
```

### 属性

- `internal_channels`: Conv1 和 Conv2 之间的通道数
- `output_channels`: 块的输出通道数

---

## LifeResNet

完整的 ResNet-18/34 实现。

```python
class LifeResNet(nn.Module):
    """
    动态稀疏 ResNet-18/34。
    
    Args:
        num_classes: 输出类别数（默认: 10）
        in_channels: 输入图像通道数（默认: 3）
        depth: 18 或 34（默认: 18）
        base_channels: 基础通道数（默认: 64）
    """
```

### 方法

#### `build_chain(wrapper)`

为级联同步构建依赖图。

```python
model = LifeResNet(num_classes=10, depth=18)
evo = EvolutionaryOptimizer(optimizer, model)
model.build_chain(evo)  # 注册所有依赖
```

#### `get_life_layers()`

获取所有动态稀疏层的列表。

```python
layers = model.get_life_layers()
print(f"Life 层数量: {len(layers)}")
```

#### `get_architecture_summary()`

获取人类可读的架构摘要。

```python
print(model.get_architecture_summary())
```

### 工厂函数

```python
from lnn import resnet18, resnet34

model18 = resnet18(num_classes=100)
model34 = resnet34(num_classes=1000)
```

---

## 另请参阅

- [训练 API](training-zh.md) - EvolutionaryOptimizer
- [引擎 API](engine-zh.md) - 调度器和管理器
- [监控 API](monitoring-zh.md) - 健康监控

