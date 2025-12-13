# API Reference: Modules

Core neural network modules with dynamic physical sparsity support.

---

## LifeLinear

Dynamic sparse fully-connected layer with physical resizing capability.

```python
class LifeLinear(nn.Module):
    """
    Physically resizable linear layer.
    
    Unlike standard nn.Linear, this layer can dynamically change its
    weight matrix shape during training through pruning and growth.
    
    Args:
        in_features: Size of each input sample
        out_features: Size of each output sample
        bias: If True, adds a learnable bias (default: True)
    
    Attributes:
        weight: Learnable weights of shape (out_features, in_features)
        bias: Learnable bias of shape (out_features) if bias=True
        evaluator: FisherImportanceEvaluator for importance scoring
    
    Example:
        >>> layer = LifeLinear(784, 256)
        >>> x = torch.randn(32, 784)
        >>> output = layer(x)  # Shape: [32, 256]
        >>> 
        >>> # Prune to 200 neurons
        >>> keep_indices = torch.arange(200)
        >>> layer.prune_out_dim(optimizer, keep_indices)
        >>> print(layer.out_features)  # 200
    """
```

### Methods

#### `prune_out_dim(optimizer, keep_indices)`

Physically remove output neurons.

| Parameter | Type | Description |
|-----------|------|-------------|
| `optimizer` | `torch.optim.Optimizer` | Optimizer for state migration |
| `keep_indices` | `torch.Tensor` or `list` | Indices of neurons to keep |

**Returns**: Number of neurons pruned (int)

```python
# Keep only neurons 0, 5, 10, 15, 20
keep_indices = torch.tensor([0, 5, 10, 15, 20])
n_pruned = layer.prune_out_dim(optimizer, keep_indices)
```

#### `grow_out_dim(optimizer, n_new, strategy='noise', parent_indices=None, noise_scale=0.01)`

Physically add output neurons.

| Parameter | Type | Description |
|-----------|------|-------------|
| `optimizer` | `torch.optim.Optimizer` | Optimizer for state migration |
| `n_new` | `int` | Number of neurons to add |
| `strategy` | `str` | 'noise' or 'mitosis' (default: 'noise') |
| `parent_indices` | `torch.Tensor` | Parent neuron indices for mitosis |
| `noise_scale` | `float` | Scale for initialization noise |

**Returns**: Number of neurons grown (int)

```python
# Random growth
layer.grow_out_dim(optimizer, n_new=10)

# Mitosis growth (split specific neurons)
parent_indices = torch.tensor([0, 5, 10])
layer.grow_out_dim(optimizer, n_new=3, strategy='mitosis', 
                   parent_indices=parent_indices)
```

#### `prune_in_dim(optimizer, keep_indices)`

Cascade operation: prune input dimensions (called automatically by upstream layer).

#### `grow_in_dim(optimizer, n_new, strategy='noise', parent_indices=None)`

Cascade operation: grow input dimensions.

---

## LifeConv2d

Dynamic sparse 2D convolutional layer.

```python
class LifeConv2d(nn.Module):
    """
    Physically resizable 2D convolution layer.
    
    Supports dynamic channel pruning and growth during training.
    
    Args:
        in_channels: Number of input channels
        out_channels: Number of output channels
        kernel_size: Size of convolving kernel
        stride: Stride of convolution (default: 1)
        padding: Padding added to input (default: 0)
        bias: If True, adds learnable bias (default: True)
    
    Example:
        >>> conv = LifeConv2d(3, 64, kernel_size=3, padding=1)
        >>> x = torch.randn(4, 3, 32, 32)
        >>> output = conv(x)  # Shape: [4, 64, 32, 32]
    """
```

### Methods

#### `prune_out_channels(optimizer, keep_indices)`

Physically remove output channels.

```python
keep_indices = torch.tensor([0, 2, 4, 6, 8])
conv.prune_out_channels(optimizer, keep_indices)
```

#### `grow_out_channels(optimizer, n_new, strategy='noise')`

Physically add output channels.

#### `prune_in_channels(optimizer, keep_indices)`

Cascade operation: prune input channels.

#### `grow_in_channels(optimizer, n_new)`

Cascade operation: grow input channels.

---

## LifeBatchNorm2d

Batch normalization layer supporting dynamic channel changes.

```python
class LifeBatchNorm2d(nn.Module):
    """
    BatchNorm2d that synchronizes with LifeConv2d channel changes.
    
    Args:
        num_features: Number of features (channels)
        eps: Value added for numerical stability (default: 1e-5)
        momentum: Running stats momentum (default: 0.1)
        affine: Learnable affine parameters (default: True)
        track_running_stats: Track running mean/var (default: True)
    """
```

### Methods

#### `prune_channels(keep_indices)`

Remove channels to match convolution pruning.

```python
bn.prune_channels(keep_indices)
```

#### `grow_channels(n_new)`

Add channels to match convolution growth.

```python
bn.grow_channels(n_new=10)
```

---

## LifeAdapter

Mandatory adapter for residual connections.

```python
class LifeAdapter(nn.Module):
    """
    1x1 projection for skip connection dimension matching.
    
    Always present (even when in_channels == out_channels) to support
    dynamic structural evolution in residual networks.
    
    Args:
        in_channels: Number of input channels
        out_channels: Number of output channels
        stride: Stride for spatial downsampling (default: 1)
    
    Initialization:
        - If in_channels == out_channels and stride == 1: Identity init
        - Otherwise: Kaiming initialization
    
    Example:
        >>> adapter = LifeAdapter(64, 128, stride=2)
        >>> x = torch.randn(4, 64, 32, 32)
        >>> out = adapter(x)  # Shape: [4, 128, 16, 16]
    """
```

### Methods

#### `sync_prune_output(optimizer, keep_indices)`

Synchronize with main branch output pruning.

#### `sync_grow_output(optimizer, n_new)`

Synchronize with main branch output growth.

#### `sync_prune_input(optimizer, keep_indices)`

Synchronize with previous layer output pruning.

#### `sync_grow_input(optimizer, n_new)`

Synchronize with previous layer output growth.

---

## LifeResNetBlock

Complete residual block with mandatory adapter.

```python
class LifeResNetBlock(nn.Module):
    """
    Residual block structure:
    
        Input -> [Conv1-BN-ReLU] -> [Conv2-BN] -> (+) -> ReLU -> Output
                  |                               ^
                  |__________[Adapter]____________|
    
    Args:
        in_channels: Input channels
        out_channels: Output channels (block output dimension)
        stride: Stride for downsampling (default: 1)
    
    Attributes:
        conv1, bn1: First convolution + batchnorm
        conv2, bn2: Second convolution + batchnorm
        adapter: Skip connection adapter
    """
```

### Properties

- `internal_channels`: Number of channels between Conv1 and Conv2
- `output_channels`: Number of output channels of the block

---

## LifeResNet

Complete ResNet-18/34 implementation.

```python
class LifeResNet(nn.Module):
    """
    Dynamic sparse ResNet-18/34.
    
    Args:
        num_classes: Number of output classes (default: 10)
        in_channels: Input image channels (default: 3)
        depth: 18 or 34 (default: 18)
        base_channels: Base channel count (default: 64)
    """
```

### Methods

#### `build_chain(wrapper)`

Build dependency graph for cascade synchronization.

```python
model = LifeResNet(num_classes=10, depth=18)
evo = EvolutionaryOptimizer(optimizer, model)
model.build_chain(evo)  # Register all dependencies
```

#### `get_life_layers()`

Get list of all dynamic sparse layers.

```python
layers = model.get_life_layers()
print(f"Number of Life layers: {len(layers)}")
```

#### `get_architecture_summary()`

Get human-readable architecture summary.

```python
print(model.get_architecture_summary())
```

### Factory Functions

```python
from lnn import resnet18, resnet34

model18 = resnet18(num_classes=100)
model34 = resnet34(num_classes=1000)
```

---

## See Also

- [Training API](training.md) - EvolutionaryOptimizer
- [Engine API](engine.md) - Schedulers and managers
- [Monitoring API](monitoring.md) - Health monitoring
