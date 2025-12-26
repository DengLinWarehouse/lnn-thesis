# LNN 测试运行指南

## 环境准备

```powershell
# 1. 激活 conda 环境
conda activate life_nn

# 2. 确保在项目根目录
cd .
```

---

## 一、单元测试 (Unit Tests)

### 1.1 Adam 方差稳定性测试
```powershell
python test/test_adam_variance_stability.py
```
验证：Adam 优化器在神经元生长后不会产生 NaN。

### 1.2 核心层测试
```powershell
python test/test_core_layers_new.py
```
验证：LifeLinear, LifeConv2d 的基本功能。

### 1.3 LifeConv2d 测试
```powershell
python test/test_life_conv.py
```
验证：卷积层的剪枝/生长功能。

### 1.4 OptimizerWrapper 测试
```powershell
python test/test_optimizer_wrapper.py
```
验证：EvolutionaryOptimizerWrapper 的全局剪枝/生长。

### 1.5 稀疏层自动梯度测试
```powershell
python test/test_sparse_autograd.py
```
验证：SparseLifeLinear/Conv2d 的梯度计算。

### 1.6 统一进化层测试 ⭐ v2.8 新增
```powershell
python test/test_unified_evolution.py
```
验证：`UnifiedLifeLinear` 和 `UnifiedLifeConv2d` 在同一层上同时支持神经元级 + 连接级进化。

**核心测试内容**：
- 神经元级剪枝（主动）
- 连接级剪枝（主动）
- 被动神经元死亡检测
- 神经元级生长（Mitosis）
- 连接级生长
- 统一进化接口 `evolve()`
- CUDA 支持

### 1.7 统一进化层快速功能测试
```powershell
python experiments/train_unified_evolution.py --quick
```
验证：统一进化层的基本功能和前向传播正确性。

### 1.7 运行所有单元测试
```powershell
# 依次运行所有测试
python test/test_sanity.py
python test/test_core_layers_new.py
python test/test_life_conv.py
python test/test_optimizer_wrapper.py
python test/test_adam_variance_stability.py
python test/test_sparse_autograd.py
python test/test_unified_evolution.py  # v2.8 新增
```

---

## 二、集成测试 (Integration Tests)

### 2.1 连接级稀疏集成测试 ⭐ 推荐首先运行
```powershell
python test/test_sparse_integration.py
```
测试内容：
- 模块导入
- SparseLifeLinear/Conv2d 前向/反向传播
- 连接剪枝和生长
- 级联同步
- EvolutionaryOptimizerWrapper 集成
- CUDA 功能（如果有 GPU）

### 2.2 Phase 3 综合集成测试
```powershell
python experiments/test_integration_phase3.py
```
测试内容：
- EDHI（有效分化健康指数）
- Healing Phase（愈合期）
- Adam 方差修复
- ResNet 完整训练流程

---

## 三、训练实验 (Training Experiments)

### 3.1 MNIST 神经元级进化训练
```powershell
python experiments/phase1_mnist/train_mnist_evolution.py
```
- 数据集：MNIST
- 模型：简单 MLP
- 进化类型：神经元级剪枝/生长

### 3.2 MNIST 连接级稀疏训练
```powershell
python experiments/sparse_connection/train_sparse_mnist.py
```
- 数据集：MNIST
- 模型：SparseLifeLinear MLP
- 进化类型：连接级剪枝/生长

### 3.3 MNIST 级联同步训练
```powershell
python experiments/sparse_connection/train_cascade_mnist.py
```
- 测试多层稀疏网络的级联同步

### 3.4 CIFAR-10 ResNet 进化训练
```powershell
python experiments/phase2_cifar/train_resnet_evolution.py
```
- 数据集：CIFAR-10
- 模型：LifeResNet18
- 进化类型：神经元级剪枝/生长
- 包含完整的依赖链管理

### 3.5 CIFAR-10 连接级稀疏训练
```powershell
python experiments/sparse_connection/train_sparse_cifar10.py
```
- 数据集：CIFAR-10
- 模型：SparseLifeConv2d CNN
- 进化类型：连接级剪枝/生长

### 3.6 混合粒度进化训练
```powershell
python experiments/train_hybrid_evolution.py
```
- 数据集：CIFAR-10
- 模型：HybridEvolutionModel（神经元级 + 连接级混合）
- 进化类型：神经元级 + 连接级协同
- 包含层：LifeConv2d, LifeBatchNorm2d, LifeLinear, LifeAdapter, SparseLifeConv2d, SparseLifeBatchNorm2d, SparseLifeLinear, SparseLifeAdapter

### 3.7 统一进化层训练 ⭐ v2.8 新增
```powershell
# 快速功能测试
python experiments/train_unified_evolution.py --quick

# ⚠️ 推荐：使用余弦退火调度器（默认启用）
python experiments/train_unified_evolution.py --epochs 30 --max-sparsity 0.4

# 自定义参数训练
python experiments/train_unified_evolution.py --epochs 50 --evolution-start 5 --evolution-interval 3

# ❌ 不推荐：禁用余弦退火（会导致过度剪枝）
python experiments/train_unified_evolution.py --no-cosine

# 参数说明
python experiments/train_unified_evolution.py --help
```
- 数据集：CIFAR-10
- 模型：UnifiedEvolutionModel（使用 UnifiedLifeConv2d + UnifiedLifeLinear）
- **核心创新**：同一层同时支持神经元级 + 连接级进化
- **进化调度**：⚠️ **强制使用余弦退火调度器**
- 进化类型：连接级剪枝/生长（神经元级暂时禁用以避免级联问题）
- 验证结果：69.16% 准确率 @ 17.4% 稀疏度（余弦退火）

#### 余弦退火 vs 固定剪枝率对比

| 策略 | 最佳准确率 | 最终准确率 | 最终稀疏度 |
|------|:----------:|:----------:|:----------:|
| 固定 15% 剪枝率 | 73.18% | **47.33%** ❌ | 76.4% |
| **余弦退火** ✅ | 69.16% | **69.02%** ✅ | 17.4% |

⚠️ **重要**：固定剪枝率会导致准确率崩溃，必须使用余弦退火！

---

## 四、快速验证命令 (Quick Validation)

### 4.1 最小化测试（约 1 分钟）
```powershell
# 测试基本导入和核心功能
python -c "from src.core import LifeLinear, LifeConv2d, SparseLifeLinear, SparseLifeConv2d; print('All imports OK!')"

# 快速单元测试
python test/test_sanity.py
```

### 4.2 完整集成测试（约 5 分钟）
```powershell
python test/test_sparse_integration.py
```

### 4.3 快速训练验证（约 10 分钟）
```powershell
python experiments/test_integration_phase3.py
```

---

## 五、新增稀疏 BN/Adapter 测试

### 5.1 测试新增组件导入
```powershell
python -c "from src.core.sparse_life_batchnorm import SparseLifeBatchNorm2d; from src.core.sparse_life_adapter import SparseLifeAdapter, SparseLifeResNetBlock; print('Sparse BN and Adapter imports OK!')"
```

### 5.2 完整稀疏组件测试
```powershell
python -c "
import torch
import torch.optim as optim
from src.core.sparse_life_adapter import SparseLifeResNetBlock

# 创建稀疏 ResNet Block
block = SparseLifeResNetBlock(in_channels=16, out_channels=32, stride=1)
optimizer = optim.Adam(block.parameters())

# 测试前向传播
x = torch.randn(2, 16, 8, 8)
y = block(x)
print(f'Input: {x.shape} -> Output: {y.shape}')
print(f'Total sparsity: {block.total_sparsity:.1%}')
print(f'Conv1 connections: {block.conv1.num_connections}')
print(f'Conv2 connections: {block.conv2.num_connections}')
print(f'Adapter connections: {block.adapter.num_connections}')
print('SparseLifeResNetBlock test PASSED!')
"
```

---

## 六、GPU 测试（如果有 CUDA）

```powershell
python -c "
import torch
if torch.cuda.is_available():
    print(f'CUDA available: {torch.cuda.get_device_name(0)}')
    from src.core import SparseLifeLinear
    layer = SparseLifeLinear(256, 128).cuda()
    x = torch.randn(8, 256).cuda()
    y = layer(x)
    print(f'CUDA forward pass: {x.shape} -> {y.shape}')
    print('CUDA test PASSED!')
else:
    print('No CUDA available, skipping GPU test')
"
```

---

## 七、常见问题

### Q1: ModuleNotFoundError: No module named 'src'
```powershell
# 确保在项目根目录运行
cd .
```

### Q2: ModuleNotFoundError: No module named 'torch'
```powershell
# 激活正确的 conda 环境
conda activate life_nn
```

### Q3: CUDA out of memory
```powershell
# 减小 batch size，或使用 CPU
# 在训练脚本中设置 device = 'cpu'
```

---

## 八、推荐测试顺序

1. **基础验证**：`python test/test_sanity.py`
2. **稀疏层测试**：`python test/test_sparse_integration.py`
3. **Phase 3 集成**：`python experiments/test_integration_phase3.py`
4. **MNIST 训练**：`python experiments/phase1_mnist/train_mnist_evolution.py`
5. **CIFAR-10 训练**：`python experiments/phase2_cifar/train_resnet_evolution.py`

---

**最后更新：** 2025-12-21

