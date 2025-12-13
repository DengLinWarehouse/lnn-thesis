# 安装指南

LNN (Life Neural Network) 框架的完整安装指南。

---

## 系统要求

- **Python**: 3.8 或更高版本
- **PyTorch**: 1.9 或更高版本
- **CUDA**: 10.2+ (可选，用于 GPU 加速)

## 快速安装

### 从 PyPI 安装（推荐）

```bash
pip install lnn
```

### 从源码安装

```bash
# 克隆仓库
git clone https://github.com/yourusername/lnn.git
cd lnn

# 以开发模式安装
pip install -e .

# 或安装所有依赖
pip install -e ".[dev,docs,examples]"
```

### 使用 Conda 安装

```bash
# 创建新环境
conda create -n life_nn python=3.9
conda activate life_nn

# 安装 PyTorch（选择你的 CUDA 版本）
conda install pytorch torchvision pytorch-cuda=11.8 -c pytorch -c nvidia

# 安装 LNN
pip install lnn
```

## 依赖项

### 核心依赖

```text
torch>=1.9.0
numpy>=1.19.0
```

### 可选依赖

**用于示例:**
```text
torchvision>=0.10.0
tqdm>=4.60.0
pandas>=1.3.0
```

**用于可视化:**
```text
matplotlib>=3.4.0
seaborn>=0.11.0
```

**用于开发:**
```text
pytest>=6.2.0
pytest-cov>=2.12.0
mypy>=0.910
flake8>=3.9.0
black>=21.0
isort>=5.9.0
```

## 验证安装

```python
import torch
import lnn

print(f"LNN 版本: {lnn.__version__}")
print(f"PyTorch 版本: {torch.__version__}")
print(f"CUDA 可用: {torch.cuda.is_available()}")

# 快速功能测试
from lnn import LifeLinear, EvolutionaryOptimizer

layer = LifeLinear(100, 50)
print(f"LifeLinear 创建成功: {layer.in_features} -> {layer.out_features}")

print("\n✅ 安装成功!")
```

预期输出:
```
LNN 版本: 2.5.0
PyTorch 版本: 2.x.x
CUDA 可用: True
LifeLinear 创建成功: 100 -> 50

✅ 安装成功!
```

## 平台特定说明

### Windows

- 在 DataLoader 中使用 `num_workers=0` 以避免多进程问题
- PowerShell 可能需要设置 PYTHONPATH:
  ```powershell
  $env:PYTHONPATH = "$env:PYTHONPATH;$(pwd)"
  ```

### Linux/macOS

- 从源码安装时，可能需要:
  ```bash
  export PYTHONPATH=$PYTHONPATH:.
  ```

### GPU 支持

LNN 设计用于**单 GPU** 训练。目前不支持多 GPU/DDP。

验证 GPU 可用性:
```python
import torch
print(f"CUDA 可用: {torch.cuda.is_available()}")
print(f"GPU 数量: {torch.cuda.device_count()}")
if torch.cuda.is_available():
    print(f"GPU 名称: {torch.cuda.get_device_name(0)}")
```

## 故障排除

### ImportError: No module named 'lnn'

确保 LNN 已安装:
```bash
pip install lnn
# 或用于开发
pip install -e .
```

### CUDA 内存不足

LNN 通过剪枝物理减少内存使用，但在初始训练期间仍可能遇到 OOM 错误:

1. 减小批量大小
2. 使用梯度检查点
3. 在手术操作后调用 `torch.cuda.empty_cache()`

### 版本冲突

如果遇到依赖冲突:
```bash
pip install --upgrade lnn
# 或在新环境中重新安装
conda create -n lnn_fresh python=3.9
conda activate lnn_fresh
pip install lnn
```

---

## 下一步

- [快速入门指南](quickstart-zh.md) - 5分钟入门
- [核心概念](../concepts/overview-zh.md) - 理解 LNN 架构
- [示例](../../examples/) - 可运行的代码示例

