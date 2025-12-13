# Installation Guide

Complete installation guide for the LNN (Life Neural Network) framework.

---

## Requirements

- **Python**: 3.8 or higher
- **PyTorch**: 1.9 or higher
- **CUDA**: 10.2+ (optional, for GPU acceleration)

## Quick Install

### From PyPI (Recommended)

```bash
pip install lnn
```

### From Source

```bash
# Clone repository
git clone https://github.com/yourusername/lnn.git
cd lnn

# Install in development mode
pip install -e .

# Or install with all dependencies
pip install -e ".[dev,docs,examples]"
```

### Using Conda

```bash
# Create new environment
conda create -n life_nn python=3.9
conda activate life_nn

# Install PyTorch (choose your CUDA version)
conda install pytorch torchvision pytorch-cuda=11.8 -c pytorch -c nvidia

# Install LNN
pip install lnn
```

## Dependencies

### Core Dependencies

```text
torch>=1.9.0
numpy>=1.19.0
```

### Optional Dependencies

**For Examples:**
```text
torchvision>=0.10.0
tqdm>=4.60.0
pandas>=1.3.0
```

**For Visualization:**
```text
matplotlib>=3.4.0
seaborn>=0.11.0
```

**For Development:**
```text
pytest>=6.2.0
pytest-cov>=2.12.0
mypy>=0.910
flake8>=3.9.0
black>=21.0
isort>=5.9.0
```

## Verifying Installation

```python
import torch
import lnn

print(f"LNN version: {lnn.__version__}")
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")

# Quick functionality test
from lnn import LifeLinear, EvolutionaryOptimizer

layer = LifeLinear(100, 50)
print(f"LifeLinear created: {layer.in_features} -> {layer.out_features}")

print("\n✅ Installation successful!")
```

Expected output:
```
LNN version: 2.5.0
PyTorch version: 2.x.x
CUDA available: True
LifeLinear created: 100 -> 50

✅ Installation successful!
```

## Platform-Specific Notes

### Windows

- Use `num_workers=0` in DataLoader to avoid multiprocessing issues
- PowerShell may require setting PYTHONPATH:
  ```powershell
  $env:PYTHONPATH = "$env:PYTHONPATH;$(pwd)"
  ```

### Linux/macOS

- For source installation, you may need:
  ```bash
  export PYTHONPATH=$PYTHONPATH:.
  ```

### GPU Support

LNN is designed for **single GPU** training. Multi-GPU/DDP is not currently supported.

To verify GPU availability:
```python
import torch
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"GPU count: {torch.cuda.device_count()}")
if torch.cuda.is_available():
    print(f"GPU name: {torch.cuda.get_device_name(0)}")
```

## Troubleshooting

### ImportError: No module named 'lnn'

Make sure LNN is installed:
```bash
pip install lnn
# or for development
pip install -e .
```

### CUDA Out of Memory

LNN physically reduces memory usage through pruning, but you may still encounter OOM errors during initial training:

1. Reduce batch size
2. Use gradient checkpointing
3. Call `torch.cuda.empty_cache()` after surgery operations

### Version Conflicts

If you encounter dependency conflicts:
```bash
pip install --upgrade lnn
# or reinstall in a fresh environment
conda create -n lnn_fresh python=3.9
conda activate lnn_fresh
pip install lnn
```

---

## Next Steps

- [Quick Start Guide](quickstart.md) - 5-minute introduction
- [Core Concepts](../concepts/overview.md) - Understanding LNN architecture
- [Examples](../../examples/) - Runnable code examples
