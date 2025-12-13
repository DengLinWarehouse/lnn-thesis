"""
LNN Modules
===========

PyTorch nn.Module implementations with dynamic physical sparsity support.

These modules can physically change their weight tensor shapes during training,
enabling true memory savings and computational speedups.

Available Modules:
    - LifeLinear: Sparse-capable fully connected layer
    - LifeConv2d: Sparse-capable 2D convolution layer
    - LifeBatchNorm2d: Batch normalization that syncs with sparse layers
"""

from lnn.modules.life_linear import LifeLinear
from lnn.modules.life_conv import LifeConv2d
from lnn.modules.life_batchnorm import LifeBatchNorm2d

__all__ = [
    "LifeLinear",
    "LifeConv2d",
    "LifeBatchNorm2d",
]
