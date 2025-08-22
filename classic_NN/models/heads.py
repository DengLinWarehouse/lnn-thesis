"""
Model heads for Baseline experiments using standard Linear layers.
"""
from __future__ import annotations

from typing import List

import torch.nn as nn


class MLP(nn.Module):
    """Plain MLP with ReLU activations.

    This module constructs a multi-layer perceptron with ReLU activations
    between hidden layers. The last layer does not have an activation function.

    Args:
        layers: A list of integers specifying the number of features in each layer.
                The first element is the input feature dimension, and the last
                element is the output feature dimension. For example, [512, 256, 100]
                creates a network with an input layer of 512, a hidden layer of 256,
                and an output layer of 100.
    """

    def __init__(self, layers: List[int]) -> None:
        super().__init__()
        assert len(layers) >= 2, "Need at least input and output size"
        modules: List[nn.Module] = []
        for i in range(len(layers) - 2):
            modules.append(nn.Linear(layers[i], layers[i + 1]))
            modules.append(nn.ReLU())
        modules.append(nn.Linear(layers[-2], layers[-1]))
        self.net = nn.Sequential(*modules)

    def forward(self, x):
        return self.net(x)


