# Contributing to LNN

Thank you for your interest in contributing to the Life Neural Network (LNN) project! This document provides guidelines and instructions for contributing.

## Table of Contents

- [Code of Conduct](#code-of-conduct)
- [Getting Started](#getting-started)
- [Development Setup](#development-setup)
- [Making Changes](#making-changes)
- [Coding Standards](#coding-standards)
- [Testing](#testing)
- [Documentation](#documentation)
- [Submitting Changes](#submitting-changes)

## Code of Conduct

We are committed to providing a welcoming and inclusive experience for everyone. Please be respectful and constructive in all interactions.

## Getting Started

### Types of Contributions

We welcome the following types of contributions:

- 🐛 **Bug Reports**: Found something broken? Let us know!
- ✨ **Feature Requests**: Have ideas for improvements?
- 📖 **Documentation**: Help improve our docs
- 🔧 **Code Contributions**: Bug fixes, new features, optimizations
- 🧪 **Tests**: Help improve test coverage
- 🌍 **Translations**: Help translate documentation

### Finding Issues to Work On

- Look for issues labeled `good first issue` for beginner-friendly tasks
- Issues labeled `help wanted` are particularly welcoming to external contributors
- Check the project roadmap for planned features

## Development Setup

### Prerequisites

- Python 3.8 or higher
- PyTorch 1.9 or higher
- Git

### Setting Up Your Development Environment

1. **Fork the repository** on GitHub

2. **Clone your fork**:
   ```bash
   git clone https://github.com/YOUR_USERNAME/lnn.git
   cd lnn
   ```

3. **Create a virtual environment**:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

4. **Install in development mode**:
   ```bash
   pip install -e ".[dev]"
   ```

5. **Set up pre-commit hooks** (recommended):
   ```bash
   pip install pre-commit
   pre-commit install
   ```

## Making Changes

### Branch Naming Convention

- `feature/description` - New features
- `fix/description` - Bug fixes
- `docs/description` - Documentation changes
- `refactor/description` - Code refactoring
- `test/description` - Test additions/changes

### Workflow

1. Create a new branch from `main`:
   ```bash
   git checkout -b feature/my-new-feature
   ```

2. Make your changes

3. Run tests and linting:
   ```bash
   pytest
   flake8 src/
   mypy src/
   ```

4. Commit your changes with a clear message:
   ```bash
   git commit -m "feat: add new sparsity scheduler"
   ```

5. Push to your fork:
   ```bash
   git push origin feature/my-new-feature
   ```

6. Open a Pull Request

## Coding Standards

### Code Style

- Follow [PEP 8](https://www.python.org/dev/peps/pep-0008/)
- Use [Black](https://github.com/psf/black) for formatting (line length: 100)
- Use [isort](https://github.com/PyCQA/isort) for import sorting
- Maximum line length: 100 characters

### Type Hints

All public functions and methods should have type hints:

```python
def prune_neurons(
    layer: nn.Module,
    keep_indices: torch.Tensor,
    optimizer: Optional[Optimizer] = None
) -> int:
    """
    Prune neurons from a layer.
    
    Args:
        layer: The layer to prune
        keep_indices: Indices of neurons to keep
        optimizer: Optional optimizer for state migration
        
    Returns:
        Number of remaining neurons
    """
    ...
```

### Docstrings

Use Google-style docstrings:

```python
def example_function(param1: int, param2: str) -> bool:
    """Short description of the function.
    
    Longer description if needed, explaining the function's
    behavior in more detail.
    
    Args:
        param1: Description of param1
        param2: Description of param2
        
    Returns:
        Description of return value
        
    Raises:
        ValueError: When param1 is negative
        
    Example:
        >>> example_function(1, "test")
        True
    """
```

### Import Order

1. Standard library imports
2. Third-party imports
3. Local application imports

Use blank lines between each group:

```python
import os
from typing import List, Optional

import torch
import torch.nn as nn
import numpy as np

from lnn.core import LifeLinear
from lnn.utils import FisherEvaluator
```

## Testing

### Running Tests

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=src/lnn --cov-report=html

# Run specific test file
pytest tests/test_life_linear.py

# Run tests matching a pattern
pytest -k "test_prune"
```

### Writing Tests

- Place tests in the `tests/` directory
- Mirror the source structure (e.g., `src/lnn/core/life_linear.py` → `tests/test_life_linear.py`)
- Use descriptive test names: `test_prune_removes_specified_neurons`
- Include edge cases and error conditions

Example:

```python
import pytest
import torch
from lnn.core import LifeLinear

class TestLifeLinear:
    def test_forward_shape(self):
        """Test that forward pass produces correct output shape."""
        layer = LifeLinear(10, 5)
        x = torch.randn(32, 10)
        y = layer(x)
        assert y.shape == (32, 5)
    
    def test_prune_reduces_neurons(self):
        """Test that pruning reduces the number of neurons."""
        layer = LifeLinear(10, 5)
        optimizer = torch.optim.Adam(layer.parameters())
        
        keep_indices = torch.tensor([0, 2, 4])
        new_count = layer.prune_out_dim(optimizer, keep_indices)
        
        assert new_count == 3
        assert layer.out_features == 3
```

## Documentation

### Building Documentation

```bash
cd docs
make html
```

### Documentation Guidelines

- Write in clear, simple English
- Include code examples where helpful
- Keep mathematical notation consistent with the paper
- Add Chinese translations for user-facing docs

## Submitting Changes

### Pull Request Process

1. Ensure all tests pass
2. Update documentation if needed
3. Add a changelog entry if appropriate
4. Request review from maintainers

### Pull Request Template

When opening a PR, please include:

- **Description**: What does this PR do?
- **Motivation**: Why is this change needed?
- **Testing**: How was this tested?
- **Checklist**:
  - [ ] Tests added/updated
  - [ ] Documentation updated
  - [ ] CHANGELOG.md updated (if applicable)
  - [ ] Type hints added
  - [ ] Code formatted with Black

### Commit Message Convention

We follow [Conventional Commits](https://www.conventionalcommits.org/):

- `feat:` New feature
- `fix:` Bug fix
- `docs:` Documentation changes
- `style:` Code style changes (formatting, etc.)
- `refactor:` Code refactoring
- `test:` Test changes
- `chore:` Maintenance tasks

Examples:
```
feat: add cosine annealing to evolution scheduler
fix: resolve optimizer state mismatch after pruning
docs: update quickstart guide with new API
```

## Questions?

If you have questions, feel free to:
- Open a GitHub Issue
- Start a Discussion
- Email the maintainers

Thank you for contributing to LNN! 🚀


