# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [2.4.0] - 2024-12-11

### Added
- **Project Restructuring**: Complete reorganization following Python packaging best practices
- **Comprehensive Documentation**: Full documentation system with tutorials and API reference
- **Type Hints**: Type annotations across all public APIs
- **Unit Test Suite**: Extensive tests for core modules
- **Adaptive Evolution Scheduler**: Three-phase strategy (Exploration → Convergence → Fine-tuning)
- **Entropy Gating Mechanism**: Automatic surgery control based on Fisher information entropy
- **Topology Health Monitoring**: Layer-wise and neuron-wise metrics
- **Example Scripts**: MNIST example demonstrating basic usage

### Changed
- Migrated to modern `pyproject.toml` configuration
- Reorganized directory structure (src/lnn layout)
- Improved optimizer state migration with variance trap fix
- Enhanced Fisher importance evaluation with EMA smoothing
- Better mitosis strategy with orthogonal noise injection

### Fixed
- Optimizer state dimension mismatch during pruning
- Memory leak in backward hooks
- Cascading dimension synchronization issues

## [2.3.0] - 2024-11-15

### Added
- `LifeConv2d`: Dynamic physical sparsity for convolutional layers
- `LifeBatchNorm2d`: Adaptive batch normalization that syncs with sparse layers
- Checkpoint manager with topology snapshots

### Changed
- Refactored `LifeLinear` to use Fisher-based importance scoring
- Improved pruning criteria selection

## [2.2.0] - 2024-10-20

### Added
- Multi-layer cascade synchronization (Master-Slave-Successor protocol)
- Fisher information evaluator with EMA smoothing
- Visualization tools for topology evolution

### Changed
- Decoupled pruning logic from layer implementation
- Modularized optimizer patching utilities

## [2.1.0] - 2024-09-15

### Added
- Basic neuron regrowth (mitosis) capability
- Optimizer wrapper for managing evolution cycles

### Fixed
- Critical bug in optimizer state migration for Adam
- Gradient flow issues after structural changes

## [2.0.0] - 2024-08-01

### Added
- Core `LifeLinear` module with physical pruning
- `OptimizerPatcher` for seamless state migration
- Basic training examples on MNIST

### Changed
- **Breaking**: Completely redesigned architecture from v1.x
- Moved from mask-based to physical tensor manipulation

## [1.0.0] - 2024-06-01

### Added
- Initial proof-of-concept implementation
- Mask-based dynamic sparsity (deprecated in v2.0)
