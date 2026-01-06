#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
LNN 快速测试脚本
================

验证LNN模块的基本功能。

使用方法：
    python scripts/test_lnn.py

创建日期: 2025-12-25
"""

import os
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
import torch.nn as nn


def test_imports():
    """测试模块导入"""
    print("测试模块导入...")
    
    from src.models.lnn import (
        # 核心层
        LifeConv2d, LifeLinear, LifeBatchNorm2d, LifeAdapter,
        SparseLifeConv2d, SparseLifeLinear, SparseLifeBatchNorm2d, SparseLifeAdapter,
        UnifiedLifeConv2d, UnifiedLifeLinear, UnifiedLifeBatchNorm2d, UnifiedLifeAdapter,
        
        # 构建块
        LifeBottleneck, SparseLifeBottleneck, UnifiedLifeBottleneck,
        
        # 完整网络
        LifeResNet50, SparseLifeResNet50, UnifiedLifeResNet50,
        
        # 调度器
        AdaptiveEvolutionScheduler, EvolutionManager,
        
        # 训练工具
        LNNTrainer, EvolutionDataCollector,
        
        # 可视化
        LNNVisualizer,
    )
    
    print("✓ 所有模块导入成功!")
    return True


def test_life_resnet50():
    """测试神经元级进化 ResNet-50"""
    print("\n测试 LifeResNet50...")
    
    from src.models.lnn import LifeResNet50
    
    model = LifeResNet50(num_classes=2, in_channels=3)
    print(f"  模型创建成功: {type(model).__name__}")
    
    # 测试前向传播
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        y = model(x)
    
    print(f"  前向传播: 输入 {x.shape} -> 输出 {y.shape}")
    assert y.shape == (2, 2), f"输出形状错误: {y.shape}"
    
    # 测试重要性钩子
    model.attach_importance_hooks()
    y = model(x)
    loss = y.sum()
    loss.backward()
    model.detach_importance_hooks()
    print("  重要性钩子测试通过")
    
    # 测试进化
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    stats = model.evolve(optimizer, prune_ratio=0.1, grow_ratio=0.05)
    print(f"  进化测试通过: {stats.get('evolution_count', 0)} 次进化")
    
    # 测试统计
    sparsity_stats = model.get_sparsity_stats()
    print(f"  稀疏度统计: {sparsity_stats.get('sparsity', 0):.1%}")
    
    print("✓ LifeResNet50 测试通过!")
    return True


def test_sparse_life_resnet50():
    """测试连接级进化 ResNet-50"""
    print("\n测试 SparseLifeResNet50...")
    
    from src.models.lnn import SparseLifeResNet50
    
    model = SparseLifeResNet50(num_classes=2, in_channels=3)
    print(f"  模型创建成功: {type(model).__name__}")
    
    # 测试前向传播
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        y = model(x)
    
    print(f"  前向传播: 输入 {x.shape} -> 输出 {y.shape}")
    assert y.shape == (2, 2), f"输出形状错误: {y.shape}"
    
    # 测试重要性钩子
    model.attach_importance_hooks()
    y = model(x)
    loss = y.sum()
    loss.backward()
    model.detach_importance_hooks()
    print("  重要性钩子测试通过")
    
    # 测试进化
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    stats = model.evolve(optimizer, prune_ratio=0.1, grow_ratio=0.05)
    print(f"  进化测试通过: 稀疏度 {model.sparsity:.1%}")
    
    print("✓ SparseLifeResNet50 测试通过!")
    return True


def test_unified_life_resnet50():
    """测试统一融合进化 ResNet-50"""
    print("\n测试 UnifiedLifeResNet50...")
    
    from src.models.lnn import UnifiedLifeResNet50
    
    model = UnifiedLifeResNet50(num_classes=2, in_channels=3)
    print(f"  模型创建成功: {type(model).__name__}")
    
    # 测试前向传播
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        y = model(x)
    
    print(f"  前向传播: 输入 {x.shape} -> 输出 {y.shape}")
    assert y.shape == (2, 2), f"输出形状错误: {y.shape}"
    
    # 测试重要性钩子
    model.attach_importance_hooks()
    y = model(x)
    loss = y.sum()
    loss.backward()
    model.detach_importance_hooks()
    print("  重要性钩子测试通过")
    
    # 测试统一进化
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    stats = model.evolve(
        optimizer,
        filter_prune_ratio=0.1,
        connection_prune_ratio=0.1,
        filter_grow_ratio=0.05,
        connection_grow_ratio=0.05,
        enable_passive_death=True
    )
    print(f"  统一进化测试通过:")
    print(f"    连接稀疏度: {model.connection_sparsity:.1%}")
    print(f"    Filter稀疏度: {model.filter_sparsity:.1%}")
    
    print("✓ UnifiedLifeResNet50 测试通过!")
    return True


def test_evolution_scheduler():
    """测试进化调度器"""
    print("\n测试 AdaptiveEvolutionScheduler...")
    
    from src.models.lnn import AdaptiveEvolutionScheduler
    
    scheduler = AdaptiveEvolutionScheduler(
        total_epochs=100,
        exploration_ratio=0.3,
        convergence_ratio=0.5,
        warmup_epochs=5,
    )
    
    print("  调度器创建成功")
    print(f"  阶段边界: warmup={scheduler.warmup_epochs}, "
          f"exploration={scheduler.exploration_epochs}, "
          f"convergence={scheduler.convergence_epochs}")
    
    # 测试各阶段
    phases_tested = set()
    for epoch in [0, 3, 10, 50, 90]:
        rates = scheduler.get_rates(epoch)
        phases_tested.add(rates.phase)
        print(f"  Epoch {epoch}: phase={rates.phase}, "
              f"enable={rates.enable_evolution}, "
              f"filter_prune={rates.filter_prune_ratio:.3f}")
    
    assert 'warmup' in phases_tested
    assert 'exploration' in phases_tested
    assert 'convergence' in phases_tested
    assert 'finetuning' in phases_tested
    
    print("✓ AdaptiveEvolutionScheduler 测试通过!")
    return True


def test_data_collector():
    """测试数据收集器"""
    print("\n测试 EvolutionDataCollector...")
    
    from src.models.lnn import EvolutionDataCollector
    from src.models.lnn.training.data_collector import EpochMetrics
    import tempfile
    import shutil
    
    # 使用临时目录
    temp_dir = tempfile.mkdtemp()
    
    try:
        collector = EvolutionDataCollector(
            save_dir=temp_dir,
            experiment_name='test_exp',
            model_type='unified'
        )
        
        print("  数据收集器创建成功")
        
        # 记录一些数据
        for epoch in range(5):
            metrics = EpochMetrics(
                epoch=epoch,
                phase='exploration',
                train_loss=1.0 - epoch * 0.1,
                train_acc=0.5 + epoch * 0.1,
                val_loss=1.1 - epoch * 0.1,
                val_acc=0.45 + epoch * 0.1,
            )
            collector.log_epoch(metrics)
        
        print("  记录5个epoch数据")
        
        # 完成
        collector.finalize()
        
        # 验证保存
        assert (collector.experiment_dir / 'epochs.json').exists()
        assert (collector.experiment_dir / 'summary.json').exists()
        
        print("✓ EvolutionDataCollector 测试通过!")
        return True
        
    finally:
        shutil.rmtree(temp_dir)


def main():
    print("="*60)
    print("LNN 模块测试")
    print("="*60)
    
    all_passed = True
    
    try:
        all_passed &= test_imports()
        all_passed &= test_life_resnet50()
        all_passed &= test_sparse_life_resnet50()
        all_passed &= test_unified_life_resnet50()
        all_passed &= test_evolution_scheduler()
        all_passed &= test_data_collector()
        
    except Exception as e:
        print(f"\n✗ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        all_passed = False
    
    print("\n" + "="*60)
    if all_passed:
        print("所有测试通过! ✓")
    else:
        print("部分测试失败 ✗")
    print("="*60)
    
    return all_passed


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)

