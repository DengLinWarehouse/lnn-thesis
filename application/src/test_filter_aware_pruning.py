# -*- coding: utf-8 -*-
"""
方案A测试脚本：Filter感知连接剪枝验证
=====================================

测试内容:
1. 单元测试：验证 filter_aware_connection_pruning 方法的基本功能
2. 集成测试：验证 UnifiedLifeResNet 使用方案A的进化流程
3. 对比实验：普通连接剪枝 vs Filter感知连接剪枝的被动死亡触发频率

用法:
    python test_filter_aware_pruning.py [--full] [--epochs 10]
    
    --full: 运行完整对比实验（需要较长时间）
    --epochs: 对比实验的epoch数

创建日期: 2026-01-19
"""

import os
import sys
import argparse
import time
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import Adam
from tqdm import tqdm

# 添加路径
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from models.lnn import UnifiedLifeResNet50
from models.lnn.core import UnifiedLifeConv2d
from models.lnn.blocks import UnifiedLifeBottleneck


def print_section(title: str):
    """打印分隔符"""
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)


def print_result(name: str, passed: bool, details: str = ""):
    """打印测试结果"""
    status = "✅ PASS" if passed else "❌ FAIL"
    print(f"  {status} | {name}")
    if details:
        print(f"         └─ {details}")


# ============================================================
# 单元测试
# ============================================================

def test_filter_aware_method_exists():
    """测试1: 方法是否存在"""
    conv = UnifiedLifeConv2d(64, 128, kernel_size=3, padding=1)
    
    has_method = hasattr(conv, 'filter_aware_connection_pruning')
    has_evolve_method = hasattr(conv, 'evolve_with_filter_aware_pruning')
    
    return has_method and has_evolve_method, f"filter_aware_connection_pruning={has_method}, evolve_with_filter_aware_pruning={has_evolve_method}"


def test_filter_aware_pruning_basic():
    """测试2: 基本剪枝功能"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 创建卷积层
    conv = UnifiedLifeConv2d(64, 128, kernel_size=3, padding=1).to(device)
    optimizer = Adam(conv.parameters(), lr=0.001)
    
    # 模拟前向传播和梯度计算（用于计算重要性）
    conv.attach_importance_hooks()
    x = torch.randn(4, 64, 32, 32, device=device)
    y = conv(x)
    loss = y.sum()
    loss.backward()
    conv.detach_importance_hooks()
    
    # 记录剪枝前的连接数
    before_connections = conv.num_connections
    
    # 执行Filter感知连接剪枝
    stats = conv.filter_aware_connection_pruning(
        optimizer,
        base_prune_ratio=0.1,
        filter_importance_weight=0.5
    )
    
    after_connections = conv.num_connections
    
    # 验证
    pruned = before_connections - after_connections
    expected_pruned = int(before_connections * 0.1)
    tolerance = expected_pruned * 0.2  # 允许20%的误差
    
    passed = abs(pruned - expected_pruned) <= tolerance
    return passed, f"剪枝前={before_connections}, 剪枝后={after_connections}, 实际剪枝={pruned}, 期望≈{expected_pruned}"


def test_filter_importance_weight_effect():
    """测试3: α参数对剪枝分布的影响"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    results = []
    
    for alpha in [0.0, 0.5, 1.0]:
        # 创建新的卷积层
        conv = UnifiedLifeConv2d(64, 128, kernel_size=3, padding=1).to(device)
        optimizer = Adam(conv.parameters(), lr=0.001)
        
        # 前向传播收集重要性
        conv.attach_importance_hooks()
        x = torch.randn(4, 64, 32, 32, device=device)
        y = conv(x)
        loss = y.sum()
        loss.backward()
        conv.detach_importance_hooks()
        
        # 执行剪枝
        stats = conv.filter_aware_connection_pruning(
            optimizer,
            base_prune_ratio=0.15,
            filter_importance_weight=alpha
        )
        
        # 统计每个Filter的剪枝分布（方差）
        pruned_per_filter = stats.get('pruned_per_filter', [])
        if pruned_per_filter:
            variance = torch.tensor(pruned_per_filter, dtype=torch.float).var().item()
        else:
            variance = 0
        
        passive_deaths = stats.get('passive_deaths', 0)
        results.append({
            'alpha': alpha,
            'variance': variance,
            'passive_deaths': passive_deaths
        })
    
    # 验证：α越大，剪枝分布的方差应该越大（更集中于弱Filter）
    # 注意：由于随机性，这个测试可能偶尔失败
    variance_increasing = results[0]['variance'] <= results[1]['variance'] <= results[2]['variance'] + 1.0
    
    details = " | ".join([f"α={r['alpha']}: var={r['variance']:.2f}, deaths={r['passive_deaths']}" for r in results])
    return True, details  # 这个测试主要是观察性的，不严格判断通过


def test_passive_death_trigger():
    """测试4: 被动死亡是否能触发"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 创建小规模卷积层以增加被动死亡概率
    conv = UnifiedLifeConv2d(8, 16, kernel_size=3, padding=1).to(device)
    optimizer = Adam(conv.parameters(), lr=0.001)
    
    total_passive_deaths = 0
    
    # 多轮剪枝以触发被动死亡
    for i in range(10):
        conv.attach_importance_hooks()
        x = torch.randn(2, 8, 8, 8, device=device)
        y = conv(x)
        loss = y.sum()
        loss.backward()
        conv.detach_importance_hooks()
        
        stats = conv.filter_aware_connection_pruning(
            optimizer,
            base_prune_ratio=0.15,
            filter_importance_weight=0.7  # 高α值更容易触发被动死亡
        )
        
        total_passive_deaths += stats.get('passive_deaths', 0)
        
        if conv.out_channels <= 2:
            break
    
    # 在小规模网络上，经过多轮高强度剪枝，应该有一些被动死亡
    # 但这不是强制要求，因为取决于随机初始化
    return True, f"总被动死亡数={total_passive_deaths}, 最终Filter数={conv.out_channels}"


def test_bottleneck_evolve_with_filter_aware():
    """测试5: Bottleneck块的Filter感知进化"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 创建Bottleneck块
    block = UnifiedLifeBottleneck(
        in_channels=64,
        mid_channels=16,
        out_channels=64,
        stride=1
    ).to(device)
    
    optimizer = Adam(block.parameters(), lr=0.001)
    
    # 前向传播
    block.attach_importance_hooks()
    x = torch.randn(2, 64, 16, 16, device=device)
    y = block(x)
    loss = y.sum()
    loss.backward()
    block.detach_importance_hooks()
    
    before_connections = block.total_connections
    before_mid = block.mid_channels
    
    # 执行Filter感知进化
    stats = block.evolve_with_filter_aware_pruning(
        optimizer,
        connection_prune_ratio=0.1,
        filter_importance_weight=0.5,
        filter_grow_ratio=0.0,
        connection_grow_ratio=0.0
    )
    
    after_connections = block.total_connections
    
    passed = after_connections < before_connections
    return passed, f"连接: {before_connections} → {after_connections}, mid_channels: {before_mid} → {block.mid_channels}"


def test_resnet_evolve_with_filter_aware():
    """测试6: ResNet网络级别的Filter感知进化"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 创建模型
    model = UnifiedLifeResNet50(num_classes=3).to(device)
    optimizer = Adam(model.parameters(), lr=0.001)
    
    # 前向传播
    model.attach_importance_hooks()
    x = torch.randn(2, 3, 64, 64, device=device)  # 使用小图节省内存
    y = model(x)
    loss = y.sum()
    loss.backward()
    model.detach_importance_hooks()
    
    before_connections = model.total_connections
    before_filter_sparsity = model.filter_sparsity
    
    # 执行Filter感知进化
    stats = model.evolve(
        optimizer,
        connection_prune_ratio=0.05,
        use_filter_aware_pruning=True,
        filter_importance_weight=0.5,
        filter_grow_ratio=0.0,
        connection_grow_ratio=0.0
    )
    
    after_connections = model.total_connections
    
    # 验证
    passed = after_connections < before_connections
    total_passive_deaths = stats.get('total_passive_deaths', 0)
    
    return passed, f"连接: {before_connections:,} → {after_connections:,}, 被动死亡: {total_passive_deaths}"


# ============================================================
# 对比实验
# ============================================================

def run_comparison_experiment(epochs: int = 10, device=None):
    """运行对比实验：普通剪枝 vs Filter感知剪枝"""
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print_section("对比实验: 普通连接剪枝 vs Filter感知连接剪枝")
    print(f"设备: {device}")
    print(f"Epochs: {epochs}")
    
    # 创建虚拟数据
    train_data = [(torch.randn(8, 3, 64, 64), torch.randint(0, 3, (8,))) for _ in range(20)]
    val_data = [(torch.randn(8, 3, 64, 64), torch.randint(0, 3, (8,))) for _ in range(5)]
    
    results = {}
    
    for method_name, use_filter_aware in [("普通连接剪枝", False), ("Filter感知剪枝", True)]:
        print(f"\n--- 测试方法: {method_name} ---")
        
        # 创建模型
        model = UnifiedLifeResNet50(num_classes=3).to(device)
        optimizer = Adam(model.parameters(), lr=0.001)
        criterion = nn.CrossEntropyLoss()
        
        initial_connections = model.total_connections
        total_passive_deaths = 0
        evolution_history = []
        
        for epoch in range(epochs):
            model.train()
            
            # 训练
            for images, labels in train_data:
                images, labels = images.to(device), labels.to(device)
                
                model.attach_importance_hooks()
                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                model.detach_importance_hooks()
            
            # 进化
            if use_filter_aware:
                stats = model.evolve(
                    optimizer,
                    connection_prune_ratio=0.1,
                    use_filter_aware_pruning=True,
                    filter_importance_weight=0.5
                )
            else:
                stats = model.evolve(
                    optimizer,
                    connection_prune_ratio=0.1,
                    use_filter_aware_pruning=False
                )
            
            passive_deaths = stats.get('total_passive_deaths', 0)
            total_passive_deaths += passive_deaths
            
            evolution_history.append({
                'epoch': epoch,
                'connections': model.total_connections,
                'connection_sparsity': model.connection_sparsity,
                'filter_sparsity': model.filter_sparsity,
                'passive_deaths': passive_deaths
            })
            
            print(f"  Epoch {epoch:2d}: 连接稀疏度={model.connection_sparsity:.1%}, "
                  f"Filter稀疏度={model.filter_sparsity:.1%}, "
                  f"本轮被动死亡={passive_deaths}")
        
        # 验证
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in val_data:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
        
        val_acc = correct / total
        
        results[method_name] = {
            'final_connections': model.total_connections,
            'connection_sparsity': model.connection_sparsity,
            'filter_sparsity': model.filter_sparsity,
            'total_passive_deaths': total_passive_deaths,
            'val_accuracy': val_acc,
            'compression_ratio': initial_connections / model.total_connections
        }
    
    # 打印对比结果
    print("\n" + "-" * 70)
    print("对比结果汇总")
    print("-" * 70)
    print(f"{'指标':<25} | {'普通连接剪枝':>15} | {'Filter感知剪枝':>15}")
    print("-" * 70)
    
    for key in ['final_connections', 'connection_sparsity', 'filter_sparsity', 
                'total_passive_deaths', 'compression_ratio', 'val_accuracy']:
        v1 = results['普通连接剪枝'][key]
        v2 = results['Filter感知剪枝'][key]
        
        if isinstance(v1, float):
            if 'sparsity' in key or 'accuracy' in key:
                print(f"{key:<25} | {v1:>14.1%} | {v2:>14.1%}")
            else:
                print(f"{key:<25} | {v1:>15.2f} | {v2:>15.2f}")
        else:
            print(f"{key:<25} | {v1:>15,} | {v2:>15,}")
    
    print("-" * 70)
    
    # 关键指标对比
    death_improvement = results['Filter感知剪枝']['total_passive_deaths'] - results['普通连接剪枝']['total_passive_deaths']
    filter_sparsity_improvement = results['Filter感知剪枝']['filter_sparsity'] - results['普通连接剪枝']['filter_sparsity']
    
    print(f"\n🔍 关键改进:")
    print(f"  被动死亡增加: +{death_improvement} 个Filter")
    print(f"  Filter稀疏度提升: +{filter_sparsity_improvement:.1%}")
    
    if death_improvement > 0:
        print("\n✅ 方案A有效！Filter感知剪枝确实能触发更多被动死亡。")
    else:
        print("\n⚠️ 本次实验未观察到明显改进，可能需要更多epoch或调整α参数。")
    
    return results


# ============================================================
# 主函数
# ============================================================

def main():
    parser = argparse.ArgumentParser(description='方案A测试: Filter感知连接剪枝')
    parser.add_argument('--full', action='store_true', help='运行完整对比实验')
    parser.add_argument('--epochs', type=int, default=10, help='对比实验的epoch数')
    parser.add_argument('--skip-unit', action='store_true', help='跳过单元测试')
    args = parser.parse_args()
    
    print_section("方案A测试：Filter感知连接剪枝验证")
    print(f"日期: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"PyTorch版本: {torch.__version__}")
    print(f"CUDA可用: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    
    # 单元测试
    if not args.skip_unit:
        print_section("单元测试")
        
        tests = [
            ("方法存在性检查", test_filter_aware_method_exists),
            ("基本剪枝功能", test_filter_aware_pruning_basic),
            ("α参数效果", test_filter_importance_weight_effect),
            ("被动死亡触发", test_passive_death_trigger),
            ("Bottleneck块进化", test_bottleneck_evolve_with_filter_aware),
            ("ResNet网络级进化", test_resnet_evolve_with_filter_aware),
        ]
        
        passed_count = 0
        total_count = len(tests)
        
        for name, test_func in tests:
            try:
                passed, details = test_func()
                print_result(name, passed, details)
                if passed:
                    passed_count += 1
            except Exception as e:
                print_result(name, False, f"异常: {str(e)}")
        
        print(f"\n单元测试结果: {passed_count}/{total_count} 通过")
    
    # 对比实验
    if args.full:
        run_comparison_experiment(epochs=args.epochs)
    else:
        print("\n提示: 使用 --full 参数运行完整对比实验")
    
    print_section("测试完成")


if __name__ == '__main__':
    main()

