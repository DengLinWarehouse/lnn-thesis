"""
MNIST 多层级联同步实验
=======================

验证 SparseEvolutionaryWrapper 的级联同步功能。
当神经元死亡时，自动调整下游层的输入维度。

实验目标：
1. 验证多层 SparseLifeLinear 的级联同步
2. 验证 Sparse -> Dense 的级联同步
3. 观察神经元死亡和维度变化

创建日期: 2025-12-16
"""

import sys
import os
import time
from pathlib import Path

# 添加项目根目录到 path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import csv
from datetime import datetime

from src.core.sparse_life_linear import SparseLifeLinear
from src.core.sparse_evolutionary_wrapper import SparseEvolutionaryWrapper


class CascadeSparseMLP(nn.Module):
    """
    多层稀疏 MLP，用于验证级联同步
    
    结构：784 -> 256 (Sparse) -> 128 (Sparse) -> 10 (Dense)
    """
    
    def __init__(self):
        super().__init__()
        # 稀疏层 1：784 -> 256
        self.fc1 = SparseLifeLinear(784, 256)
        # 稀疏层 2：256 -> 128
        self.fc2 = SparseLifeLinear(256, 128)
        # 输出层（Dense）：128 -> 10
        self.fc3 = nn.Linear(128, 10)
        
    def forward(self, x):
        x = x.view(x.size(0), -1)  # Flatten
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x


def get_mnist_loaders(batch_size: int = 64):
    """获取 MNIST 数据加载器"""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    train_dataset = datasets.MNIST(
        root=str(project_root / 'data'),
        train=True,
        download=True,
        transform=transform
    )
    
    test_dataset = datasets.MNIST(
        root=str(project_root / 'data'),
        train=False,
        transform=transform
    )
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, test_loader


def evaluate(model, test_loader, device):
    """评估模型精度"""
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            pred = output.argmax(dim=1)
            correct += (pred == target).sum().item()
            total += target.size(0)
    
    return correct / total


def train_epoch(model, train_loader, optimizer, criterion, device):
    """训练一个 epoch"""
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        pred = output.argmax(dim=1)
        correct += (pred == target).sum().item()
        total += target.size(0)
    
    return total_loss / len(train_loader), correct / total


def main():
    # ========== 配置 ==========
    config = {
        'batch_size': 64,
        'epochs': 30,
        'lr': 0.001,
        'prune_ratio': 0.15,       # 每次剪枝 15% 的连接（更激进以触发神经元死亡）
        'grow_ratio': 0.2,         # 生长回 20% 的剪枝量
        'evolution_start': 3,      # 从第 3 个 epoch 开始进化
        'evolution_freq': 2,       # 每 2 个 epoch 进化一次
        'enable_neuron_death': True,  # 启用神经元死亡删除
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    }
    
    print("="*60)
    print("MNIST 多层级联同步实验 - SparseEvolutionaryWrapper 验证")
    print("="*60)
    print(f"配置: {config}")
    print(f"设备: {config['device']}")
    
    # ========== 准备 ==========
    device = torch.device(config['device'])
    
    # 创建输出目录
    output_dir = Path(__file__).parent / 'results'
    output_dir.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    # 数据
    train_loader, test_loader = get_mnist_loaders(config['batch_size'])
    
    # 模型
    model = CascadeSparseMLP().to(device)
    
    # 优化器和损失
    optimizer = torch.optim.Adam(model.parameters(), lr=config['lr'])
    criterion = nn.CrossEntropyLoss()
    
    # 进化包装器
    wrapper = SparseEvolutionaryWrapper(optimizer, model, importance_beta=0.99)
    
    # 建立级联关系
    wrapper.chain_layers(model.fc1, model.fc2)  # fc1 -> fc2
    wrapper.chain_layers(model.fc2, model.fc3)  # fc2 -> fc3 (Dense)
    
    wrapper.attach_hooks()
    
    # ========== 初始状态 ==========
    print("\n" + "-"*60)
    print("初始网络结构:")
    print("-"*60)
    print(f"fc1: {model.fc1.in_features} -> {model.fc1.out_features}, "
          f"连接={model.fc1.num_connections}")
    print(f"fc2: {model.fc2.in_features} -> {model.fc2.out_features}, "
          f"连接={model.fc2.num_connections}")
    print(f"fc3: {model.fc3.in_features} -> {model.fc3.out_features} (Dense)")
    
    # ========== 训练 ==========
    print("\n" + "-"*60)
    print("开始训练...")
    print("-"*60)
    
    history = []
    
    for epoch in range(config['epochs']):
        epoch_start = time.time()
        
        # 训练
        train_loss, train_acc = train_epoch(
            model, train_loader, optimizer, criterion, device
        )
        
        # 评估
        test_acc = evaluate(model, test_loader, device)
        
        epoch_time = time.time() - epoch_start
        
        # 进化
        evolution_stats = None
        if epoch >= config['evolution_start'] and \
           (epoch - config['evolution_start']) % config['evolution_freq'] == 0:
            
            print(f"\n  >>> 执行进化 (Epoch {epoch}) <<<")
            evolution_stats = wrapper.evolve(
                prune_ratio=config['prune_ratio'],
                grow_ratio=config['grow_ratio'],
                enable_neuron_death=config['enable_neuron_death']
            )
            
            # 打印进化结果
            print(f"      连接剪枝: {evolution_stats['total_pruned_connections']}")
            print(f"      连接生长: {evolution_stats['total_grown_connections']}")
            print(f"      神经元删除: {evolution_stats['total_pruned_neurons']}")
            print(f"      当前结构:")
            print(f"        fc1: {model.fc1.in_features}->{model.fc1.out_features}, "
                  f"conn={model.fc1.num_connections}, sparse={model.fc1.sparsity:.1%}")
            print(f"        fc2: {model.fc2.in_features}->{model.fc2.out_features}, "
                  f"conn={model.fc2.num_connections}, sparse={model.fc2.sparsity:.1%}")
            print(f"        fc3: {model.fc3.in_features}->{model.fc3.out_features} (Dense)")
        
        # 记录
        record = {
            'epoch': epoch,
            'train_loss': train_loss,
            'train_acc': train_acc,
            'test_acc': test_acc,
            'fc1_out': model.fc1.out_features,
            'fc1_conn': model.fc1.num_connections,
            'fc1_sparsity': model.fc1.sparsity,
            'fc2_in': model.fc2.in_features,
            'fc2_out': model.fc2.out_features,
            'fc2_conn': model.fc2.num_connections,
            'fc2_sparsity': model.fc2.sparsity,
            'fc3_in': model.fc3.in_features,
            'epoch_time': epoch_time,
            'pruned_conn': evolution_stats['total_pruned_connections'] if evolution_stats else 0,
            'grown_conn': evolution_stats['total_grown_connections'] if evolution_stats else 0,
            'pruned_neurons': evolution_stats['total_pruned_neurons'] if evolution_stats else 0,
        }
        history.append(record)
        
        print(f"Epoch {epoch:2d} | "
              f"Loss: {train_loss:.4f} | "
              f"Train: {train_acc:.2%} | "
              f"Test: {test_acc:.2%} | "
              f"fc1: {model.fc1.out_features} | "
              f"fc2: {model.fc2.in_features}->{model.fc2.out_features} | "
              f"fc3_in: {model.fc3.in_features} | "
              f"Time: {epoch_time:.1f}s")
    
    # ========== 结果 ==========
    wrapper.detach_hooks()
    
    print("\n" + "="*60)
    print("实验完成")
    print("="*60)
    
    summary = wrapper.get_summary()
    print(f"总剪枝连接: {summary['total_pruned_connections']}")
    print(f"总生长连接: {summary['total_grown_connections']}")
    print(f"总删除神经元: {summary['total_pruned_neurons']}")
    print(f"最佳测试精度: {max(h['test_acc'] for h in history):.2%}")
    
    print("\n最终网络结构:")
    print(f"  fc1: 784 -> {model.fc1.out_features}, "
          f"连接={model.fc1.num_connections}, 稀疏度={model.fc1.sparsity:.1%}")
    print(f"  fc2: {model.fc2.in_features} -> {model.fc2.out_features}, "
          f"连接={model.fc2.num_connections}, 稀疏度={model.fc2.sparsity:.1%}")
    print(f"  fc3: {model.fc3.in_features} -> 10 (Dense)")
    
    # 验证级联同步
    print("\n级联同步验证:")
    fc1_out = model.fc1.out_features
    fc2_in = model.fc2.in_features
    fc2_out = model.fc2.out_features
    fc3_in = model.fc3.in_features
    
    sync_ok = (fc1_out == fc2_in) and (fc2_out == fc3_in)
    if sync_ok:
        print(f"  ✅ 级联同步正确: fc1_out({fc1_out}) == fc2_in({fc2_in}), "
              f"fc2_out({fc2_out}) == fc3_in({fc3_in})")
    else:
        print(f"  ❌ 级联同步错误: fc1_out({fc1_out}) != fc2_in({fc2_in}) 或 "
              f"fc2_out({fc2_out}) != fc3_in({fc3_in})")
    
    # 保存日志
    log_file = output_dir / f'cascade_log_{timestamp}.csv'
    with open(log_file, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)
    print(f"\n日志已保存: {log_file}")
    
    # 绘制图表
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    epochs = [h['epoch'] for h in history]
    
    # 精度曲线
    axes[0, 0].plot(epochs, [h['train_acc'] for h in history], 'b-', label='Train')
    axes[0, 0].plot(epochs, [h['test_acc'] for h in history], 'r-', label='Test')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Accuracy')
    axes[0, 0].set_title('Training & Test Accuracy')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # 损失曲线
    axes[0, 1].plot(epochs, [h['train_loss'] for h in history], 'g-')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Loss')
    axes[0, 1].set_title('Training Loss')
    axes[0, 1].grid(True)
    
    # 神经元数量变化
    axes[0, 2].plot(epochs, [h['fc1_out'] for h in history], 'b-', label='fc1_out', linewidth=2)
    axes[0, 2].plot(epochs, [h['fc2_in'] for h in history], 'b--', label='fc2_in')
    axes[0, 2].plot(epochs, [h['fc2_out'] for h in history], 'r-', label='fc2_out', linewidth=2)
    axes[0, 2].plot(epochs, [h['fc3_in'] for h in history], 'r--', label='fc3_in')
    axes[0, 2].set_xlabel('Epoch')
    axes[0, 2].set_ylabel('Neurons')
    axes[0, 2].set_title('Neuron Count Evolution (Cascade Sync)')
    axes[0, 2].legend()
    axes[0, 2].grid(True)
    
    # fc1 连接数和稀疏度
    ax1 = axes[1, 0]
    ax1.plot(epochs, [h['fc1_conn'] for h in history], 'm-', linewidth=2)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Connections', color='m')
    ax1.set_title('fc1: Connections & Sparsity')
    ax1.grid(True)
    ax2 = ax1.twinx()
    ax2.plot(epochs, [h['fc1_sparsity'] * 100 for h in history], 'c--')
    ax2.set_ylabel('Sparsity (%)', color='c')
    
    # fc2 连接数和稀疏度
    ax1 = axes[1, 1]
    ax1.plot(epochs, [h['fc2_conn'] for h in history], 'm-', linewidth=2)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Connections', color='m')
    ax1.set_title('fc2: Connections & Sparsity')
    ax1.grid(True)
    ax2 = ax1.twinx()
    ax2.plot(epochs, [h['fc2_sparsity'] * 100 for h in history], 'c--')
    ax2.set_ylabel('Sparsity (%)', color='c')
    
    # 每次进化的变化
    evolution_epochs = [h['epoch'] for h in history if h['pruned_neurons'] > 0]
    pruned_neurons = [h['pruned_neurons'] for h in history if h['pruned_neurons'] > 0]
    
    axes[1, 2].bar(evolution_epochs, pruned_neurons, color='red', alpha=0.7)
    axes[1, 2].set_xlabel('Epoch')
    axes[1, 2].set_ylabel('Pruned Neurons')
    axes[1, 2].set_title('Neuron Deaths per Evolution')
    axes[1, 2].grid(True)
    
    plt.tight_layout()
    
    fig_file = output_dir / f'cascade_curves_{timestamp}.png'
    plt.savefig(fig_file, dpi=150)
    print(f"图表已保存: {fig_file}")
    
    plt.show()
    
    return history, summary


if __name__ == '__main__':
    history, summary = main()

