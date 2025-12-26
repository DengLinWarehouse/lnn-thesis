"""
MNIST 单层稀疏连接实验
=======================

验证 SparseLifeLinear 的连接级物理剪枝功能。

实验目标：
1. 验证训练收敛性
2. 验证剪枝功能（动态删除连接）
3. 验证生长功能（动态添加连接）
4. 观察连接数量的动态变化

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
from src.core.connection_importance import ConnectionImportanceEvaluator, SparseEvolutionController


class SparseMLP(nn.Module):
    """使用 SparseLifeLinear 的简单 MLP"""
    
    def __init__(self, hidden_size: int = 256):
        super().__init__()
        # 输入层：784 -> hidden_size (稀疏)
        self.fc1 = SparseLifeLinear(784, hidden_size)
        # 输出层：hidden_size -> 10 (普通 Dense，保持稳定)
        self.fc2 = nn.Linear(hidden_size, 10)
        
    def forward(self, x):
        x = x.view(x.size(0), -1)  # Flatten
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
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


def train_epoch(model, train_loader, optimizer, criterion, device, 
                controller: SparseEvolutionController):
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
        'hidden_size': 256,
        'batch_size': 64,
        'epochs': 30,
        'lr': 0.001,
        'prune_ratio': 0.1,      # 每次剪枝 10% 的连接
        'grow_ratio': 0.3,        # 生长回 30% 的剪枝数量
        'evolution_start': 3,     # 从第 3 个 epoch 开始进化
        'evolution_freq': 2,      # 每 2 个 epoch 进化一次
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    }
    
    print("="*60)
    print("MNIST 稀疏连接实验 - SparseLifeLinear 验证")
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
    model = SparseMLP(hidden_size=config['hidden_size']).to(device)
    
    # 优化器和损失
    optimizer = torch.optim.Adam(model.parameters(), lr=config['lr'])
    criterion = nn.CrossEntropyLoss()
    
    # 进化控制器
    controller = SparseEvolutionController(
        model.fc1,
        importance_beta=0.99,
        min_connections_ratio=0.05
    )
    controller.attach()
    
    # ========== 训练 ==========
    print("\n" + "-"*60)
    print("开始训练...")
    print("-"*60)
    
    history = []
    
    initial_connections = model.fc1.num_connections
    print(f"初始连接数: {initial_connections}")
    print(f"初始稀疏度: {model.fc1.sparsity:.2%}")
    
    for epoch in range(config['epochs']):
        epoch_start = time.time()
        
        # 训练
        train_loss, train_acc = train_epoch(
            model, train_loader, optimizer, criterion, device, controller
        )
        
        # 评估
        test_acc = evaluate(model, test_loader, device)
        
        epoch_time = time.time() - epoch_start
        
        # 进化
        evolution_stats = None
        if epoch >= config['evolution_start'] and \
           (epoch - config['evolution_start']) % config['evolution_freq'] == 0:
            
            print(f"\n  >>> 执行进化 (Epoch {epoch}) <<<")
            evolution_stats = controller.evolve(
                optimizer,
                prune_ratio=config['prune_ratio'],
                grow_ratio=config['grow_ratio']
            )
            print(f"      剪枝: {evolution_stats['pruned']}, "
                  f"生长: {evolution_stats['grown']}, "
                  f"当前连接: {evolution_stats['after_connections']}, "
                  f"稀疏度: {evolution_stats['after_sparsity']:.2%}")
        
        # 记录
        record = {
            'epoch': epoch,
            'train_loss': train_loss,
            'train_acc': train_acc,
            'test_acc': test_acc,
            'connections': model.fc1.num_connections,
            'sparsity': model.fc1.sparsity,
            'epoch_time': epoch_time,
            'pruned': evolution_stats['pruned'] if evolution_stats else 0,
            'grown': evolution_stats['grown'] if evolution_stats else 0,
        }
        history.append(record)
        
        print(f"Epoch {epoch:2d} | "
              f"Loss: {train_loss:.4f} | "
              f"Train: {train_acc:.2%} | "
              f"Test: {test_acc:.2%} | "
              f"Conn: {model.fc1.num_connections:6d} | "
              f"Sparse: {model.fc1.sparsity:.1%} | "
              f"Time: {epoch_time:.1f}s")
    
    # ========== 结果 ==========
    controller.detach()
    
    print("\n" + "="*60)
    print("实验完成")
    print("="*60)
    
    summary = controller.get_summary()
    print(f"总剪枝连接: {summary['total_pruned']}")
    print(f"总生长连接: {summary['total_grown']}")
    print(f"净减少连接: {summary['net_reduction']}")
    print(f"最终连接数: {summary['current_connections']}")
    print(f"最终稀疏度: {summary['current_sparsity']:.2%}")
    print(f"最佳测试精度: {max(h['test_acc'] for h in history):.2%}")
    
    # 保存日志
    log_file = output_dir / f'training_log_{timestamp}.csv'
    with open(log_file, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)
    print(f"\n日志已保存: {log_file}")
    
    # 绘制图表
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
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
    
    # 连接数变化
    axes[1, 0].plot(epochs, [h['connections'] for h in history], 'm-', linewidth=2)
    axes[1, 0].axhline(y=initial_connections, color='gray', linestyle='--', 
                       label=f'Initial: {initial_connections}')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Number of Connections')
    axes[1, 0].set_title('Connection Evolution (Physical Pruning)')
    axes[1, 0].legend()
    axes[1, 0].grid(True)
    
    # 稀疏度变化
    axes[1, 1].plot(epochs, [h['sparsity'] * 100 for h in history], 'c-', linewidth=2)
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Sparsity (%)')
    axes[1, 1].set_title('Sparsity Evolution')
    axes[1, 1].grid(True)
    
    plt.tight_layout()
    
    fig_file = output_dir / f'training_curves_{timestamp}.png'
    plt.savefig(fig_file, dpi=150)
    print(f"图表已保存: {fig_file}")
    
    plt.show()
    
    return history, summary


if __name__ == '__main__':
    history, summary = main()

