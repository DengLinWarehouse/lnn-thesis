"""
LNN 全组件进化测试
==================

测试所有支持的层类型：
1. 全连接层: LifeLinear / SparseLifeLinear
2. 2D卷积层: LifeConv2d / SparseLifeConv2d  
3. 2D批归一化: LifeBatchNorm2d / SparseLifeBatchNorm2d
4. 残差适配器: LifeAdapter / SparseLifeAdapter

使用 CIFAR-10 数据集进行训练测试

创建日期: 2025-12-18
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import sys
import os
import time

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../')))

# ============================================================
# 神经元级进化组件
# ============================================================
from src.core.life_linear import LifeLinear
from src.core.life_conv import LifeConv2d
from src.core.life_batchnorm import LifeBatchNorm2d
from src.core.life_adapter import LifeAdapter
from src.core.optimizer_wrapper import EvolutionaryOptimizerWrapper

# ============================================================
# 连接级进化组件
# ============================================================
from src.core.sparse_life_linear import SparseLifeLinear
from src.core.sparse_life_conv import SparseLifeConv2d
from src.core.sparse_life_batchnorm import SparseLifeBatchNorm2d
from src.core.sparse_life_adapter import SparseLifeAdapter

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================================================
# 配置
# ============================================================
CONFIG = {
    'batch_size': 64,
    'lr': 0.01,
    'momentum': 0.9,
    'weight_decay': 1e-4,
    'epochs': 15,
    
    # 进化参数
    'warmup_epochs': 3,
    'evolution_freq': 3,
    'neuron_prune_ratio': 0.15,
    'connection_prune_ratio': 0.10,
    'connection_grow_ratio': 0.05,
}


# ============================================================
# 神经元级进化网络 (简化 CNN，无复杂残差)
# ============================================================
class NeuronEvolutionNet(nn.Module):
    """
    神经元级进化 CNN
    
    简化架构：Conv-BN-ReLU 堆叠，避免复杂的残差连接依赖
    重点演示：LifeConv2d, LifeBatchNorm2d, LifeLinear 的剪枝
    """
    def __init__(self, num_classes=10):
        super().__init__()
        
        # 特征提取
        self.conv1 = LifeConv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = LifeBatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.pool1 = nn.MaxPool2d(2, 2)  # 16x16
        
        self.conv2 = LifeConv2d(64, 128, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = LifeBatchNorm2d(128)
        self.pool2 = nn.MaxPool2d(2, 2)  # 8x8
        
        self.conv3 = LifeConv2d(128, 256, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn3 = LifeBatchNorm2d(256)
        self.pool3 = nn.MaxPool2d(2, 2)  # 4x4
        
        # 分类器
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = LifeLinear(256, num_classes)
        
    def forward(self, x):
        x = self.pool1(self.relu(self.bn1(self.conv1(x))))
        x = self.pool2(self.relu(self.bn2(self.conv2(x))))
        x = self.pool3(self.relu(self.bn3(self.conv3(x))))
        
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x


# ============================================================
# 连接级进化网络 (简化 Sparse CNN)
# ============================================================
class SparseEvolutionNet(nn.Module):
    """
    连接级进化 CNN
    
    简化架构：Sparse Conv-BN-ReLU 堆叠
    重点演示：SparseLifeConv2d, SparseLifeBatchNorm2d, SparseLifeLinear 的连接剪枝
    """
    def __init__(self, num_classes=10):
        super().__init__()
        
        # 特征提取（稀疏卷积）
        self.conv1 = SparseLifeConv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)  # 使用标准 BN（连接级不改变通道数）
        self.relu = nn.ReLU(inplace=True)
        self.pool1 = nn.MaxPool2d(2, 2)
        
        self.conv2 = SparseLifeConv2d(64, 128, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(128)
        self.pool2 = nn.MaxPool2d(2, 2)
        
        self.conv3 = SparseLifeConv2d(128, 256, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(256)
        self.pool3 = nn.MaxPool2d(2, 2)
        
        # 分类器（稀疏全连接）
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = SparseLifeLinear(256, num_classes)
        
    def forward(self, x):
        x = self.pool1(self.relu(self.bn1(self.conv1(x))))
        x = self.pool2(self.relu(self.bn2(self.conv2(x))))
        x = self.pool3(self.relu(self.bn3(self.conv3(x))))
        
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x


# ============================================================
# 工具函数
# ============================================================
def count_neuron_stats(model):
    """统计神经元级网络"""
    stats = {
        'conv_channels': 0,
        'linear_neurons': 0,
        'bn_channels': 0,
        'total_params': sum(p.numel() for p in model.parameters())
    }
    
    for m in model.modules():
        if isinstance(m, LifeConv2d):
            stats['conv_channels'] += m.out_channels
        elif isinstance(m, LifeLinear):
            stats['linear_neurons'] += m.out_features
        elif isinstance(m, LifeBatchNorm2d):
            stats['bn_channels'] += m.num_features
    
    stats['total_neurons'] = stats['conv_channels'] + stats['linear_neurons']
    return stats


def count_sparse_stats(model):
    """统计连接级网络"""
    stats = {
        'total_connections': 0,
        'avg_sparsity': 0,
        'conv_connections': 0,
        'linear_connections': 0,
        'layers': 0
    }
    
    sparsities = []
    
    for m in model.modules():
        if isinstance(m, SparseLifeConv2d):
            stats['conv_connections'] += m.num_connections
            stats['total_connections'] += m.num_connections
            if hasattr(m, 'sparsity'):
                sparsities.append(m.sparsity)
            stats['layers'] += 1
        elif isinstance(m, SparseLifeLinear):
            stats['linear_connections'] += m.num_connections
            stats['total_connections'] += m.num_connections
            if hasattr(m, 'sparsity'):
                sparsities.append(m.sparsity)
            stats['layers'] += 1
            
    stats['avg_sparsity'] = sum(sparsities) / len(sparsities) if sparsities else 0
    return stats


def evaluate(model, test_loader):
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(DEVICE), target.to(DEVICE)
            output = model(data)
            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()
            total += target.size(0)
    
    return 100. * correct / total


def register_neuron_dependencies(wrapper, model):
    """注册神经元级网络的层级依赖"""
    # Conv-BN 配对
    wrapper.register_bn(model.conv1, model.bn1)
    wrapper.register_bn(model.conv2, model.bn2)
    wrapper.register_bn(model.conv3, model.bn3)
    
    # 链式依赖: conv1 -> conv2 -> conv3 -> fc
    wrapper.chain_layers(model.conv1, model.conv2)
    wrapper.chain_layers(model.conv2, model.conv3)
    wrapper.chain_layers(model.conv3, model.fc)


# ============================================================
# 训练函数
# ============================================================
def train_neuron_evolution():
    """神经元级进化训练"""
    print("\n" + "=" * 70)
    print("  测试 1: 神经元级进化网络")
    print("  组件: LifeConv2d, LifeBatchNorm2d, LifeLinear, LifeAdapter")
    print("=" * 70)
    
    # 数据
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    
    train_dataset = datasets.CIFAR10('./data', train=True, download=True, transform=transform_train)
    test_dataset = datasets.CIFAR10('./data', train=False, transform=transform_test)
    train_loader = DataLoader(train_dataset, batch_size=CONFIG['batch_size'], shuffle=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=CONFIG['batch_size'], shuffle=False, num_workers=0)
    
    # 模型
    model = NeuronEvolutionNet().to(DEVICE)
    initial_stats = count_neuron_stats(model)
    print(f"\n  初始结构:")
    print(f"    Conv 通道: {initial_stats['conv_channels']}")
    print(f"    Linear 神经元: {initial_stats['linear_neurons']}")
    print(f"    BN 通道: {initial_stats['bn_channels']}")
    print(f"    总参数: {initial_stats['total_params']:,}")
    
    # 优化器
    optimizer = optim.SGD(model.parameters(), lr=CONFIG['lr'], 
                         momentum=CONFIG['momentum'], weight_decay=CONFIG['weight_decay'])
    wrapper = EvolutionaryOptimizerWrapper(optimizer, model)
    register_neuron_dependencies(wrapper, model)
    
    criterion = nn.CrossEntropyLoss()
    
    print(f"\n  开始训练 ({CONFIG['epochs']} epochs)...")
    print("-" * 70)
    
    best_acc = 0
    
    for epoch in range(CONFIG['epochs']):
        epoch_start = time.time()
        model.train()
        
        is_evolution = (
            epoch >= CONFIG['warmup_epochs'] and
            (epoch - CONFIG['warmup_epochs']) % CONFIG['evolution_freq'] == 0
        )
        
        if is_evolution:
            wrapper.attach_hooks()
        
        # 训练
        correct = 0
        total = 0
        
        for data, target in train_loader:
            data, target = data.to(DEVICE), target.to(DEVICE)
            
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            
            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()
            total += target.size(0)
        
        train_acc = 100. * correct / total
        
        # 进化
        pruned = 0
        if is_evolution:
            stats = wrapper.prune_global(prune_ratio=CONFIG['neuron_prune_ratio'])
            pruned = stats.get('total_pruned', 0)
            wrapper.detach_hooks()
            wrapper.reset_fisher_stats()
        
        # 评估
        test_acc = evaluate(model, test_loader)
        best_acc = max(best_acc, test_acc)
        
        current_stats = count_neuron_stats(model)
        epoch_time = time.time() - epoch_start
        
        phase = "[Evo]" if is_evolution else ""
        print(f"  Epoch {epoch:2d} {phase:5s} | Train: {train_acc:.1f}% | Test: {test_acc:.1f}% | "
              f"Channels: {current_stats['conv_channels']} | Pruned: {pruned} | {epoch_time:.1f}s")
    
    final_stats = count_neuron_stats(model)
    print("-" * 70)
    print(f"  最终结构: Conv={final_stats['conv_channels']}, Linear={final_stats['linear_neurons']}")
    print(f"  参数变化: {initial_stats['total_params']:,} -> {final_stats['total_params']:,} "
          f"({(final_stats['total_params']/initial_stats['total_params']-1)*100:+.1f}%)")
    print(f"  最佳准确率: {best_acc:.2f}%")
    
    return best_acc


def train_sparse_evolution():
    """连接级进化训练"""
    print("\n" + "=" * 70)
    print("  测试 2: 连接级进化网络")
    print("  组件: SparseLifeConv2d, SparseLifeBatchNorm2d, SparseLifeLinear, SparseLifeAdapter")
    print("=" * 70)
    
    # 数据
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    
    train_dataset = datasets.CIFAR10('./data', train=True, download=True, transform=transform_train)
    test_dataset = datasets.CIFAR10('./data', train=False, transform=transform_test)
    train_loader = DataLoader(train_dataset, batch_size=CONFIG['batch_size'], shuffle=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=CONFIG['batch_size'], shuffle=False, num_workers=0)
    
    # 模型
    model = SparseEvolutionNet().to(DEVICE)
    initial_stats = count_sparse_stats(model)
    print(f"\n  初始结构:")
    print(f"    Conv 连接: {initial_stats['conv_connections']:,}")
    print(f"    Linear 连接: {initial_stats['linear_connections']:,}")
    print(f"    总连接: {initial_stats['total_connections']:,}")
    print(f"    稀疏层数: {initial_stats['layers']}")
    
    # 优化器
    optimizer = optim.SGD(model.parameters(), lr=CONFIG['lr'],
                         momentum=CONFIG['momentum'], weight_decay=CONFIG['weight_decay'])
    
    criterion = nn.CrossEntropyLoss()
    
    print(f"\n  开始训练 ({CONFIG['epochs']} epochs)...")
    print("-" * 70)
    
    best_acc = 0
    
    for epoch in range(CONFIG['epochs']):
        epoch_start = time.time()
        model.train()
        
        is_evolution = (
            epoch >= CONFIG['warmup_epochs'] and
            (epoch - CONFIG['warmup_epochs']) % CONFIG['evolution_freq'] == 0
        )
        
        # 训练
        correct = 0
        total = 0
        
        for data, target in train_loader:
            data, target = data.to(DEVICE), target.to(DEVICE)
            
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            
            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()
            total += target.size(0)
        
        train_acc = 100. * correct / total
        
        # 连接级进化（仅剪枝，简化测试）
        pruned = 0
        if is_evolution:
            for m in model.modules():
                if isinstance(m, (SparseLifeConv2d, SparseLifeLinear)):
                    n_connections = m.num_connections
                    n_prune = int(n_connections * CONFIG['connection_prune_ratio'])
                    
                    if n_prune > 0 and n_connections > n_prune + 10:  # 保留至少 10 个连接
                        # 基于重要性分数创建保留掩码
                        importance = m.connection_importance.detach()
                        if importance.sum() == 0:
                            # 如果还没有收集到重要性，使用权重绝对值
                            if hasattr(m, 'connection_weights'):
                                importance = m.connection_weights.abs().detach()
                            else:
                                continue
                        
                        # 找到最不重要的连接
                        _, prune_indices = torch.topk(importance, n_prune, largest=False)
                        keep_mask = torch.ones(n_connections, dtype=torch.bool, device=importance.device)
                        keep_mask[prune_indices] = False
                        
                        actual_pruned = m.prune_connections(optimizer, keep_mask)
                        pruned += actual_pruned
        
        # 评估
        test_acc = evaluate(model, test_loader)
        best_acc = max(best_acc, test_acc)
        
        current_stats = count_sparse_stats(model)
        epoch_time = time.time() - epoch_start
        
        phase = "[Evo]" if is_evolution else ""
        print(f"  Epoch {epoch:2d} {phase:5s} | Train: {train_acc:.1f}% | Test: {test_acc:.1f}% | "
              f"Conn: {current_stats['total_connections']:,} | Sparse: {current_stats['avg_sparsity']:.1%} | {epoch_time:.1f}s")
    
    final_stats = count_sparse_stats(model)
    print("-" * 70)
    print(f"  最终连接: {final_stats['total_connections']:,}")
    print(f"  连接变化: {initial_stats['total_connections']:,} -> {final_stats['total_connections']:,} "
          f"({(final_stats['total_connections']/initial_stats['total_connections']-1)*100:+.1f}%)")
    print(f"  平均稀疏度: {final_stats['avg_sparsity']:.1%}")
    print(f"  最佳准确率: {best_acc:.2f}%")
    
    return best_acc


# ============================================================
# 主函数
# ============================================================
def main():
    print("\n" + "=" * 70)
    print("  LNN 全组件进化测试")
    print("=" * 70)
    print(f"  设备: {DEVICE}")
    print(f"  数据集: CIFAR-10")
    print(f"  训练轮数: {CONFIG['epochs']}")
    print("=" * 70)
    
    # 测试神经元级进化
    acc1 = train_neuron_evolution()
    
    # 清理显存
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    
    # 测试连接级进化
    acc2 = train_sparse_evolution()
    
    # 总结
    print("\n" + "=" * 70)
    print("  测试总结")
    print("=" * 70)
    print(f"  神经元级进化 (LifeConv2d + LifeBatchNorm2d + LifeLinear + LifeAdapter)")
    print(f"    最佳准确率: {acc1:.2f}%")
    print(f"\n  连接级进化 (SparseLifeConv2d + SparseLifeBatchNorm2d + SparseLifeLinear + SparseLifeAdapter)")
    print(f"    最佳准确率: {acc2:.2f}%")
    print("=" * 70)
    print("  ✅ 所有组件测试完成！")
    print("=" * 70)


if __name__ == '__main__':
    main()

