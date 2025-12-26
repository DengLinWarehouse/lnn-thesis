"""
LNN 双模式进化演示
===================

同时演示：
1. 神经元级进化 (LifeLinear) - 物理删除/添加整个神经元
2. 连接级进化 (SparseLifeLinear) - 物理删除/添加单个连接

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

# 神经元级进化组件
from src.core.life_linear import LifeLinear
from src.core.optimizer_wrapper import EvolutionaryOptimizerWrapper

# 连接级进化组件
from src.core.sparse_life_linear import SparseLifeLinear

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================================================
# 配置
# ============================================================
CONFIG = {
    'batch_size': 100,
    'lr': 0.01,
    'momentum': 0.9,
    'epochs': 10,
    
    # 进化参数
    'warmup_epochs': 2,
    'evolution_freq': 2,
    'neuron_prune_ratio': 0.15,   # 神经元级剪枝比例
    'connection_prune_ratio': 0.10,  # 连接级剪枝比例
    'connection_grow_ratio': 0.05,   # 连接级生长比例
}


class HybridEvolutionMLP(nn.Module):
    """
    混合进化 MLP：
    - 前两层使用神经元级进化 (LifeLinear)
    - 后两层使用连接级进化 (SparseLifeLinear)
    """
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        
        # 神经元级进化层
        self.neuron_layer1 = LifeLinear(784, 512)
        self.act1 = nn.ReLU()
        
        # 连接级进化层
        self.sparse_layer1 = SparseLifeLinear(512, 256)
        self.act2 = nn.ReLU()
        self.sparse_layer2 = SparseLifeLinear(256, 10)

    def forward(self, x):
        x = self.flatten(x)
        x = self.act1(self.neuron_layer1(x))
        x = self.act2(self.sparse_layer1(x))
        x = self.sparse_layer2(x)
        return x


def print_header():
    print("\n" + "=" * 70)
    print("  LNN 双模式进化演示")
    print("  神经元级 (LifeLinear) + 连接级 (SparseLifeLinear)")
    print("=" * 70)
    print(f"  设备: {DEVICE}")
    print(f"  训练轮数: {CONFIG['epochs']}")
    print(f"  神经元剪枝比例: {CONFIG['neuron_prune_ratio']:.0%}")
    print(f"  连接剪枝比例: {CONFIG['connection_prune_ratio']:.0%}")
    print("=" * 70 + "\n")


def get_model_stats(model):
    """获取模型统计信息"""
    neuron_count = 0
    neuron_params = 0
    sparse_connections = 0
    sparse_sparsity = []
    
    for name, m in model.named_modules():
        if isinstance(m, LifeLinear):
            neuron_count += m.out_features
            neuron_params += m.weight.numel()
        elif isinstance(m, SparseLifeLinear):
            sparse_connections += m.num_connections
            sparse_sparsity.append(m.sparsity)
    
    avg_sparsity = sum(sparse_sparsity) / len(sparse_sparsity) if sparse_sparsity else 0
    
    return {
        'neuron_count': neuron_count,
        'neuron_params': neuron_params,
        'sparse_connections': sparse_connections,
        'avg_sparsity': avg_sparsity
    }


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


def train():
    print_header()
    
    # 数据
    print("[1/4] 加载数据...")
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST('./data', train=False, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=CONFIG['batch_size'], shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=CONFIG['batch_size'], shuffle=False)
    
    # 模型
    print("[2/4] 初始化混合进化模型...")
    model = HybridEvolutionMLP().to(DEVICE)
    
    initial_stats = get_model_stats(model)
    print(f"      神经元层: neuron_layer1 (784 -> 512)")
    print(f"      稀疏层: sparse_layer1 (512 -> 256), sparse_layer2 (256 -> 10)")
    print(f"      初始神经元: {initial_stats['neuron_count']}")
    print(f"      初始连接: {initial_stats['sparse_connections']}")
    
    # 优化器
    print("\n[3/4] 配置进化优化器...")
    optimizer = optim.SGD(model.parameters(), lr=CONFIG['lr'], momentum=CONFIG['momentum'])
    wrapper = EvolutionaryOptimizerWrapper(optimizer, model)
    
    # 链接神经元层到稀疏层
    wrapper.chain_layers(model.neuron_layer1, model.sparse_layer1)
    
    criterion = nn.CrossEntropyLoss()
    
    # 训练
    print("\n[4/4] 开始训练...")
    print("-" * 70)
    
    for epoch in range(CONFIG['epochs']):
        epoch_start = time.time()
        model.train()
        
        is_evolution_epoch = (
            epoch >= CONFIG['warmup_epochs'] and
            (epoch - CONFIG['warmup_epochs']) % CONFIG['evolution_freq'] == 0
        )
        
        if is_evolution_epoch:
            wrapper.attach_hooks()
        
        # 训练
        total_loss = 0
        correct = 0
        total = 0
        
        for data, target in train_loader:
            data, target = data.to(DEVICE), target.to(DEVICE)
            
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()
            total += target.size(0)
        
        train_acc = 100. * correct / total
        
        # 进化
        evolution_info = ""
        if is_evolution_epoch:
            # 1. 神经元级剪枝
            neuron_stats = wrapper.prune_global(prune_ratio=CONFIG['neuron_prune_ratio'])
            neuron_pruned = neuron_stats.get('total_pruned', 0)
            
            # 2. 连接级剪枝（直接在稀疏层上操作）
            conn_pruned = 0
            conn_grown = 0
            
            for layer in [model.sparse_layer1, model.sparse_layer2]:
                # 剪枝
                n_prune = int(layer.num_connections * CONFIG['connection_prune_ratio'])
                if n_prune > 0:
                    layer.prune_connections(n_prune, optimizer)
                    conn_pruned += n_prune
                
                # 生长
                n_grow = int(layer.num_connections * CONFIG['connection_grow_ratio'])
                if n_grow > 0:
                    layer.grow_connections(n_grow, optimizer)
                    conn_grown += n_grow
            
            wrapper.detach_hooks()
            wrapper.reset_fisher_stats()
            
            evolution_info = f" | 神经元剪枝: {neuron_pruned}, 连接剪枝: {conn_pruned}, 连接生长: {conn_grown}"
        
        # 评估
        test_acc = evaluate(model, test_loader)
        stats = get_model_stats(model)
        epoch_time = time.time() - epoch_start
        
        phase = "[Evolution]" if is_evolution_epoch else ""
        print(f"\nEpoch {epoch:2d}/{CONFIG['epochs']-1} {phase}")
        print(f"  训练: Acc={train_acc:.2f}%, 测试: Acc={test_acc:.2f}%")
        print(f"  神经元: {stats['neuron_count']}, 连接: {stats['sparse_connections']}, "
              f"稀疏度: {stats['avg_sparsity']:.1%}")
        if evolution_info:
            print(f"  进化:{evolution_info}")
        print(f"  耗时: {epoch_time:.2f}s")
    
    # 完成
    print("\n" + "=" * 70)
    print("  训练完成！")
    print("=" * 70)
    
    final_stats = get_model_stats(model)
    print(f"\n  最终结构:")
    print(f"    neuron_layer1: 784 -> {model.neuron_layer1.out_features}")
    print(f"    sparse_layer1: {model.sparse_layer1.in_features} -> {model.sparse_layer1.out_features} "
          f"({model.sparse_layer1.num_connections} 连接, {model.sparse_layer1.sparsity:.1%} 稀疏)")
    print(f"    sparse_layer2: {model.sparse_layer2.in_features} -> {model.sparse_layer2.out_features} "
          f"({model.sparse_layer2.num_connections} 连接, {model.sparse_layer2.sparsity:.1%} 稀疏)")
    
    print(f"\n  神经元变化: {initial_stats['neuron_count']} -> {final_stats['neuron_count']} "
          f"({(final_stats['neuron_count']/initial_stats['neuron_count']-1)*100:+.1f}%)")
    print(f"  连接变化: {initial_stats['sparse_connections']} -> {final_stats['sparse_connections']} "
          f"({(final_stats['sparse_connections']/initial_stats['sparse_connections']-1)*100:+.1f}%)")
    print(f"  最终测试准确率: {evaluate(model, test_loader):.2f}%")


if __name__ == '__main__':
    train()

