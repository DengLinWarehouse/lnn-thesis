"""
MNIST 神经元级进化训练脚本
演示 LifeLinear 的动态剪枝和生长功能
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import sys
import os
import time

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from src.core.life_linear import LifeLinear
from src.core.optimizer_wrapper import EvolutionaryOptimizerWrapper

# ============================================================
# 配置
# ============================================================
CONFIG = {
    'batch_size': 100,
    'lr': 0.01,
    'momentum': 0.9,
    'epochs': 15,
    
    # 进化参数
    'warmup_epochs': 2,          # 预热期（不进化）
    'evolution_freq': 2,         # 进化频率（每 N 个 epoch）
    'prune_ratio': 0.2,          # 剪枝比例
    'grow_ratio': 0.1,           # 生长比例（可选）
    'enable_growth': False,      # 是否启用生长
    
    # 网络结构
    'hidden1': 1000,
    'hidden2': 500,
}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class LifeMLP(nn.Module):
    """带有 LifeLinear 的 MLP 网络"""
    def __init__(self, hidden1=1000, hidden2=500):
        super().__init__()
        self.flatten = nn.Flatten()
        self.layer1 = LifeLinear(784, hidden1)
        self.act1 = nn.ReLU()
        self.layer2 = LifeLinear(hidden1, hidden2)
        self.act2 = nn.ReLU()
        self.layer3 = LifeLinear(hidden2, 10)

    def forward(self, x):
        x = self.flatten(x)
        x = self.act1(self.layer1(x))
        x = self.act2(self.layer2(x))
        x = self.layer3(x)
        return x


def get_model_summary(model):
    """获取模型结构摘要"""
    total_neurons = 0
    total_params = 0
    layer_info = []
    
    for name, m in model.named_modules():
        if isinstance(m, LifeLinear):
            neurons = m.out_features
            params = m.weight.numel() + (m.bias.numel() if m.bias is not None else 0)
            total_neurons += neurons
            total_params += params
            layer_info.append({
                'name': name,
                'in': m.in_features,
                'out': m.out_features,
                'params': params
            })
    
    return {
        'total_neurons': total_neurons,
        'total_params': total_params,
        'layers': layer_info
    }


def print_header():
    """打印训练配置头"""
    print("\n" + "=" * 70)
    print("  LNN 神经元级进化训练 - MNIST")
    print("=" * 70)
    print(f"  设备: {DEVICE}")
    print(f"  批大小: {CONFIG['batch_size']}")
    print(f"  学习率: {CONFIG['lr']}")
    print(f"  训练轮数: {CONFIG['epochs']}")
    print("-" * 70)
    print(f"  预热期: {CONFIG['warmup_epochs']} epochs")
    print(f"  进化频率: 每 {CONFIG['evolution_freq']} epochs")
    print(f"  剪枝比例: {CONFIG['prune_ratio']:.0%}")
    print(f"  生长启用: {'是' if CONFIG['enable_growth'] else '否'}")
    print("=" * 70 + "\n")


def print_structure(model, title="当前网络结构"):
    """打印网络结构"""
    summary = get_model_summary(model)
    print(f"\n  {title}:")
    for layer in summary['layers']:
        print(f"    {layer['name']}: {layer['in']} -> {layer['out']} ({layer['params']:,} params)")
    print(f"    总神经元: {summary['total_neurons']:,}")
    print(f"    总参数量: {summary['total_params']:,}")


def evaluate(model, test_loader, device):
    """评估模型"""
    model.eval()
    test_loss = 0
    correct = 0
    criterion = nn.CrossEntropyLoss(reduction='sum')
    
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            test_loss += criterion(output, target).item()
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()

    test_loss /= len(test_loader.dataset)
    acc = 100. * correct / len(test_loader.dataset)
    return test_loss, acc


def train():
    print_header()
    
    # ============================================================
    # 1. 数据准备
    # ============================================================
    print("[1/4] 加载 MNIST 数据集...")
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST('./data', train=False, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=CONFIG['batch_size'], shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=CONFIG['batch_size'], shuffle=False)
    print(f"      训练集: {len(train_dataset):,} 样本")
    print(f"      测试集: {len(test_dataset):,} 样本")

    # ============================================================
    # 2. 模型初始化
    # ============================================================
    print("\n[2/4] 初始化模型...")
    model = LifeMLP(
        hidden1=CONFIG['hidden1'],
        hidden2=CONFIG['hidden2']
    ).to(DEVICE)
    print_structure(model, "初始网络结构")
    
    # ============================================================
    # 3. 优化器配置
    # ============================================================
    print("\n[3/4] 配置进化优化器...")
    base_optimizer = optim.SGD(model.parameters(), lr=CONFIG['lr'], momentum=CONFIG['momentum'])
    evo_opt = EvolutionaryOptimizerWrapper(base_optimizer, model)
    
    # 建立层级依赖
    evo_opt.chain_layers(model.layer1, model.layer2)
    evo_opt.chain_layers(model.layer2, model.layer3)
    print("      层级依赖: layer1 -> layer2 -> layer3")
    
    criterion = nn.CrossEntropyLoss()

    # ============================================================
    # 4. 训练循环
    # ============================================================
    print("\n[4/4] 开始训练...")
    print("-" * 70)
    
    history = []
    initial_neurons = get_model_summary(model)['total_neurons']
    
    for epoch in range(CONFIG['epochs']):
        epoch_start = time.time()
        model.train()
        
        # 判断是否为进化阶段
        is_evolution_epoch = (
            epoch >= CONFIG['warmup_epochs'] and 
            (epoch - CONFIG['warmup_epochs']) % CONFIG['evolution_freq'] == 0
        )
        
        # 进化阶段开启 Fisher 收集
        if is_evolution_epoch:
            evo_opt.attach_hooks()
        else:
            evo_opt.detach_hooks()
            
        # --- 训练 ---
        total_loss = 0
        correct = 0
        total = 0
        
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(DEVICE), target.to(DEVICE)
            
            evo_opt.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            evo_opt.step()
            
            total_loss += loss.item()
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()
            total += target.size(0)

        train_loss = total_loss / len(train_loader)
        train_acc = 100. * correct / total
        
        # --- 进化（如果启用）---
        evolution_stats = None
        if is_evolution_epoch:
            evolution_stats = evo_opt.prune_global(prune_ratio=CONFIG['prune_ratio'])
            evo_opt.detach_hooks()
            evo_opt.reset_fisher_stats()
            
            # 可选：生长
            if CONFIG['enable_growth']:
                grow_stats = evo_opt.grow_global(grow_ratio=CONFIG['grow_ratio'])
                evolution_stats['total_grown'] = grow_stats.get('total_grown', 0)

        # --- 评估 ---
        test_loss, test_acc = evaluate(model, test_loader, DEVICE)
        
        epoch_time = time.time() - epoch_start
        current_neurons = get_model_summary(model)['total_neurons']
        
        # --- 记录 ---
        record = {
            'epoch': epoch,
            'train_loss': train_loss,
            'train_acc': train_acc,
            'test_loss': test_loss,
            'test_acc': test_acc,
            'neurons': current_neurons,
            'epoch_time': epoch_time,
            'pruned': evolution_stats['total_pruned'] if evolution_stats else 0,
        }
        history.append(record)
        
        # --- 打印日志 ---
        phase_str = "[Evolution]" if is_evolution_epoch else ""
        print(f"\nEpoch {epoch:2d}/{CONFIG['epochs']-1} {phase_str}")
        print(f"  训练: Loss={train_loss:.4f}, Acc={train_acc:.2f}%")
        print(f"  测试: Loss={test_loss:.4f}, Acc={test_acc:.2f}%")
        print(f"  耗时: {epoch_time:.2f}s, 神经元: {current_neurons:,}")
        
        if evolution_stats:
            pruned = evolution_stats.get('total_pruned', 0)
            grown = evolution_stats.get('total_grown', 0)
            print(f"\n  >>> 进化统计 <<<")
            print(f"      剪枝神经元: {pruned}")
            if CONFIG['enable_growth']:
                print(f"      生长神经元: {grown}")
            print(f"      当前结构:")
            print(f"        layer1: 784 -> {model.layer1.out_features}")
            print(f"        layer2: {model.layer2.in_features} -> {model.layer2.out_features}")
            print(f"        layer3: {model.layer3.in_features} -> 10")
            
            # 打印层级详情（如果有）
            layer_details = evolution_stats.get('layer_details', {})
            if layer_details:
                print(f"      层级详情: {layer_details}")

    # ============================================================
    # 训练完成
    # ============================================================
    print("\n" + "=" * 70)
    print("  训练完成！")
    print("=" * 70)
    
    final_summary = get_model_summary(model)
    print(f"\n  最终结构:")
    for layer in final_summary['layers']:
        print(f"    {layer['name']}: {layer['in']} -> {layer['out']}")
    
    print(f"\n  神经元变化: {initial_neurons:,} -> {final_summary['total_neurons']:,} "
          f"({(final_summary['total_neurons']/initial_neurons - 1)*100:+.1f}%)")
    print(f"  最佳测试准确率: {max(r['test_acc'] for r in history):.2f}%")
    print(f"  总训练时间: {sum(r['epoch_time'] for r in history):.1f}s")
    
    return model, history


if __name__ == '__main__':
    model, history = train()
