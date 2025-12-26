"""
LNN 协同进化测试
================

神经元级进化 + 连接级进化 协同工作：

1. 第一阶段（神经元级）：结构搜索 - 找到合适的网络宽度
   - 使用 Fisher 信息剪枝无用神经元
   - 动态调整网络拓扑

2. 第二阶段（连接级）：连接稀疏化 - 在确定的结构上进一步压缩
   - 剪枝低重要性连接
   - 保持网络性能的同时降低计算量

协同策略：
- 交替进行神经元级和连接级进化
- 神经元级进化改变网络结构
- 连接级进化在当前结构上进行精细优化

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

# 核心组件
from src.core.life_linear import LifeLinear
from src.core.life_conv import LifeConv2d
from src.core.life_batchnorm import LifeBatchNorm2d
from src.core.optimizer_wrapper import EvolutionaryOptimizerWrapper

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================================================
# 配置
# ============================================================
CONFIG = {
    'batch_size': 64,
    'lr': 0.01,
    'momentum': 0.9,
    'weight_decay': 1e-4,
    'epochs': 20,
    
    # 预热期
    'warmup_epochs': 3,
    
    # 神经元级进化参数
    'neuron_evolution_freq': 4,      # 神经元级进化频率
    'neuron_prune_ratio': 0.10,      # 神经元剪枝比例
    'neuron_grow_ratio': 0.05,       # 神经元生长比例
    
    # 连接级进化参数（在神经元级进化之间进行）
    'connection_evolution_freq': 2,  # 连接级进化频率
    'connection_prune_ratio': 0.05,  # 连接剪枝比例
}


# ============================================================
# 支持连接级稀疏化的 Life 层
# ============================================================
class HybridLifeLinear(LifeLinear):
    """
    支持双模式进化的全连接层
    
    - 继承 LifeLinear 的神经元级进化能力
    - 添加连接级稀疏化能力（通过权重掩码实现）
    """
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__(in_features, out_features, bias)
        
        # 连接掩码（1 表示活跃，0 表示被剪枝）
        self.register_buffer('connection_mask', torch.ones(out_features, in_features))
        
        # 连接重要性（用于决定剪枝哪些连接）
        self.register_buffer('connection_importance', torch.zeros(out_features, in_features))
        
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        # 应用连接掩码
        masked_weight = self.weight * self.connection_mask
        return torch.nn.functional.linear(input, masked_weight, self.bias)
    
    @property
    def num_active_connections(self) -> int:
        return int(self.connection_mask.sum().item())
    
    @property
    def total_connections(self) -> int:
        return self.out_features * self.in_features
    
    @property
    def connection_sparsity(self) -> float:
        return 1.0 - (self.num_active_connections / self.total_connections)
    
    def update_connection_importance(self):
        """基于权重梯度更新连接重要性"""
        if self.weight.grad is not None:
            # Taylor 一阶近似：|w * grad|
            importance = (self.weight.data * self.weight.grad).abs()
            # EMA 更新
            self.connection_importance = 0.9 * self.connection_importance + 0.1 * importance
    
    @torch.no_grad()
    def prune_connections(self, prune_ratio: float = 0.1):
        """剪枝低重要性连接"""
        # 只考虑当前活跃的连接
        active_importance = self.connection_importance * self.connection_mask
        
        # 计算要剪枝的数量
        n_active = self.num_active_connections
        n_prune = int(n_active * prune_ratio)
        
        if n_prune == 0 or n_active <= 10:
            return 0
        
        # 找到最不重要的连接
        flat_importance = active_importance.view(-1)
        flat_mask = self.connection_mask.view(-1)
        
        # 只在活跃连接中找最小值
        active_indices = torch.where(flat_mask > 0)[0]
        active_scores = flat_importance[active_indices]
        
        _, prune_local_indices = torch.topk(active_scores, n_prune, largest=False)
        prune_indices = active_indices[prune_local_indices]
        
        # 更新掩码
        flat_mask[prune_indices] = 0
        self.connection_mask = flat_mask.view(self.out_features, self.in_features)
        
        return n_prune


class HybridLifeConv2d(LifeConv2d):
    """
    支持双模式进化的卷积层
    
    - 继承 LifeConv2d 的神经元级进化能力（通道剪枝）
    - 添加连接级稀疏化能力（滤波器内部稀疏）
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, bias=True):
        super().__init__(in_channels, out_channels, kernel_size, stride, padding, bias)
        
        # 连接掩码（在父类初始化后获取正确的 weight 形状）
        self.register_buffer('connection_mask', torch.ones_like(self.weight))
        self.register_buffer('connection_importance', torch.zeros_like(self.weight))
        
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        # 应用连接掩码
        masked_weight = self.weight * self.connection_mask
        return torch.nn.functional.conv2d(
            input, masked_weight, self.bias,
            stride=self.stride, padding=self.padding, 
            dilation=self.dilation, groups=self.groups
        )
    
    @property
    def num_active_connections(self) -> int:
        return int(self.connection_mask.sum().item())
    
    @property
    def total_connections(self) -> int:
        return self.weight.numel()
    
    @property
    def connection_sparsity(self) -> float:
        return 1.0 - (self.num_active_connections / self.total_connections)
    
    def update_connection_importance(self):
        if self.weight.grad is not None:
            importance = (self.weight.data * self.weight.grad).abs()
            self.connection_importance = 0.9 * self.connection_importance + 0.1 * importance
    
    @torch.no_grad()
    def prune_connections(self, prune_ratio: float = 0.1):
        active_importance = self.connection_importance * self.connection_mask
        
        n_active = self.num_active_connections
        n_prune = int(n_active * prune_ratio)
        
        if n_prune == 0 or n_active <= 10:
            return 0
        
        flat_importance = active_importance.view(-1)
        flat_mask = self.connection_mask.view(-1)
        
        active_indices = torch.where(flat_mask > 0)[0]
        active_scores = flat_importance[active_indices]
        
        _, prune_local_indices = torch.topk(active_scores, n_prune, largest=False)
        prune_indices = active_indices[prune_local_indices]
        
        flat_mask[prune_indices] = 0
        self.connection_mask = flat_mask.view_as(self.weight)
        
        return n_prune


# ============================================================
# 协同进化网络
# ============================================================
class HybridEvolutionNet(nn.Module):
    """
    支持神经元级 + 连接级协同进化的 CNN
    """
    def __init__(self, num_classes=10):
        super().__init__()
        
        # 使用混合层
        self.conv1 = HybridLifeConv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = LifeBatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.pool1 = nn.MaxPool2d(2, 2)
        
        self.conv2 = HybridLifeConv2d(64, 128, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = LifeBatchNorm2d(128)
        self.pool2 = nn.MaxPool2d(2, 2)
        
        self.conv3 = HybridLifeConv2d(128, 256, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn3 = LifeBatchNorm2d(256)
        self.pool3 = nn.MaxPool2d(2, 2)
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = HybridLifeLinear(256, num_classes)
        
    def forward(self, x):
        x = self.pool1(self.relu(self.bn1(self.conv1(x))))
        x = self.pool2(self.relu(self.bn2(self.conv2(x))))
        x = self.pool3(self.relu(self.bn3(self.conv3(x))))
        
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x
    
    def get_hybrid_layers(self):
        """获取所有混合层"""
        layers = []
        for m in self.modules():
            if isinstance(m, (HybridLifeLinear, HybridLifeConv2d)):
                layers.append(m)
        return layers
    
    def update_all_connection_importance(self):
        """更新所有层的连接重要性"""
        for layer in self.get_hybrid_layers():
            layer.update_connection_importance()
    
    def prune_all_connections(self, prune_ratio: float = 0.1):
        """对所有层进行连接剪枝"""
        total_pruned = 0
        for layer in self.get_hybrid_layers():
            pruned = layer.prune_connections(prune_ratio)
            total_pruned += pruned
        return total_pruned
    
    def get_stats(self):
        """获取网络统计"""
        stats = {
            'total_neurons': 0,
            'total_params': sum(p.numel() for p in self.parameters()),
            'total_connections': 0,
            'active_connections': 0,
            'avg_sparsity': 0,
        }
        
        sparsities = []
        for m in self.modules():
            if isinstance(m, HybridLifeConv2d):
                stats['total_neurons'] += m.out_channels
                stats['total_connections'] += m.total_connections
                stats['active_connections'] += m.num_active_connections
                sparsities.append(m.connection_sparsity)
            elif isinstance(m, HybridLifeLinear):
                stats['total_neurons'] += m.out_features
                stats['total_connections'] += m.total_connections
                stats['active_connections'] += m.num_active_connections
                sparsities.append(m.connection_sparsity)
        
        stats['avg_sparsity'] = sum(sparsities) / len(sparsities) if sparsities else 0
        return stats


# ============================================================
# 训练函数
# ============================================================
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
    print("\n" + "=" * 70)
    print("  LNN 协同进化训练")
    print("  神经元级进化 + 连接级进化 协同工作")
    print("=" * 70)
    print(f"  设备: {DEVICE}")
    print(f"  数据集: CIFAR-10")
    print(f"  训练轮数: {CONFIG['epochs']}")
    print("-" * 70)
    print(f"  神经元级进化: 每 {CONFIG['neuron_evolution_freq']} epochs, 剪枝 {CONFIG['neuron_prune_ratio']:.0%}")
    print(f"  连接级进化: 每 {CONFIG['connection_evolution_freq']} epochs, 剪枝 {CONFIG['connection_prune_ratio']:.0%}")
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
    model = HybridEvolutionNet().to(DEVICE)
    initial_stats = model.get_stats()
    print(f"\n  初始结构:")
    print(f"    神经元: {initial_stats['total_neurons']}")
    print(f"    总连接: {initial_stats['total_connections']:,}")
    print(f"    参数量: {initial_stats['total_params']:,}")
    
    # 优化器
    optimizer = optim.SGD(model.parameters(), lr=CONFIG['lr'],
                         momentum=CONFIG['momentum'], weight_decay=CONFIG['weight_decay'])
    
    # 神经元级进化控制器
    wrapper = EvolutionaryOptimizerWrapper(optimizer, model)
    wrapper.register_bn(model.conv1, model.bn1)
    wrapper.register_bn(model.conv2, model.bn2)
    wrapper.register_bn(model.conv3, model.bn3)
    wrapper.chain_layers(model.conv1, model.conv2)
    wrapper.chain_layers(model.conv2, model.conv3)
    wrapper.chain_layers(model.conv3, model.fc)
    
    criterion = nn.CrossEntropyLoss()
    
    print(f"\n  开始训练...")
    print("-" * 70)
    
    best_acc = 0
    history = []
    
    for epoch in range(CONFIG['epochs']):
        epoch_start = time.time()
        model.train()
        
        # 判断进化类型
        is_neuron_evo = (
            epoch >= CONFIG['warmup_epochs'] and
            (epoch - CONFIG['warmup_epochs']) % CONFIG['neuron_evolution_freq'] == 0
        )
        is_connection_evo = (
            epoch >= CONFIG['warmup_epochs'] and
            not is_neuron_evo and
            (epoch - CONFIG['warmup_epochs']) % CONFIG['connection_evolution_freq'] == 0
        )
        
        # 神经元级进化需要收集 Fisher 信息
        if is_neuron_evo:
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
            
            # 连接级进化需要收集梯度信息
            if is_connection_evo:
                model.update_all_connection_importance()
            
            optimizer.step()
            
            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()
            total += target.size(0)
        
        train_acc = 100. * correct / total
        
        # 执行进化
        neurons_pruned = 0
        connections_pruned = 0
        
        if is_neuron_evo:
            # 神经元级进化
            stats = wrapper.prune_global(prune_ratio=CONFIG['neuron_prune_ratio'])
            neurons_pruned = stats.get('total_pruned', 0)
            wrapper.detach_hooks()
            wrapper.reset_fisher_stats()
            
        elif is_connection_evo:
            # 连接级进化
            connections_pruned = model.prune_all_connections(CONFIG['connection_prune_ratio'])
        
        # 评估
        test_acc = evaluate(model, test_loader)
        best_acc = max(best_acc, test_acc)
        
        current_stats = model.get_stats()
        epoch_time = time.time() - epoch_start
        
        # 记录
        history.append({
            'epoch': epoch,
            'train_acc': train_acc,
            'test_acc': test_acc,
            'neurons': current_stats['total_neurons'],
            'active_connections': current_stats['active_connections'],
            'sparsity': current_stats['avg_sparsity'],
        })
        
        # 打印日志
        evo_type = ""
        if is_neuron_evo:
            evo_type = "[Neuron]"
        elif is_connection_evo:
            evo_type = "[Connect]"
        
        print(f"  Epoch {epoch:2d} {evo_type:9s} | Train: {train_acc:.1f}% | Test: {test_acc:.1f}% | "
              f"Neurons: {current_stats['total_neurons']} | "
              f"Conn: {current_stats['active_connections']:,} | "
              f"Sparse: {current_stats['avg_sparsity']:.1%} | {epoch_time:.1f}s")
        
        if neurons_pruned > 0:
            print(f"              >>> 神经元剪枝: {neurons_pruned}")
        if connections_pruned > 0:
            print(f"              >>> 连接剪枝: {connections_pruned}")
    
    # 完成
    print("-" * 70)
    final_stats = model.get_stats()
    
    print(f"\n" + "=" * 70)
    print("  训练完成！")
    print("=" * 70)
    print(f"\n  压缩效果:")
    print(f"    神经元: {initial_stats['total_neurons']} -> {final_stats['total_neurons']} "
          f"({(final_stats['total_neurons']/initial_stats['total_neurons']-1)*100:+.1f}%)")
    print(f"    活跃连接: {initial_stats['total_connections']:,} -> {final_stats['active_connections']:,} "
          f"({(final_stats['active_connections']/initial_stats['total_connections']-1)*100:+.1f}%)")
    print(f"    连接稀疏度: {final_stats['avg_sparsity']:.1%}")
    print(f"\n  最佳测试准确率: {best_acc:.2f}%")
    print("=" * 70)
    
    return best_acc, history


if __name__ == '__main__':
    train()

