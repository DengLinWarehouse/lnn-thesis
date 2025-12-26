"""
CIFAR-10 稀疏 CNN 实验
=====================

使用 SparseLifeConv2d 和 SparseLifeLinear 构建稀疏 CNN，
在 CIFAR-10 数据集上验证连接级物理剪枝的效果。

网络结构：
- SparseLifeConv2d: 3 -> 32 -> 64 (卷积层)
- SparseLifeLinear: 64*8*8 -> 256 -> 10 (全连接层)

创建日期: 2025-12-16
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
from tqdm import tqdm

from src.core.sparse_life_conv import SparseLifeConv2d, ConvConnectionImportanceEvaluator
from src.core.sparse_life_linear import SparseLifeLinear
from src.core.connection_importance import ConnectionImportanceEvaluator


class SparseCNN(nn.Module):
    """稀疏 CNN 模型"""
    
    def __init__(self):
        super().__init__()
        
        # 卷积层（使用稀疏卷积）
        self.conv1 = SparseLifeConv2d(3, 32, kernel_size=3, padding=1)
        self.conv2 = SparseLifeConv2d(32, 64, kernel_size=3, padding=1)
        
        # 池化层
        self.pool = nn.MaxPool2d(2, 2)
        
        # 全连接层（使用稀疏线性层）
        # 32x32 -> pool -> 16x16 -> pool -> 8x8
        # 64 * 8 * 8 = 4096
        self.fc1 = SparseLifeLinear(64 * 8 * 8, 256)
        self.fc2 = nn.Linear(256, 10)  # 最后一层用普通 Linear
        
        # 激活函数
        self.relu = nn.ReLU()
        
    def forward(self, x):
        # Conv Block 1
        x = self.conv1(x)
        x = self.relu(x)
        x = self.pool(x)  # 32 -> 16
        
        # Conv Block 2
        x = self.conv2(x)
        x = self.relu(x)
        x = self.pool(x)  # 16 -> 8
        
        # Flatten
        x = x.view(x.size(0), -1)
        
        # FC Layers
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        
        return x


class SparseCNNTrainer:
    """稀疏 CNN 训练器"""
    
    def __init__(self, device='cuda'):
        self.device = device
        
        # 创建模型
        self.model = SparseCNN().to(device)
        
        # 优化器
        self.optimizer = optim.Adam(self.model.parameters(), lr=0.001)
        
        # 损失函数
        self.criterion = nn.CrossEntropyLoss()
        
        # 连接重要性评估器
        self.evaluators = {
            'conv1': ConvConnectionImportanceEvaluator(self.model.conv1),
            'conv2': ConvConnectionImportanceEvaluator(self.model.conv2),
            'fc1': ConnectionImportanceEvaluator(self.model.fc1),
        }
        
        # 层间依赖关系
        # 注意: conv2 → fc1 需要特殊处理（中间有 flatten）
        self.layer_chains = [
            (self.model.conv1, self.model.conv2),
            # conv2 → fc1 通过 flatten，需要特殊级联逻辑
            (self.model.fc1, self.model.fc2),
        ]
        
        # 记录 flatten 前的空间尺寸
        self.fc1_spatial_size = 8 * 8  # 32 -> pool -> 16 -> pool -> 8
        
        # 统计信息
        self.stats = {
            'pruned_connections': 0,
            'grown_connections': 0,
            'pruned_neurons': 0,
        }
        
    def attach_hooks(self):
        """挂载评估器钩子"""
        for evaluator in self.evaluators.values():
            evaluator.attach()
            
    def detach_hooks(self):
        """移除评估器钩子"""
        for evaluator in self.evaluators.values():
            evaluator.detach()
            
    def evolve(self, prune_ratio=0.1, grow_ratio=0.05):
        """执行进化操作"""
        total_pruned = 0
        total_grown = 0
        total_dead = 0
        
        # 遍历所有稀疏层
        sparse_layers = [
            ('conv1', self.model.conv1),
            ('conv2', self.model.conv2),
            ('fc1', self.model.fc1),
        ]
        
        for name, layer in sparse_layers:
            evaluator = self.evaluators[name]
            importance = evaluator.get_importance()
            
            # 安全检查：确保重要性分数与连接数匹配
            if importance.numel() != layer.num_connections:
                print(f"  [警告] {name} 重要性分数形状不匹配，使用权重绝对值")
                importance = layer.connection_weights.abs() if hasattr(layer, 'connection_weights') else layer.weight_values.abs()
            
            # 计算剪枝数量
            num_prune = int(layer.num_connections * prune_ratio)
            if num_prune > 0:
                # 找到重要性最低的连接
                k = min(num_prune, layer.num_connections - 1)
                threshold = torch.topk(importance, k, largest=False).values.max()
                keep_mask = importance > threshold
                
                # 确保保留足够的连接
                min_connections = max(10, int(layer.max_connections * 0.01))
                if keep_mask.sum() < min_connections:
                    top_indices = torch.topk(importance, min_connections).indices
                    keep_mask = torch.zeros_like(keep_mask)
                    keep_mask[top_indices] = True
                
                # 执行剪枝
                num_pruned = layer.prune_connections(self.optimizer, keep_mask)
                total_pruned += num_pruned
                
                # 处理死亡神经元/滤波器
                if isinstance(layer, SparseLifeConv2d):
                    dead_count, alive_indices = layer.prune_dead_filters_with_callback(self.optimizer)
                else:
                    dead_count, alive_indices = layer.prune_dead_neurons_with_callback(self.optimizer)
                
                total_dead += dead_count
                
                # 级联同步
                if dead_count > 0 and alive_indices is not None:
                    self._cascade_sync(name, alive_indices)
            
            # 生长
            num_grow = int(num_pruned * grow_ratio) if num_pruned else 0
            if num_grow > 0:
                new_edges = layer.get_growth_candidates(num_grow)
                num_grown = layer.grow_connections(self.optimizer, new_edges)
                total_grown += num_grown
            
            # 重置评估器
            evaluator.reset()
        
        self.stats['pruned_connections'] += total_pruned
        self.stats['grown_connections'] += total_grown
        self.stats['pruned_neurons'] += total_dead
        
        return total_pruned, total_grown, total_dead
    
    def _cascade_sync(self, layer_name, alive_indices):
        """级联同步下游层"""
        # conv1 → conv2: 标准通道级联
        if layer_name == 'conv1':
            next_layer = self.model.conv2
            removed = next_layer.prune_in_channels(self.optimizer, alive_indices)
            print(f"  [级联] conv1 -> conv2 (SparseLifeConv2d): 删除 {removed} 连接")
            self.evaluators['conv2'].reset()
            return
        
        # conv2 → fc1: 特殊处理（中间有 flatten）
        # 当 conv2 的输出通道变化时，fc1 的输入维度也要变化
        # fc1.in_features = conv2.out_channels * 8 * 8
        if layer_name == 'conv2':
            fc1 = self.model.fc1
            device = fc1.weight_values.device
            
            # 获取新的输出通道数
            new_out_channels = alive_indices.numel()
            old_in_features = fc1.in_features
            new_in_features = new_out_channels * self.fc1_spatial_size
            
            print(f"  [级联] conv2 -> fc1: 输入维度 {old_in_features} -> {new_in_features}")
            
            # 计算需要保留的输入维度索引
            # 原始 flatten 后: [c0_p0, c0_p1, ..., c0_p63, c1_p0, ..., c63_p63]
            # 其中 c_i 是通道 i，p_j 是空间位置 j
            keep_input_indices = []
            for new_idx, old_channel in enumerate(alive_indices.tolist()):
                # 该通道对应的所有空间位置
                start = old_channel * self.fc1_spatial_size
                end = start + self.fc1_spatial_size
                keep_input_indices.extend(range(start, end))
            
            keep_input_indices = torch.tensor(keep_input_indices, dtype=torch.long, device=device)
            
            # 调用 fc1 的 prune_in_dim
            removed = fc1.prune_in_dim(self.optimizer, keep_input_indices)
            print(f"  [级联] fc1 输入维度同步: 删除 {removed} 连接")
            self.evaluators['fc1'].reset()
            return
        
        # fc1 → fc2: 标准全连接级联
        if layer_name == 'fc1':
            next_layer = self.model.fc2
            device = next_layer.weight.device
            keep_indices = alive_indices.to(device)
            
            old_weight = next_layer.weight
            new_weight = old_weight.data[:, keep_indices].clone()
            next_layer.in_features = keep_indices.numel()
            next_layer.weight = nn.Parameter(new_weight)
            
            # 更新优化器
            for group in self.optimizer.param_groups:
                for i, p in enumerate(group['params']):
                    if p is old_weight:
                        group['params'][i] = next_layer.weight
                        break
            
            if old_weight in self.optimizer.state:
                old_state = self.optimizer.state[old_weight]
                new_state = {}
                for key, val in old_state.items():
                    if isinstance(val, torch.Tensor) and val.shape == old_weight.shape:
                        new_state[key] = val[:, keep_indices].clone()
                    else:
                        new_state[key] = val
                del self.optimizer.state[old_weight]
                self.optimizer.state[next_layer.weight] = new_state
            
            print(f"  [级联] fc1 -> fc2 (Dense): 输入 {old_weight.shape[1]} -> {keep_indices.numel()}")
    
    def train_epoch(self, train_loader):
        """训练一个 epoch"""
        self.model.train()
        self.attach_hooks()
        
        total_loss = 0
        correct = 0
        total = 0
        
        pbar = tqdm(train_loader, desc='Training')
        for images, labels in pbar:
            images, labels = images.to(self.device), labels.to(self.device)
            
            # 前向传播
            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            
            # 反向传播
            loss.backward()
            self.optimizer.step()
            
            # 统计
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100.*correct/total:.2f}%'
            })
        
        self.detach_hooks()
        return total_loss / len(train_loader), 100. * correct / total
    
    def evaluate(self, test_loader):
        """评估模型"""
        self.model.eval()
        
        correct = 0
        total = 0
        
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.model(images)
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
        
        return 100. * correct / total
    
    def get_model_stats(self):
        """获取模型统计信息"""
        stats = {
            'conv1': {
                'connections': self.model.conv1.num_connections,
                'sparsity': self.model.conv1.sparsity,
                'out_channels': self.model.conv1.out_channels,
            },
            'conv2': {
                'connections': self.model.conv2.num_connections,
                'sparsity': self.model.conv2.sparsity,
                'out_channels': self.model.conv2.out_channels,
            },
            'fc1': {
                'connections': self.model.fc1.num_connections,
                'sparsity': self.model.fc1.sparsity,
                'out_features': self.model.fc1.out_features,
            },
        }
        
        total_connections = sum(s['connections'] for s in stats.values())
        total_max = (
            self.model.conv1.max_connections +
            self.model.conv2.max_connections +
            self.model.fc1.max_connections
        )
        stats['total'] = {
            'connections': total_connections,
            'sparsity': 1 - total_connections / total_max,
        }
        
        return stats


def main():
    # 设置
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 数据增强和预处理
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
    
    # 加载数据集
    print("Loading CIFAR-10 dataset...")
    train_dataset = torchvision.datasets.CIFAR10(
        root='./data', train=True, download=True, transform=transform_train
    )
    test_dataset = torchvision.datasets.CIFAR10(
        root='./data', train=False, download=True, transform=transform_test
    )
    
    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=100, shuffle=False, num_workers=2)
    
    # 创建训练器
    trainer = SparseCNNTrainer(device)
    
    # 训练参数
    epochs = 30
    evolve_every = 3
    prune_ratio = 0.15
    grow_ratio = 0.3
    
    print("\n" + "="*60)
    print("CIFAR-10 稀疏 CNN 实验")
    print("="*60)
    print(f"Epochs: {epochs}")
    print(f"Evolve every: {evolve_every} epochs")
    print(f"Prune ratio: {prune_ratio}")
    print(f"Grow ratio: {grow_ratio}")
    
    # 初始模型信息
    stats = trainer.get_model_stats()
    print(f"\n初始模型:")
    print(f"  conv1: {stats['conv1']['connections']} 连接")
    print(f"  conv2: {stats['conv2']['connections']} 连接")
    print(f"  fc1: {stats['fc1']['connections']} 连接")
    print(f"  总计: {stats['total']['connections']} 连接")
    
    best_acc = 0
    
    for epoch in range(epochs):
        print(f"\n--- Epoch {epoch+1}/{epochs} ---")
        
        # 训练
        train_loss, train_acc = trainer.train_epoch(train_loader)
        
        # 评估
        test_acc = trainer.evaluate(test_loader)
        
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        print(f"Test Acc: {test_acc:.2f}%")
        
        if test_acc > best_acc:
            best_acc = test_acc
            print(f"  ★ 新最佳精度!")
        
        # 进化
        if (epoch + 1) % evolve_every == 0 and epoch < epochs - 1:
            print("\n[进化]")
            pruned, grown, dead = trainer.evolve(prune_ratio, grow_ratio)
            print(f"  剪枝: {pruned} 连接, 生长: {grown} 连接, 死亡神经元: {dead}")
            
            stats = trainer.get_model_stats()
            print(f"  当前稀疏度: {stats['total']['sparsity']:.1%}")
    
    # 最终统计
    print("\n" + "="*60)
    print("实验完成!")
    print("="*60)
    
    final_stats = trainer.get_model_stats()
    print(f"\n最终模型统计:")
    print(f"  conv1: {final_stats['conv1']['connections']} 连接 ({final_stats['conv1']['sparsity']:.1%} 稀疏)")
    print(f"  conv2: {final_stats['conv2']['connections']} 连接 ({final_stats['conv2']['sparsity']:.1%} 稀疏)")
    print(f"  fc1: {final_stats['fc1']['connections']} 连接 ({final_stats['fc1']['sparsity']:.1%} 稀疏)")
    print(f"  总稀疏度: {final_stats['total']['sparsity']:.1%}")
    print(f"\n最佳测试精度: {best_acc:.2f}%")
    print(f"累计剪枝连接: {trainer.stats['pruned_connections']}")
    print(f"累计生长连接: {trainer.stats['grown_connections']}")
    print(f"累计死亡神经元: {trainer.stats['pruned_neurons']}")


if __name__ == '__main__':
    main()

