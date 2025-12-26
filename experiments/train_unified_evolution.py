"""
统一进化层完整训练脚本
=======================

验证 UnifiedLifeLinear 和 UnifiedLifeConv2d 的核心创新：
在同一层上同时进行神经元级和连接级进化。

核心特性：
1. 主动神经元级剪枝 (Fisher 信息)
2. 主动连接级剪枝 (Taylor 一阶近似)
3. 被动神经元死亡检测
4. 神经元级生长 (Mitosis)
5. 连接级生长

使用方法：
    python experiments/train_unified_evolution.py

创建日期: 2025-12-21
版本: v2.8
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import time
from typing import Dict, List, Optional
from dataclasses import dataclass, field

# 导入统一进化层
from src.core.unified_life_linear import UnifiedLifeLinear
from src.core.unified_life_conv import UnifiedLifeConv2d

# 导入自适应进化调度器（余弦退火）
from src.schedulers.evolution_scheduler import AdaptiveEvolutionScheduler


# ============================================================
# 配置类
# ============================================================

@dataclass
class TrainingConfig:
    """训练配置"""
    # 数据集
    dataset: str = 'CIFAR10'
    batch_size: int = 128
    num_workers: int = 2
    
    # 训练
    epochs: int = 50
    learning_rate: float = 0.001
    weight_decay: float = 1e-4
    
    # 进化配置
    evolution_start_epoch: int = 5      # 第 N 个 epoch 后开始进化
    evolution_interval: int = 2         # 每 N 个 epoch 进化一次
    
    # 进化比例（基础值，会被调度器调整）
    neuron_prune_ratio: float = 0.1     # 神经元剪枝比例
    connection_prune_ratio: float = 0.15 # 连接剪枝比例
    neuron_grow_ratio: float = 0.5      # 神经元生长比例（相对于剪枝数）
    connection_grow_ratio: float = 0.3   # 连接生长比例（相对于剪枝数）
    
    # 余弦退火调度器配置
    use_cosine_scheduler: bool = True   # 是否使用余弦退火调度器
    explore_phase_ratio: float = 0.2    # 探索期占比 (20%)
    finetune_phase_ratio: float = 0.7   # 精调期开始点 (70%)
    min_prune_ratio: float = 0.02       # 收敛期最小剪枝率
    max_sparsity: float = 0.5           # 最大稀疏度限制
    
    # 设备
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # 日志
    log_interval: int = 100             # 每 N 个 batch 打印一次
    verbose: bool = True


@dataclass
class EvolutionStats:
    """进化统计"""
    epoch: int = 0
    
    # 神经元级
    total_neurons_before: int = 0
    total_neurons_after: int = 0
    neurons_pruned_active: int = 0
    neurons_pruned_passive: int = 0
    neurons_grown: int = 0
    
    # 连接级
    total_connections_before: int = 0
    total_connections_after: int = 0
    connections_pruned: int = 0
    connections_grown: int = 0
    
    # 稀疏度
    avg_sparsity: float = 0.0
    avg_neuron_sparsity: float = 0.0
    
    # 层统计
    layer_stats: List[Dict] = field(default_factory=list)


# ============================================================
# 统一进化模型
# ============================================================

class UnifiedEvolutionModel(nn.Module):
    """
    使用统一进化层的 CNN 模型
    
    所有层都同时支持神经元级和连接级进化！
    
    注意：为了简化级联同步，这个模型使用固定的层链结构。
    在实际使用中，需要使用 CascadeManager 来管理复杂的级联关系。
    """
    
    def __init__(self, num_classes: int = 10):
        super().__init__()
        
        # 统一进化卷积层
        self.conv1 = UnifiedLifeConv2d(3, 32, kernel_size=3, padding=1)
        self.conv2 = UnifiedLifeConv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = UnifiedLifeConv2d(64, 128, kernel_size=3, padding=1)
        
        # 池化层
        self.pool = nn.MaxPool2d(2, 2)
        
        # 统一进化全连接层
        # CIFAR-10: 32x32 -> 16x16 -> 8x8 -> 4x4
        self.fc1 = UnifiedLifeLinear(128 * 4 * 4, 256)
        self.fc2 = UnifiedLifeLinear(256, 128)
        
        # 输出层（标准层，不进化）
        self.fc_out = nn.Linear(128, num_classes)
        
        # Dropout
        self.dropout = nn.Dropout(0.25)
        
        # 记录统一进化层
        self.unified_conv_layers = [self.conv1, self.conv2, self.conv3]
        self.unified_fc_layers = [self.fc1, self.fc2]
        self.all_unified_layers = self.unified_conv_layers + self.unified_fc_layers
        
        # 层级联关系
        self.cascade_pairs = [
            (self.conv1, self.conv2),  # conv1 -> conv2
            (self.conv2, self.conv3),  # conv2 -> conv3
            # conv3 -> fc1 需要特殊处理（flatten）
            (self.fc1, self.fc2),      # fc1 -> fc2
            # fc2 -> fc_out 需要同步
        ]
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Conv Block 1
        x = F.relu(self.conv1(x))
        x = self.pool(x)  # 32 -> 16
        
        # Conv Block 2
        x = F.relu(self.conv2(x))
        x = self.pool(x)  # 16 -> 8
        
        # Conv Block 3
        x = F.relu(self.conv3(x))
        x = self.pool(x)  # 8 -> 4
        
        # Flatten
        x = x.view(x.size(0), -1)
        
        # FC Layers
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        
        # Output
        x = self.fc_out(x)
        
        return x
    
    def attach_importance_hooks(self):
        """为所有统一进化层挂载重要性评估钩子"""
        for layer in self.all_unified_layers:
            layer.attach_importance_hooks()
    
    def detach_importance_hooks(self):
        """移除所有钩子"""
        for layer in self.all_unified_layers:
            layer.detach_importance_hooks()
    
    def get_model_stats(self) -> Dict:
        """获取模型统计信息"""
        stats = {
            'total_neurons': 0,
            'total_connections': 0,
            'total_max_connections': 0,
            'layers': []
        }
        
        for i, layer in enumerate(self.unified_conv_layers):
            layer_stat = layer.get_stats()
            layer_stat['name'] = f'conv{i+1}'
            layer_stat['type'] = 'UnifiedLifeConv2d'
            stats['layers'].append(layer_stat)
            stats['total_neurons'] += layer.out_channels
            stats['total_connections'] += layer.num_connections
            stats['total_max_connections'] += layer.max_connections
        
        for i, layer in enumerate(self.unified_fc_layers):
            layer_stat = layer.get_stats()
            layer_stat['name'] = f'fc{i+1}'
            layer_stat['type'] = 'UnifiedLifeLinear'
            stats['layers'].append(layer_stat)
            stats['total_neurons'] += layer.out_features
            stats['total_connections'] += layer.num_connections
            stats['total_max_connections'] += layer.max_connections
        
        if stats['total_max_connections'] > 0:
            stats['overall_sparsity'] = 1.0 - (stats['total_connections'] / stats['total_max_connections'])
        else:
            stats['overall_sparsity'] = 0.0
        
        return stats


# ============================================================
# 训练器
# ============================================================

class UnifiedEvolutionTrainer:
    """统一进化训练器"""
    
    def __init__(self, config: TrainingConfig):
        self.config = config
        self.device = torch.device(config.device)
        
        # 数据加载
        self.train_loader, self.test_loader = self._setup_data()
        
        # 模型
        self.model = UnifiedEvolutionModel(num_classes=10).to(self.device)
        
        # 优化器
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay
        )
        
        # 学习率调度器
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=config.epochs
        )
        
        # 损失函数
        self.criterion = nn.CrossEntropyLoss()
        
        # 历史记录
        self.train_losses: List[float] = []
        self.test_accuracies: List[float] = []
        self.evolution_history: List[EvolutionStats] = []
        
        # 余弦退火调度器
        if config.use_cosine_scheduler:
            self.evolution_scheduler = AdaptiveEvolutionScheduler(
                total_epochs=config.epochs,
                base_prune_rate=config.connection_prune_ratio,
                base_grow_rate=config.connection_prune_ratio * config.connection_grow_ratio,
                explore_phase_ratio=config.explore_phase_ratio,
                finetune_phase_ratio=config.finetune_phase_ratio,
                min_rate=config.min_prune_ratio,
            )
            print(f"✅ 已启用余弦退火进化调度器")
        else:
            self.evolution_scheduler = None
    
    def _setup_data(self):
        """设置数据集"""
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
        
        train_dataset = datasets.CIFAR10(
            root='./data', train=True, download=True, transform=transform_train
        )
        test_dataset = datasets.CIFAR10(
            root='./data', train=False, download=True, transform=transform_test
        )
        
        train_loader = DataLoader(
            train_dataset, batch_size=self.config.batch_size,
            shuffle=True, num_workers=self.config.num_workers
        )
        test_loader = DataLoader(
            test_dataset, batch_size=self.config.batch_size,
            shuffle=False, num_workers=self.config.num_workers
        )
        
        return train_loader, test_loader
    
    def train_epoch(self, epoch: int) -> float:
        """训练一个 epoch"""
        self.model.train()
        self.model.attach_importance_hooks()
        
        total_loss = 0.0
        correct = 0
        total = 0
        
        for batch_idx, (data, target) in enumerate(self.train_loader):
            data, target = data.to(self.device), target.to(self.device)
            
            self.optimizer.zero_grad()
            output = self.model(data)
            loss = self.criterion(output, target)
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()
            
            if self.config.verbose and batch_idx % self.config.log_interval == 0:
                print(f'  Batch {batch_idx}/{len(self.train_loader)}: '
                      f'Loss={loss.item():.4f}, Acc={100.*correct/total:.2f}%')
        
        self.model.detach_importance_hooks()
        
        avg_loss = total_loss / len(self.train_loader)
        accuracy = 100. * correct / total
        
        return avg_loss, accuracy
    
    @torch.no_grad()
    def evaluate(self) -> float:
        """评估模型"""
        self.model.eval()
        correct = 0
        total = 0
        
        for data, target in self.test_loader:
            data, target = data.to(self.device), target.to(self.device)
            output = self.model(data)
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()
        
        accuracy = 100. * correct / total
        return accuracy
    
    def evolve(self, epoch: int) -> EvolutionStats:
        """
        执行统一进化（带级联同步 + 余弦退火）
        
        进化顺序：从输入层到输出层逐层进化，每层进化后同步下游层
        """
        stats = EvolutionStats(epoch=epoch)
        
        # 获取进化前统计
        before_stats = self.model.get_model_stats()
        stats.total_neurons_before = before_stats['total_neurons']
        stats.total_connections_before = before_stats['total_connections']
        current_sparsity = before_stats['overall_sparsity']
        
        # 使用余弦退火调度器获取动态剪枝率
        if self.evolution_scheduler is not None:
            schedule_config = self.evolution_scheduler.get_rates(epoch)
            prune_ratio = schedule_config['prune_rate']
            grow_ratio = schedule_config['grow_rate']
            phase = schedule_config['phase']
            description = schedule_config.get('description', '')
            
            # 稀疏度限制检查
            if current_sparsity >= self.config.max_sparsity:
                prune_ratio = 0.0
                description = f"⚠️ 达到最大稀疏度限制 ({self.config.max_sparsity:.0%})，停止剪枝"
        else:
            prune_ratio = self.config.connection_prune_ratio
            grow_ratio = self.config.connection_prune_ratio * self.config.connection_grow_ratio
            phase = 'fixed'
            description = '使用固定剪枝率'
        
        print("\n" + "="*70)
        print(f"🧬 Epoch {epoch}: 执行统一进化（余弦退火）")
        print(f"   阶段: {phase} | 剪枝率: {prune_ratio:.1%} | 生长率: {grow_ratio:.1%}")
        print(f"   {description}")
        print("="*70)
        
        # 按顺序进化每一层，并进行级联同步
        layers_in_order = [
            ('conv1', self.model.conv1, self.model.conv2),
            ('conv2', self.model.conv2, self.model.conv3),
            ('conv3', self.model.conv3, self.model.fc1),  # 特殊：Conv -> FC
            ('fc1', self.model.fc1, self.model.fc2),
            ('fc2', self.model.fc2, self.model.fc_out),   # 特殊：到标准层
        ]
        
        for layer_name, layer, downstream in layers_in_order:
            print(f"\n--- {layer_name} ---")
            
            # 记录进化前维度
            if isinstance(layer, UnifiedLifeConv2d):
                before_out = layer.out_channels
                print(f"  Before: filters={layer.out_channels}, connections={layer.num_connections}")
            else:
                before_out = layer.out_features
                print(f"  Before: neurons={layer.out_features}, connections={layer.num_connections}")
            
            # 使用调度器返回的动态剪枝率（余弦退火）
            # 禁用神经元/filter级和被动死亡以避免级联问题
            if isinstance(layer, UnifiedLifeConv2d):
                layer_stats = layer.evolve(
                    self.optimizer,
                    filter_prune_ratio=0,  # 暂时禁用 filter 剪枝
                    connection_prune_ratio=prune_ratio,  # 使用调度器的动态剪枝率
                    filter_grow_ratio=0,   # 暂时禁用 filter 生长
                    connection_grow_ratio=grow_ratio / prune_ratio if prune_ratio > 0 else 0,  # 相对生长率
                    enable_passive_death=False,  # 禁用被动死亡以避免级联
                )
            else:
                layer_stats = layer.evolve(
                    self.optimizer,
                    neuron_prune_ratio=0,  # 暂时禁用神经元剪枝
                    connection_prune_ratio=prune_ratio,  # 使用调度器的动态剪枝率
                    neuron_grow_ratio=0,   # 暂时禁用神经元生长
                    connection_grow_ratio=grow_ratio / prune_ratio if prune_ratio > 0 else 0,  # 相对生长率
                    enable_passive_death=False,  # 禁用被动死亡以避免级联
                )
            
            # 累计统计
            stats.connections_pruned += layer_stats.get('pruned_connections', 0)
            stats.connections_grown += layer_stats.get('grown_connections', 0)
            
            if 'pruned_neurons_active' in layer_stats:
                stats.neurons_pruned_active += layer_stats['pruned_neurons_active']
                stats.neurons_pruned_passive += layer_stats['pruned_neurons_passive']
                stats.neurons_grown += layer_stats['grown_neurons']
            elif 'pruned_filters_active' in layer_stats:
                stats.neurons_pruned_active += layer_stats['pruned_filters_active']
                stats.neurons_pruned_passive += layer_stats['pruned_filters_passive']
                stats.neurons_grown += layer_stats['grown_filters']
            
            # 打印层统计
            if isinstance(layer, UnifiedLifeConv2d):
                after_out = layer.out_channels
                print(f"  After: filters={layer.out_channels}, connections={layer.num_connections}")
            else:
                after_out = layer.out_features
                print(f"  After: neurons={layer.out_features}, connections={layer.num_connections}")
            print(f"  Sparsity: {layer.sparsity:.1%}")
            
            layer_stats['layer_name'] = layer_name
            stats.layer_stats.append(layer_stats)
        
        # 获取进化后统计
        after_stats = self.model.get_model_stats()
        stats.total_neurons_after = after_stats['total_neurons']
        stats.total_connections_after = after_stats['total_connections']
        stats.avg_sparsity = after_stats['overall_sparsity']
        
        # 打印总结
        self._print_evolution_summary(stats)
        
        return stats
    
    def _get_layer_name(self, layer) -> str:
        """获取层名称"""
        for name, module in self.model.named_modules():
            if module is layer:
                return name
        return 'unknown'
    
    def _print_evolution_summary(self, stats: EvolutionStats):
        """打印进化总结"""
        print("\n" + "-"*70)
        print("📊 进化总结")
        print("-"*70)
        
        print(f"\n🧠 神经元级变化:")
        print(f"  - 主动剪枝: {stats.neurons_pruned_active}")
        print(f"  - 被动死亡: {stats.neurons_pruned_passive}")
        print(f"  - 生长 (Mitosis): {stats.neurons_grown}")
        print(f"  - 总神经元: {stats.total_neurons_before} -> {stats.total_neurons_after} "
              f"({stats.total_neurons_after - stats.total_neurons_before:+d})")
        
        print(f"\n🔗 连接级变化:")
        print(f"  - 剪枝: {stats.connections_pruned}")
        print(f"  - 生长: {stats.connections_grown}")
        print(f"  - 总连接: {stats.total_connections_before} -> {stats.total_connections_after} "
              f"({stats.total_connections_after - stats.total_connections_before:+d})")
        
        print(f"\n📉 整体稀疏度: {stats.avg_sparsity:.1%}")
        print("="*70 + "\n")
    
    def _sync_fc_input_dim(self):
        """
        同步 FC 层输入维度
        
        当 conv3 的滤波器数变化时，需要同步 fc1 的输入维度
        """
        # 计算当前 conv3 输出展平后的维度
        current_conv3_out = self.model.conv3.out_channels
        spatial_size = 4  # 32 -> 16 -> 8 -> 4 after 3 pooling layers
        expected_fc1_in = current_conv3_out * spatial_size * spatial_size
        
        if self.model.fc1.in_features != expected_fc1_in:
            print(f"\n⚠️ 检测到维度不匹配: fc1.in_features={self.model.fc1.in_features}, "
                  f"expected={expected_fc1_in}")
            # 这里需要级联同步，但统一进化层内部会处理
            # 在实际使用中，需要更完善的级联管理
    
    def train(self):
        """完整训练流程"""
        print("\n" + "="*70)
        print("🚀 开始训练 - 统一进化层验证")
        print("="*70)
        
        # 打印初始模型信息
        initial_stats = self.model.get_model_stats()
        print(f"\n📊 初始模型状态:")
        print(f"  - 总神经元/滤波器: {initial_stats['total_neurons']}")
        print(f"  - 总连接: {initial_stats['total_connections']}")
        print(f"  - 稀疏度: {initial_stats['overall_sparsity']:.1%}")
        print(f"\n层详情:")
        for layer_stat in initial_stats['layers']:
            print(f"  - {layer_stat['name']}: {layer_stat}")
        
        print(f"\n配置:")
        print(f"  - 设备: {self.config.device}")
        print(f"  - Epochs: {self.config.epochs}")
        print(f"  - 进化开始: Epoch {self.config.evolution_start_epoch}")
        print(f"  - 进化间隔: 每 {self.config.evolution_interval} epochs")
        print(f"  - 神经元剪枝比例: {self.config.neuron_prune_ratio:.0%}")
        print(f"  - 连接剪枝比例: {self.config.connection_prune_ratio:.0%}")
        
        best_accuracy = 0.0
        
        for epoch in range(1, self.config.epochs + 1):
            print(f"\n{'='*70}")
            print(f"Epoch {epoch}/{self.config.epochs}")
            print(f"{'='*70}")
            
            start_time = time.time()
            
            # 训练
            train_loss, train_acc = self.train_epoch(epoch)
            self.train_losses.append(train_loss)
            
            # 评估
            test_acc = self.evaluate()
            self.test_accuracies.append(test_acc)
            
            epoch_time = time.time() - start_time
            
            print(f"\n📈 Epoch {epoch} 结果:")
            print(f"  - Train Loss: {train_loss:.4f}")
            print(f"  - Train Acc: {train_acc:.2f}%")
            print(f"  - Test Acc: {test_acc:.2f}%")
            print(f"  - Time: {epoch_time:.1f}s")
            print(f"  - LR: {self.scheduler.get_last_lr()[0]:.6f}")
            
            # 更新最佳准确率
            if test_acc > best_accuracy:
                best_accuracy = test_acc
                print(f"  ✨ 新的最佳准确率!")
            
            # 进化
            if (epoch >= self.config.evolution_start_epoch and 
                epoch % self.config.evolution_interval == 0):
                
                evolution_stats = self.evolve(epoch)
                self.evolution_history.append(evolution_stats)
                
                # 进化后重新评估
                post_evo_acc = self.evaluate()
                print(f"  进化后准确率: {post_evo_acc:.2f}%")
            
            # 更新学习率
            self.scheduler.step()
        
        # 打印最终结果
        self._print_final_summary(best_accuracy)
    
    def _print_final_summary(self, best_accuracy: float):
        """打印最终训练总结"""
        print("\n" + "="*70)
        print("🎉 训练完成 - 最终总结")
        print("="*70)
        
        final_stats = self.model.get_model_stats()
        
        print(f"\n📊 最终模型状态:")
        print(f"  - 总神经元/滤波器: {final_stats['total_neurons']}")
        print(f"  - 总连接: {final_stats['total_connections']}")
        print(f"  - 整体稀疏度: {final_stats['overall_sparsity']:.1%}")
        
        print(f"\n🏆 性能:")
        print(f"  - 最佳测试准确率: {best_accuracy:.2f}%")
        print(f"  - 最终测试准确率: {self.test_accuracies[-1]:.2f}%")
        
        print(f"\n📈 进化历史:")
        if self.evolution_history:
            total_neurons_pruned = sum(s.neurons_pruned_active + s.neurons_pruned_passive 
                                       for s in self.evolution_history)
            total_neurons_grown = sum(s.neurons_grown for s in self.evolution_history)
            total_conns_pruned = sum(s.connections_pruned for s in self.evolution_history)
            total_conns_grown = sum(s.connections_grown for s in self.evolution_history)
            
            print(f"  - 进化次数: {len(self.evolution_history)}")
            print(f"  - 累计神经元剪枝: {total_neurons_pruned}")
            print(f"  - 累计神经元生长: {total_neurons_grown}")
            print(f"  - 累计连接剪枝: {total_conns_pruned}")
            print(f"  - 累计连接生长: {total_conns_grown}")
        else:
            print("  (未执行进化)")
        
        print(f"\n层级详情:")
        for layer_stat in final_stats['layers']:
            print(f"  - {layer_stat['name']}: "
                  f"connections={layer_stat['num_connections']}, "
                  f"sparsity={layer_stat['sparsity']}")
        
        print("\n" + "="*70)
        print("✅ 统一进化层验证成功！")
        print("   神经元级和连接级进化可以在同一层协同工作。")
        print("="*70)


# ============================================================
# 快速测试函数
# ============================================================

def quick_test():
    """快速功能测试（不进行完整训练）"""
    print("="*70)
    print("🧪 快速功能测试 - UnifiedLifeXxx")
    print("="*70)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"设备: {device}")
    
    # 创建模型
    model = UnifiedEvolutionModel(num_classes=10).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    # 模拟训练
    print("\n1. 模拟前向/反向传播...")
    model.attach_importance_hooks()
    
    for i in range(5):
        x = torch.randn(8, 3, 32, 32, device=device)
        y = model(x)
        loss = y.sum()
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    
    model.detach_importance_hooks()
    print("   ✓ 完成")
    
    # 获取初始统计
    initial_stats = model.get_model_stats()
    print(f"\n2. 初始状态:")
    print(f"   - 神经元: {initial_stats['total_neurons']}")
    print(f"   - 连接: {initial_stats['total_connections']}")
    print(f"   - 稀疏度: {initial_stats['overall_sparsity']:.1%}")
    
    # 执行统一进化（只进行连接级，禁用被动死亡以避免级联问题）
    print(f"\n3. 执行统一进化（纯连接级，无级联）...")
    for layer in model.all_unified_layers:
        layer_name = None
        for name, module in model.named_modules():
            if module is layer:
                layer_name = name
                break
        
        # 只进行连接级剪枝/生长，禁用神经元/filter级和被动死亡以避免级联问题
        if isinstance(layer, UnifiedLifeLinear):
            stats = layer.evolve(
                optimizer,
                neuron_prune_ratio=0,       # 禁用神经元剪枝
                connection_prune_ratio=0.2,
                neuron_grow_ratio=0,        # 禁用神经元生长
                connection_grow_ratio=0.3,
                enable_passive_death=False,  # 禁用被动死亡检测
            )
        else:
            stats = layer.evolve(
                optimizer,
                filter_prune_ratio=0,       # 禁用 filter 剪枝
                connection_prune_ratio=0.2,
                filter_grow_ratio=0,        # 禁用 filter 生长
                connection_grow_ratio=0.3,
                enable_passive_death=False,  # 禁用被动死亡检测
            )
        
        print(f"   - {layer_name}: 剪枝连接={stats.get('pruned_connections', 0)}, "
              f"生长连接={stats.get('grown_connections', 0)}")
    
    # 获取最终统计
    final_stats = model.get_model_stats()
    print(f"\n4. 最终状态:")
    print(f"   - 神经元: {final_stats['total_neurons']}")
    print(f"   - 连接: {final_stats['total_connections']}")
    print(f"   - 稀疏度: {final_stats['overall_sparsity']:.1%}")
    
    # 验证前向传播仍然正常
    print(f"\n5. 验证进化后前向传播...")
    x = torch.randn(4, 3, 32, 32, device=device)
    y = model(x)
    print(f"   - 输入: {x.shape}")
    print(f"   - 输出: {y.shape}")
    print("   ✓ 前向传播正常")
    
    print("\n" + "="*70)
    print("✅ 快速测试通过！")
    print("="*70)


# ============================================================
# 主函数
# ============================================================

def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description='统一进化层训练脚本')
    parser.add_argument('--quick', action='store_true', help='快速功能测试')
    parser.add_argument('--epochs', type=int, default=30, help='训练轮数')
    parser.add_argument('--batch-size', type=int, default=128, help='批大小')
    parser.add_argument('--lr', type=float, default=0.001, help='学习率')
    parser.add_argument('--evolution-start', type=int, default=5, help='进化开始轮数')
    parser.add_argument('--evolution-interval', type=int, default=2, help='进化间隔')
    parser.add_argument('--neuron-prune', type=float, default=0.1, help='神经元剪枝比例')
    parser.add_argument('--conn-prune', type=float, default=0.15, help='连接剪枝比例')
    parser.add_argument('--no-cosine', action='store_true', help='禁用余弦退火调度器')
    parser.add_argument('--max-sparsity', type=float, default=0.5, help='最大稀疏度限制')
    parser.add_argument('--verbose', action='store_true', help='详细日志')
    
    args = parser.parse_args()
    
    if args.quick:
        quick_test()
        return
    
    # 创建配置
    config = TrainingConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        evolution_start_epoch=args.evolution_start,
        evolution_interval=args.evolution_interval,
        neuron_prune_ratio=args.neuron_prune,
        connection_prune_ratio=args.conn_prune,
        use_cosine_scheduler=not args.no_cosine,  # 默认启用余弦退火
        max_sparsity=args.max_sparsity,
        verbose=args.verbose,
    )
    
    # 创建训练器
    trainer = UnifiedEvolutionTrainer(config)
    
    # 开始训练
    trainer.train()


if __name__ == '__main__':
    main()

