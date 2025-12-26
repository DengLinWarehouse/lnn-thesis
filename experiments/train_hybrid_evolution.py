"""
混合粒度进化训练脚本 - 神经元级 + 连接级协同工作
=================================================

本脚本演示如何在同一模型中同时使用神经元级进化和连接级进化。

网络结构:
- 神经元级层: LifeConv2d, LifeBatchNorm2d, LifeLinear, LifeAdapter
- 连接级层: SparseLifeConv2d, SparseLifeBatchNorm2d, SparseLifeLinear

训练日志输出:
- 神经元进化情况（剪枝/生长数量、层维度变化）
- 连接权重进化情况（稀疏度、连接数量变化、死亡神经元）

创建日期: 2025-12-21
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
from typing import Dict, List
import time

# 神经元级进化层
from src.core.life_linear import LifeLinear
from src.core.life_conv import LifeConv2d
from src.core.life_batchnorm import LifeBatchNorm2d
from src.core.life_adapter import LifeAdapter

# 连接级进化层
from src.core.sparse_life_linear import SparseLifeLinear
from src.core.sparse_life_conv import SparseLifeConv2d, ConvConnectionImportanceEvaluator
from src.core.sparse_life_batchnorm import SparseLifeBatchNorm2d
from src.core.sparse_life_adapter import SparseLifeAdapter

# 进化控制器
from src.core.optimizer_wrapper import EvolutionaryOptimizerWrapper
from src.core.connection_importance import ConnectionImportanceEvaluator


class HybridEvolutionModel(nn.Module):
    """
    混合粒度进化模型
    
    包含:
    - Stage 1: 神经元级进化 (LifeConv2d + LifeBatchNorm2d)
    - Stage 2: 连接级进化 (SparseLifeConv2d + SparseLifeBatchNorm2d)
    - Stage 3: 混合全连接 (SparseLifeLinear + LifeLinear)
    - 残差连接使用 LifeAdapter / SparseLifeAdapter
    """
    
    def __init__(self, num_classes: int = 10):
        super().__init__()
        
        # ============================================================
        # Stage 1: 神经元级进化卷积块 (结构化剪枝)
        # ============================================================
        self.conv1 = LifeConv2d(3, 32, kernel_size=3, padding=1, bias=False)
        self.bn1 = LifeBatchNorm2d(32)
        
        self.conv2 = LifeConv2d(32, 64, kernel_size=3, padding=1, bias=False)
        self.bn2 = LifeBatchNorm2d(64)
        
        # 残差适配器 (32 -> 64 通道)
        self.adapter1 = LifeAdapter(32, 64, stride=1)
        
        # ============================================================
        # Stage 2: 连接级进化卷积块 (非结构化剪枝)
        # ============================================================
        self.sparse_conv1 = SparseLifeConv2d(64, 128, kernel_size=3, padding=1, bias=False)
        self.sparse_bn1 = SparseLifeBatchNorm2d(128)
        
        self.sparse_conv2 = SparseLifeConv2d(128, 128, kernel_size=3, padding=1, bias=False)
        self.sparse_bn2 = SparseLifeBatchNorm2d(128)
        
        # 稀疏残差适配器 (64 -> 128 通道)
        self.sparse_adapter = SparseLifeAdapter(64, 128, stride=1)
        
        # ============================================================
        # Stage 3: 混合全连接层
        # ============================================================
        # 128 * 4 * 4 = 2048 (经过池化: 32->16->8, 再 AdaptiveAvgPool 到 4)
        self.sparse_fc1 = SparseLifeLinear(128 * 4 * 4, 256)  # 连接级
        self.fc2 = LifeLinear(256, 128)                        # 神经元级
        self.fc3 = nn.Linear(128, num_classes)                 # 普通层 (不进化)
        
        # ============================================================
        # 辅助组件
        # ============================================================
        self.relu = nn.ReLU(inplace=False)  # 不使用 inplace 以避免与 hooks 冲突
        self.pool = nn.MaxPool2d(2, 2)
        self.global_pool = nn.AdaptiveAvgPool2d(4)  # 输出 4x4
        
    def forward(self, x):
        # Stage 1: 神经元级卷积
        # Block 1: 3 -> 32
        x = self.relu(self.bn1(self.conv1(x)))  # [B, 32, 32, 32]
        x = self.pool(x)  # [B, 32, 16, 16]
        
        # Block 2: 32 -> 64 with residual
        identity = x
        x = self.relu(self.bn2(self.conv2(x)))  # [B, 64, 16, 16]
        identity = self.adapter1(identity)       # [B, 64, 16, 16]
        x = x + identity
        x = self.pool(x)  # [B, 64, 8, 8]
        
        # Stage 2: 连接级卷积
        # Block 3: 64 -> 128 with sparse residual
        identity = x
        x = self.relu(self.sparse_bn1(self.sparse_conv1(x)))  # [B, 128, 8, 8]
        x = self.relu(self.sparse_bn2(self.sparse_conv2(x)))  # [B, 128, 8, 8]
        identity = self.sparse_adapter(identity)               # [B, 128, 8, 8]
        x = x + identity
        
        # 全局池化
        x = self.global_pool(x)  # [B, 128, 4, 4]
        x = x.view(x.size(0), -1)  # [B, 2048]
        
        # Stage 3: 混合全连接
        x = self.relu(self.sparse_fc1(x))  # [B, 256] 连接级
        x = self.relu(self.fc2(x))          # [B, 128] 神经元级
        x = self.fc3(x)                     # [B, num_classes]
        
        return x
    
    def get_layer_info(self) -> Dict:
        """获取各层维度信息"""
        return {
            # 神经元级层
            'conv1': f'{self.conv1.in_channels} -> {self.conv1.out_channels}',
            'conv2': f'{self.conv2.in_channels} -> {self.conv2.out_channels}',
            'fc2': f'{self.fc2.in_features} -> {self.fc2.out_features}',
            # 连接级层
            'sparse_conv1': f'{self.sparse_conv1.in_channels} -> {self.sparse_conv1.out_channels} (nnz={self.sparse_conv1.num_connections})',
            'sparse_conv2': f'{self.sparse_conv2.in_channels} -> {self.sparse_conv2.out_channels} (nnz={self.sparse_conv2.num_connections})',
            'sparse_fc1': f'{self.sparse_fc1.in_features} -> {self.sparse_fc1.out_features} (nnz={self.sparse_fc1.num_connections})',
        }
    
    def get_sparsity_info(self) -> Dict:
        """获取稀疏度信息"""
        return {
            'sparse_conv1': f'{self.sparse_conv1.sparsity:.1%}',
            'sparse_conv2': f'{self.sparse_conv2.sparsity:.1%}',
            'sparse_fc1': f'{self.sparse_fc1.sparsity:.1%}',
        }


class HybridEvolutionTrainer:
    """混合进化训练器"""
    
    def __init__(self, device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        print(f"使用设备: {device}")
        
        # 创建模型
        self.model = HybridEvolutionModel().to(device)
        
        # 优化器
        self.optimizer = optim.Adam(self.model.parameters(), lr=0.001, weight_decay=1e-4)
        
        # 学习率调度器
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=50)
        
        # 损失函数
        self.criterion = nn.CrossEntropyLoss()
        
        # 进化控制器
        self.wrapper = EvolutionaryOptimizerWrapper(self.optimizer, self.model)
        
        # 注册层间依赖 (神经元级)
        self._register_neuron_level_chains()
        
        # 注册层间依赖 (连接级)
        self._register_connection_level_chains()
        
        # 挂载钩子
        self.wrapper.attach_hooks()
        
        # 训练统计
        self.epoch_stats = []
        
    def _register_neuron_level_chains(self):
        """注册神经元级层的依赖链"""
        # Conv1 -> Conv2
        self.wrapper.chain_layers(self.model.conv1, self.model.conv2)
        # Conv2 -> Adapter1
        # self.wrapper.register_adapter(self.model.conv2, self.model.adapter1)
        # Conv1 -> BN1
        self.wrapper.register_bn(self.model.conv1, self.model.bn1)
        # Conv2 -> BN2
        self.wrapper.register_bn(self.model.conv2, self.model.bn2)
        
    def _register_connection_level_chains(self):
        """注册连接级层的依赖链"""
        # SparseConv1 -> SparseBN1
        self.wrapper.register_sparse_bn(self.model.sparse_conv1, self.model.sparse_bn1)
        # SparseConv2 -> SparseBN2
        self.wrapper.register_sparse_bn(self.model.sparse_conv2, self.model.sparse_bn2)
        # SparseConv1 -> SparseConv2
        self.wrapper.chain_layers(self.model.sparse_conv1, self.model.sparse_conv2)
        # SparseAdapter
        self.wrapper.register_sparse_adapter(self.model.sparse_conv2, self.model.sparse_adapter)
        # SparseFC1 -> FC2
        self.wrapper.chain_layers(self.model.sparse_fc1, self.model.fc2)
        
    def load_data(self, batch_size: int = 64):
        """加载 CIFAR-10 数据集"""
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
        
        train_dataset = torchvision.datasets.CIFAR10(
            root='./data', train=True, download=True, transform=transform_train
        )
        test_dataset = torchvision.datasets.CIFAR10(
            root='./data', train=False, download=True, transform=transform_test
        )
        
        self.train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
        self.test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
        
        print(f"训练集: {len(train_dataset)} 样本, 测试集: {len(test_dataset)} 样本")
        
    def train_epoch(self, epoch: int) -> Dict:
        """训练一个 epoch"""
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        pbar = iter(self.train_loader)
        for batch_idx, (inputs, targets) in enumerate(pbar):
            inputs, targets = inputs.to(self.device), targets.to(self.device)
            
            self.optimizer.zero_grad()
            outputs = self.model(inputs)
            loss = self.criterion(outputs, targets)
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
            
            if (batch_idx + 1) % 100 == 0:
                print(f"  Batch {batch_idx+1}/{len(self.train_loader)}: Loss={loss.item():.4f}, Acc={100.*correct/total:.2f}%")
        
        return {
            'loss': total_loss / len(self.train_loader),
            'accuracy': 100. * correct / total
        }
    
    def evaluate(self) -> Dict:
        """评估模型"""
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for inputs, targets in self.test_loader:
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                outputs = self.model(inputs)
                loss = self.criterion(outputs, targets)
                
                total_loss += loss.item()
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()
        
        return {
            'loss': total_loss / len(self.test_loader),
            'accuracy': 100. * correct / total
        }
    
    def evolve(self, epoch: int, 
               neuron_prune_ratio: float = 0.1,
               neuron_grow_ratio: float = 0.05,
               connection_prune_ratio: float = 0.15,
               connection_grow_ratio: float = 0.05) -> Dict:
        """执行混合进化"""
        
        print("\n" + "="*60)
        print(f"[Epoch {epoch}] 混合粒度进化")
        print("="*60)
        
        # 进化前状态
        print("\n📊 进化前状态:")
        self._print_layer_status()
        
        # 记录进化前的统计
        pre_stats = self._get_evolution_stats()
        
        # 执行进化
        evolution_stats = self.wrapper.evolve_all(
            neuron_prune_ratio=neuron_prune_ratio,
            neuron_grow_ratio=neuron_grow_ratio,
            connection_prune_ratio=connection_prune_ratio,
            connection_grow_ratio=connection_grow_ratio
        )
        
        # 记录进化后的统计
        post_stats = self._get_evolution_stats()
        
        # 打印进化结果
        print("\n🧬 神经元级进化结果:")
        print(f"  - 剪枝神经元: {evolution_stats.get('neuron_pruned', 0)}")
        print(f"  - 生长神经元: {evolution_stats.get('neuron_grown', 0)}")
        self._print_neuron_level_changes(pre_stats, post_stats)
        
        print("\n🔗 连接级进化结果:")
        print(f"  - 剪枝连接: {evolution_stats.get('connection_pruned', 0)}")
        print(f"  - 生长连接: {evolution_stats.get('connection_grown', 0)}")
        print(f"  - 死亡神经元 (因连接剪枝): {evolution_stats.get('neurons_dead', 0)}")
        self._print_connection_level_changes(pre_stats, post_stats)
        
        # 进化后状态
        print("\n📊 进化后状态:")
        self._print_layer_status()
        
        return evolution_stats
    
    def _get_evolution_stats(self) -> Dict:
        """获取当前进化统计"""
        return {
            # 神经元级层维度
            'conv1_out': self.model.conv1.out_channels,
            'conv2_out': self.model.conv2.out_channels,
            'fc2_in': self.model.fc2.in_features,
            'fc2_out': self.model.fc2.out_features,
            # 连接级层连接数
            'sparse_conv1_nnz': self.model.sparse_conv1.num_connections,
            'sparse_conv2_nnz': self.model.sparse_conv2.num_connections,
            'sparse_fc1_nnz': self.model.sparse_fc1.num_connections,
            # 稀疏度
            'sparse_conv1_sparsity': self.model.sparse_conv1.sparsity,
            'sparse_conv2_sparsity': self.model.sparse_conv2.sparsity,
            'sparse_fc1_sparsity': self.model.sparse_fc1.sparsity,
        }
    
    def _print_neuron_level_changes(self, pre: Dict, post: Dict):
        """打印神经元级变化"""
        layers = [
            ('conv1', 'conv1_out'),
            ('conv2', 'conv2_out'),
            ('fc2', 'fc2_out'),
        ]
        for name, key in layers:
            delta = post[key] - pre[key]
            if delta != 0:
                sign = '+' if delta > 0 else ''
                print(f"  - {name}: {pre[key]} -> {post[key]} ({sign}{delta})")
    
    def _print_connection_level_changes(self, pre: Dict, post: Dict):
        """打印连接级变化"""
        layers = [
            ('sparse_conv1', 'sparse_conv1_nnz', 'sparse_conv1_sparsity'),
            ('sparse_conv2', 'sparse_conv2_nnz', 'sparse_conv2_sparsity'),
            ('sparse_fc1', 'sparse_fc1_nnz', 'sparse_fc1_sparsity'),
        ]
        for name, nnz_key, sp_key in layers:
            delta = post[nnz_key] - pre[nnz_key]
            if delta != 0:
                sign = '+' if delta > 0 else ''
                print(f"  - {name}: {pre[nnz_key]} -> {post[nnz_key]} 连接 ({sign}{delta})")
                print(f"    稀疏度: {pre[sp_key]:.1%} -> {post[sp_key]:.1%}")
    
    def _print_layer_status(self):
        """打印当前层状态"""
        print("  [神经元级层]")
        print(f"    conv1: {self.model.conv1.in_channels} -> {self.model.conv1.out_channels} filters")
        print(f"    conv2: {self.model.conv2.in_channels} -> {self.model.conv2.out_channels} filters")
        print(f"    fc2: {self.model.fc2.in_features} -> {self.model.fc2.out_features} neurons")
        
        print("  [连接级层]")
        print(f"    sparse_conv1: {self.model.sparse_conv1.num_connections} 连接, 稀疏度={self.model.sparse_conv1.sparsity:.1%}")
        print(f"    sparse_conv2: {self.model.sparse_conv2.num_connections} 连接, 稀疏度={self.model.sparse_conv2.sparsity:.1%}")
        print(f"    sparse_fc1: {self.model.sparse_fc1.num_connections} 连接, 稀疏度={self.model.sparse_fc1.sparsity:.1%}")
    
    def train(self, epochs: int = 20, evolve_interval: int = 5, 
              warmup_epochs: int = 3):
        """
        完整训练流程
        
        Args:
            epochs: 总训练轮数
            evolve_interval: 进化间隔（每隔多少 epoch 进化一次）
            warmup_epochs: 预热轮数（前几轮不进化）
        """
        print("\n" + "="*60)
        print("混合粒度进化训练 - 开始")
        print("="*60)
        print(f"总轮数: {epochs}, 进化间隔: {evolve_interval}, 预热轮数: {warmup_epochs}")
        
        # 打印初始模型信息
        print("\n📐 初始模型结构:")
        self._print_layer_status()
        
        # 计算初始参数量
        total_params = sum(p.numel() for p in self.model.parameters())
        print(f"\n初始参数量: {total_params:,}")
        
        best_acc = 0
        
        for epoch in range(epochs):
            print(f"\n{'='*60}")
            print(f"Epoch {epoch+1}/{epochs}")
            print('='*60)
            
            # 训练
            start_time = time.time()
            train_stats = self.train_epoch(epoch)
            train_time = time.time() - start_time
            
            # 评估
            eval_stats = self.evaluate()
            
            print(f"\n[训练] Loss: {train_stats['loss']:.4f}, Acc: {train_stats['accuracy']:.2f}%")
            print(f"[测试] Loss: {eval_stats['loss']:.4f}, Acc: {eval_stats['accuracy']:.2f}%")
            print(f"[时间] {train_time:.1f}s")
            
            # 更新最佳准确率
            if eval_stats['accuracy'] > best_acc:
                best_acc = eval_stats['accuracy']
                print(f"🎯 新的最佳准确率: {best_acc:.2f}%")
            
            # 进化
            if epoch >= warmup_epochs and (epoch - warmup_epochs) % evolve_interval == 0:
                evolution_stats = self.evolve(
                    epoch=epoch,
                    neuron_prune_ratio=0.1,
                    neuron_grow_ratio=0.05,
                    connection_prune_ratio=0.15,
                    connection_grow_ratio=0.05
                )
                
                # 记录统计
                self.epoch_stats.append({
                    'epoch': epoch,
                    'train_stats': train_stats,
                    'eval_stats': eval_stats,
                    'evolution_stats': evolution_stats,
                    'layer_info': self.model.get_layer_info(),
                    'sparsity_info': self.model.get_sparsity_info(),
                })
            else:
                self.epoch_stats.append({
                    'epoch': epoch,
                    'train_stats': train_stats,
                    'eval_stats': eval_stats,
                })
            
            # 学习率调度
            self.scheduler.step()
        
        # 训练结束总结
        print("\n" + "="*60)
        print("训练完成 - 最终总结")
        print("="*60)
        print(f"最佳测试准确率: {best_acc:.2f}%")
        
        print("\n📊 最终层状态:")
        self._print_layer_status()
        
        print("\n📈 稀疏度统计:")
        for name, sp in self.model.get_sparsity_info().items():
            print(f"  {name}: {sp}")
        
        return self.epoch_stats


def main():
    """主函数"""
    print("="*60)
    print("LNN 混合粒度进化训练")
    print("神经元级 + 连接级 协同工作演示")
    print("="*60)
    
    # 创建训练器
    trainer = HybridEvolutionTrainer()
    
    # 加载数据
    trainer.load_data(batch_size=64)
    
    # 开始训练
    stats = trainer.train(
        epochs=20,           # 训练 20 轮
        evolve_interval=3,   # 每 3 轮进化一次
        warmup_epochs=2      # 前 2 轮预热
    )
    
    print("\n训练完成！")
    

if __name__ == "__main__":
    main()

