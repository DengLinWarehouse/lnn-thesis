"""
Phase 1 示例：基础监控模块集成

展示如何使用 v2.4 的拓扑度量、梯度流监控和自适应衰减功能。

运行方式:
    python experiments/phase1_monitoring_example.py
"""

import sys
sys.path.insert(0, '.')

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import csv
from pathlib import Path

# 导入 LNN 核心模块
from src.core.life_linear import LifeLinear
from src.core.optimizer_wrapper import EvolutionaryOptimizerWrapper

# 导入 v2.4 新模块
from src.monitoring.topology_metrics import TopologyMetricsCalculator
from src.monitoring.gradient_flow import GradientFlowMonitor
from src.schedulers.evolution_scheduler import AdaptiveEvolutionScheduler
from src.schedulers.checkpoint_manager import CheckpointManager
from src.analysis.visualization import LNNVisualizer


# ==================== 简单的 Life MLP 模型 ====================
class LifeMLP(nn.Module):
    """简单的三层 MLP（用于 MNIST）"""
    def __init__(self, input_dim=784, hidden_dim=256, num_classes=10):
        super().__init__()
        self.fc1 = LifeLinear(input_dim, hidden_dim)
        self.relu1 = nn.ReLU()
        self.fc2 = LifeLinear(hidden_dim, hidden_dim)
        self.relu2 = nn.ReLU()
        self.fc3 = LifeLinear(hidden_dim, num_classes)
    
    def forward(self, x):
        x = x.view(x.size(0), -1)  # Flatten
        x = self.relu1(self.fc1(x))
        x = self.relu2(self.fc2(x))
        x = self.fc3(x)
        return x


# ==================== 训练函数 ====================
def train_one_epoch(
    model, 
    optimizer_wrapper, 
    dataloader, 
    device,
    gradient_monitor
):
    """训练一个 epoch"""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    
    for batch_idx, (data, target) in enumerate(dataloader):
        data, target = data.to(device), target.to(device)
        
        # 前向传播
        optimizer_wrapper.zero_grad()
        output = model(data)
        loss = nn.functional.cross_entropy(output, target)
        
        # 反向传播
        loss.backward()
        
        # 梯度流监控（在 step 之前）
        gradient_monitor.compute_gradient_flow()
        
        # 优化器更新
        optimizer_wrapper.step()
        
        # 统计
        total_loss += loss.item()
        pred = output.argmax(dim=1)
        correct += pred.eq(target).sum().item()
        total += target.size(0)
    
    avg_loss = total_loss / len(dataloader)
    accuracy = 100.0 * correct / total
    
    return avg_loss, accuracy


def validate(model, dataloader, device):
    """验证模型"""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for data, target in dataloader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            loss = nn.functional.cross_entropy(output, target)
            
            total_loss += loss.item()
            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()
            total += target.size(0)
    
    avg_loss = total_loss / len(dataloader)
    accuracy = 100.0 * correct / total
    
    return avg_loss, accuracy


# ==================== 主训练循环 ====================
def main():
    # 超参数
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    num_epochs = 50
    batch_size = 128
    learning_rate = 0.001
    
    # 数据集
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST('./data', train=False, transform=transform)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    # 创建模型
    model = LifeMLP(input_dim=784, hidden_dim=256, num_classes=10).to(device)
    print(f"模型创建完成，初始参数量: {sum(p.numel() for p in model.parameters()):,}")
    
    # 创建优化器
    base_optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    optimizer_wrapper = EvolutionaryOptimizerWrapper(base_optimizer, model)
    
    # 构建依赖链
    optimizer_wrapper.chain_layers(model.fc1, model.fc2)
    optimizer_wrapper.chain_layers(model.fc2, model.fc3)
    
    # ==================== v2.4 新模块初始化 ====================
    
    # 1. 拓扑度量计算器（启用多时间尺度）
    topology_metrics = TopologyMetricsCalculator(
        life_layers=optimizer_wrapper.life_layers,
        enable_multiscale=True,
        beta_short=0.9,
        beta_long=0.999
    )
    
    # 2. 梯度流监控器
    gradient_monitor = GradientFlowMonitor(
        model=model,
        gradient_vanish_threshold=1e-6,
        gradient_explode_threshold=100.0
    )
    
    # 3. 自适应衰减调度器
    scheduler = AdaptiveEvolutionScheduler(
        total_epochs=num_epochs,
        base_prune_rate=0.1,
        base_grow_rate=0.1,
        explore_phase_ratio=0.3,
        finetune_phase_ratio=0.8
    )
    
    # 4. Checkpoint 管理器
    checkpoint_mgr = CheckpointManager(
        save_dir='./checkpoints/phase1_example',
        checkpoint_interval=5,
        max_checkpoints=10
    )
    
    # 5. 可视化工具
    visualizer = LNNVisualizer()
    
    # ==================== 训练日志 ====================
    log_dir = Path('./experiments/phase1_mnist/')
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / 'training_log.csv'
    
    with open(log_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            'Epoch', 'train_loss', 'train_acc', 'val_loss', 'val_acc',
            'Params', 'Pruned', 'Grown',
            'fisher_entropy', 'layer_entropy', 'ths',
            'min_grad_flow', 'avg_grad_flow',
            'phase', 'prune_rate', 'grow_rate'
        ])
    
    # ==================== 主训练循环 ====================
    print("\n" + "="*60)
    print("开始训练 - Phase 1 监控模块演示")
    print("="*60)
    
    global_step = 0
    
    for epoch in range(num_epochs):
        # 训练
        train_loss, train_acc = train_one_epoch(
            model, optimizer_wrapper, train_loader, device, gradient_monitor
        )
        
        # 验证
        val_loss, val_acc = validate(model, test_loader, device)
        
        # 更新多时间尺度 Fisher（如果启用）
        if topology_metrics.enable_multiscale:
            topology_metrics.update_multiscale_fisher()
        
        # 计算拓扑度量
        fisher_entropy = topology_metrics.compute_fisher_entropy()
        layer_entropy = topology_metrics.compute_layer_entropy()
        min_grad_flow = gradient_monitor.get_min_gradient_flow()
        avg_grad_flow = gradient_monitor.get_avg_gradient_flow()
        
        # 计算 THS
        ths = topology_metrics.compute_topology_health_score(
            min_gradient_flow=min_grad_flow
        )
        
        # 获取衰减配置
        evolution_config = scheduler.get_rates(epoch, fisher_entropy)
        
        # 执行手术（基于 Epoch 的触发逻辑 - 修复版）
        # 原问题：step 基于 batch 累加，但检查只在 epoch 结束时进行，导致 global_step % 100 极少命中
        # 新逻辑：只要调度器给出了非零的 rate，每个 epoch 都执行一次手术
        pruned_count = 0
        grown_count = 0
        
        should_surgery = (evolution_config['prune_rate'] > 0 or evolution_config['grow_rate'] > 0)
        
        if should_surgery:
            print(f"\n[Epoch {epoch}] 执行手术 - {evolution_config['description']}")
            
            # 剪枝
            if evolution_config['prune_rate'] > 0:
                prune_result = optimizer_wrapper.prune_global(evolution_config['prune_rate'])
                pruned_count = prune_result.get('total_pruned', 0)
                print(f"  剪枝: {pruned_count} 个神经元")
            
            # 生长
            if evolution_config['grow_rate'] > 0:
                grow_result = optimizer_wrapper.grow_global(evolution_config['grow_rate'])
                grown_count = grow_result.get('total_grown', 0)
                print(f"  生长: {grown_count} 个神经元")
        
        # 计算当前参数量
        total_params = sum(p.numel() for p in model.parameters())
        
        # 记录日志
        with open(log_file, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                epoch, train_loss, train_acc, val_loss, val_acc,
                total_params, pruned_count, grown_count,
                fisher_entropy, layer_entropy, ths,
                min_grad_flow, avg_grad_flow,
                evolution_config['phase'],
                evolution_config['prune_rate'],
                evolution_config['grow_rate']
            ])
        
        # 打印进度
        print(f"\nEpoch {epoch}/{num_epochs-1}")
        print(f"  Train: Loss={train_loss:.4f}, Acc={train_acc:.2f}%")
        print(f"  Val:   Loss={val_loss:.4f}, Acc={val_acc:.2f}%")
        print(f"  Params: {total_params:,}")
        print(f"  Fisher Entropy: {fisher_entropy:.4f}")
        print(f"  THS: {ths:.4f}")
        print(f"  Phase: {evolution_config['phase']}")
        
        # Checkpoint 保存
        if checkpoint_mgr.should_save(epoch):
            checkpoint_mgr.save_checkpoint(
                epoch=epoch,
                model=model,
                optimizer=base_optimizer,
                metrics={
                    'train_loss': train_loss,
                    'train_acc': train_acc,
                    'val_loss': val_loss,
                    'val_acc': val_acc,
                    'total_params': total_params,
                    'fisher_entropy': fisher_entropy,
                    'ths': ths
                }
            )
        
        global_step += len(train_loader)
    
    # ==================== 训练结束，生成报告 ====================
    print("\n" + "="*60)
    print("训练完成！生成报告...")
    print("="*60)
    
    # 打印各种报告
    topology_metrics.print_report() if hasattr(topology_metrics, 'print_report') else None
    gradient_monitor.print_report()
    scheduler.print_report()
    checkpoint_mgr.print_report()
    
    # 生成可视化
    print("\n生成可视化...")
    visualizer.plot_triple_metrics(str(log_file), save_path=str(log_dir / 'triple_metrics.png'))
    visualizer.plot_parameter_evolution(str(log_file), save_path=str(log_dir / 'param_evolution.png'))
    visualizer.plot_topology_health_dashboard(str(log_file), save_path=str(log_dir / 'dashboard.png'))
    
    gradient_monitor.plot_gradient_flow(save_path=str(log_dir / 'gradient_flow.png'))
    scheduler.plot_schedule(save_path=str(log_dir / 'schedule.png'))
    
    # 导出最优模型
    best_model_path = str(log_dir / 'best_model.pt')
    checkpoint_mgr.export_best_model(best_model_path, criterion='composite')
    
    print(f"\n✅ 所有结果已保存到: {log_dir}")
    print(f"✅ 训练日志: {log_file}")
    print(f"✅ 最优模型: {best_model_path}")


if __name__ == '__main__':
    main()

