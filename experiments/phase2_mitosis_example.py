"""
Phase 2 实验脚本：神经元有丝分裂与分化验证 (Neuron Mitosis & Differentiation Verification)

本脚本用于验证 Phase 2 实现的核心功能：
1. 增强的有丝分裂策略 (Symmetric Orthogonal Perturbation)
2. 神经元分化追踪 (MitosisTracker)
3. 分化健康指数 (DHI) 计算 (包含 CKA, Cosine Similarity, Gradient Divergence)
4. 手术期间的 CPU/GPU 内存迁移

实验目标：
- 观察分裂后的神经元对是否能够成功"分化" (DHI 上升)。
- 验证新的生长策略是否比随机生长更有效（通过观察 Loss 下降曲线和 DHI）。
"""

import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import pandas as pd
import time

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models.life_resnet import LifeResNet
from src.core.optimizer_wrapper import EvolutionaryOptimizerWrapper
from src.monitoring.topology_metrics import TopologyMetricsCalculator
from src.monitoring.gradient_flow import GradientFlowMonitor
from src.monitoring.mitosis_tracker import MitosisTracker
from src.schedulers.evolution_scheduler import AdaptiveEvolutionScheduler
from src.schedulers.checkpoint_manager import CheckpointManager
from src.analysis.visualization import LNNVisualizer

def get_mnist_loaders(batch_size=128):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST('./data', train=False, transform=transform)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    return train_loader, test_loader

def train(model, device, train_loader, optimizer_wrapper, epoch, gradient_monitor):
    model.train()
    optimizer_wrapper.attach_hooks()
    
    total_loss = 0
    correct = 0
    
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        
        optimizer_wrapper.zero_grad()
        output = model(data)
        loss = nn.CrossEntropyLoss()(output, target)
        loss.backward()
        
        # 记录梯度流
        gradient_monitor.compute_gradient_flow()
        
        optimizer_wrapper.step()
        
        total_loss += loss.item()
        pred = output.argmax(dim=1, keepdim=True)
        correct += pred.eq(target.view_as(pred)).sum().item()
            
    optimizer_wrapper.detach_hooks()
    
    avg_loss = total_loss / len(train_loader)
    acc = 100. * correct / len(train_loader.dataset)
    
    return avg_loss, acc

def validate(model, device, test_loader, mitosis_tracker=None):
    model.eval()
    test_loss = 0
    correct = 0
    
    # 如果启用了 MitosisTracker 且启用了缓存，Forward pass 会自动记录激活值
    
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            test_loss += nn.CrossEntropyLoss(reduction='sum')(output, target).item()
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()

    test_loss /= len(test_loader.dataset)
    acc = 100. * correct / len(test_loader.dataset)
    
    return test_loss, acc

def main():
    # 配置
    config = {
        'seed': 42,
        'batch_size': 128,
        'epochs': 30,  # 缩短实验周期，重点看分化
        'lr': 0.001,
        'initial_channels': 16,
        'max_neurons': 2048, # [Fix] Increase cap for ResNet (Layer4 has 512 channels)
        'experiment_name': 'phase2_mitosis_test'
    }
    
    # 设置随机种子
    torch.manual_seed(config['seed'])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 准备目录
    save_dir = os.path.join('experiments', config['experiment_name'])
    os.makedirs(save_dir, exist_ok=True)
    
    # 数据加载
    train_loader, test_loader = get_mnist_loaders(config['batch_size'])
    
    # 模型初始化
    print("初始化 LifeResNet...")
    model = LifeResNet(
        in_channels=1, 
        num_classes=10, 
        base_channels=config['initial_channels']
    ).to(device)
    
    print(f"初始参数量: {sum(p.numel() for p in model.parameters()):,}")
    
    # 优化器
    optimizer = optim.Adam(model.parameters(), lr=config['lr'])
    wrapper = EvolutionaryOptimizerWrapper(optimizer, model)
    
    # 构建依赖链 (Critical for ResNet)
    model.build_chain(wrapper)
    
    # [Fix] 移除分类层，防止输出维度（类别数）被剪枝导致 Loss Error
    # 分类层的输出必须固定为 num_classes (10)
    if model.fc in wrapper.life_layers:
        wrapper.life_layers.remove(model.fc)
        # 同时也从评估器中移除，节省资源
        if model.fc in wrapper.evaluators:
            del wrapper.evaluators[model.fc]
        print(f"已将分类层 {model.fc} 从主动进化列表中移除 (保留被动输入调整)")
    
    # 监控组件
    topology_metrics = TopologyMetricsCalculator(wrapper.life_layers)
    gradient_monitor = GradientFlowMonitor(wrapper.life_layers)
    
    # === Phase 2 新增：Mitosis Tracker ===
    print("初始化 MitosisTracker...")
    mitosis_tracker = MitosisTracker(
        dhi_threshold_fail=0.4,
        dhi_threshold_success=0.75,
        track_duration=100  # 追踪 100 步 (Epochs)
    )
    # 将 tracker 注册到 wrapper 中，以便在生长时自动注册分裂对
    wrapper.set_mitosis_tracker(mitosis_tracker)
    
    # 注册 Hooks 以捕获激活值 (用于 CKA)
    mitosis_tracker.register_hooks(model)
    
    # 调度器 & Checkpoint
    scheduler = AdaptiveEvolutionScheduler(total_epochs=config['epochs'])
    checkpoint_manager = CheckpointManager(save_dir=save_dir)
    visualizer = LNNVisualizer(save_dir)
    
    # 训练日志
    history = {
        'train_loss': [], 'train_acc': [], 
        'val_loss': [], 'val_acc': [],
        'params': [], 'fisher_entropy': [], 'ths': [],
        'successful_mitosis': [], 'failed_mitosis': [] # 记录分化统计
    }
    
    print("============================================================")
    print("开始训练 - Phase 2 有丝分裂与分化验证")
    print("============================================================")
    
    start_time = time.time()
    
    for epoch in range(config['epochs']):
        # 1. 训练
        train_loss, train_acc = train(model, device, train_loader, wrapper, epoch, gradient_monitor)
        
        # 2. 更新 Fisher 统计 (EMA)
        topology_metrics.update_multiscale_fisher()
        
        # 4. 验证 & Mitosis 追踪
        # 为了计算 CKA，我们需要激活值。我们在验证集的一个 Batch 上进行计算即可，不必全集。
        # 开启缓存
        mitosis_tracker.enable_caching()
        
        # 只跑一个 Batch 的验证来获取激活值 (为了速度)
        model.eval()
        data_iter = iter(test_loader)
        sample_data, sample_target = next(data_iter)
        sample_data = sample_data.to(device)
        _ = model(sample_data) # Forward pass triggers hooks
        
        # 更新 Tracker (计算 DHI)
        mitosis_tracker.update(model, wrapper.life_layers)
        
        # 关闭缓存 & 清理
        mitosis_tracker.disable_caching()
        
        # 执行完整验证
        val_loss, val_acc = validate(model, device, test_loader)
        
        # 5. 记录与可视化
        current_params = sum(p.numel() for p in model.parameters())
        entropy = topology_metrics.compute_fisher_entropy()
        ths = topology_metrics.compute_topology_health_score(
            min_gradient_flow=gradient_monitor.get_min_gradient_flow()
        )
        
        # 3. 手术 (Surgery)
        # 获取当前调度参数
        rates = scheduler.get_rates(epoch, entropy)
        prune_rate, grow_rate = rates['prune_rate'], rates['grow_rate']
        
        # 执行手术 (每 Epoch 一次，如果是 Active 阶段)
        if epoch > 0 and (prune_rate > 0 or grow_rate > 0):
            print(f"\n[Epoch {epoch}] 执行手术 ({scheduler.current_phase})")
            
            # 剪枝
            prune_stats = wrapper.prune_global(prune_ratio=prune_rate)
            
            # 生长
            grow_stats = wrapper.grow_global(grow_ratio=grow_rate, max_neurons=config['max_neurons'])
            
            print(f"  剪枝: {prune_stats.get('total_pruned', 0)} | 生长: {grow_stats.get('total_grown', 0)}")
            
            # 重置统计
            wrapper.reset_fisher_stats()
            # 重新注册 hooks (因为层结构变了)
            mitosis_tracker.register_hooks(model)
        
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['params'].append(current_params)
        history['fisher_entropy'].append(entropy)
        history['ths'].append(ths)
        
        tracker_summary = mitosis_tracker.get_summary()
        history['successful_mitosis'].append(tracker_summary['successful'])
        history['failed_mitosis'].append(tracker_summary['failed'])
        
        print(f"Epoch {epoch}/{config['epochs']-1} "
              f"Train: Loss={train_loss:.4f}, Acc={train_acc:.2f}% "
              f"Val: Loss={val_loss:.4f}, Acc={val_acc:.2f}% "
              f"Params: {current_params:,} "
              f"Mitosis: ✅{tracker_summary['successful']} ❌{tracker_summary['failed']} "
              f"Tracking: {tracker_summary['currently_tracking']}")
        
        # Checkpoint
        metrics = {
            'val_acc': val_acc,
            'param_efficiency': 1.0 / (current_params + 1e-5), # 简单起见
            'ths': ths,
            'train_loss': train_loss,
            'train_acc': train_acc,
            'val_loss': val_loss,
            'total_params': current_params,
            'fisher_entropy': entropy
        }
        checkpoint_manager.save(model, optimizer, epoch, metrics, wrapper.life_layers)

    total_time = time.time() - start_time
    print(f"\n训练完成! 耗时: {total_time:.1f}s")
    
    # 打印最终报告
    mitosis_tracker.print_report()
    gradient_monitor.print_report()
    
    # 绘制结果
    # 注意：history 是字典列表，需要转换格式适配 plot_triple_metrics
    # 但 visualizer.plot_triple_metrics 期望的是 csv 文件路径或 DataFrame
    # 这里我们简单手动绘制一下，或者将 history 保存为 csv 再调用
    
    df_history = pd.DataFrame(history)
    csv_path = os.path.join(save_dir, 'training_log.csv')
    df_history.to_csv(csv_path, index_label='Epoch')
    
    visualizer.plot_triple_metrics(csv_path, save_path=os.path.join(save_dir, 'triple_metrics.png'))
    visualizer.plot_parameter_evolution(csv_path, save_path=os.path.join(save_dir, 'param_evolution.png'))
    # visualizer.create_dashboard(history) # dashboard 可能也需要适配
    
    # 额外：绘制 Mitosis 成功/失败 曲线
    plt.figure(figsize=(10, 6))
    plt.plot(history['successful_mitosis'], label='Successful Differentiation')
    plt.plot(history['failed_mitosis'], label='Failed Differentiation')
    plt.title('Neuron Mitosis & Differentiation Analysis')
    plt.xlabel('Epoch')
    plt.ylabel('Count')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(save_dir, 'mitosis_analysis.png'))
    plt.close()
    
    print(f"所有结果已保存至: {save_dir}")

if __name__ == '__main__':
    main()

