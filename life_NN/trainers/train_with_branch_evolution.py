"""
分支进化训练器(Branch Evolution Trainer)

提供完整的训练流程，集成分支进化机制。

功能：
- 标准训练循环
- 自动分支进化（生长、死亡、接管）
- 训练监控和日志记录
- 模型检查点保存
- 进化历史可视化

作者：DengLinWarehouse
创建日期：2025-10-09
版本：1.0
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import sys
import os
from typing import Dict, Any, Optional, Callable
import json
from datetime import datetime

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# 尝试导入tqdm，如果没有则使用简单的替代
try:
    from tqdm import tqdm
except ImportError:
    print("Warning: tqdm not installed, using simple progress display")
    def tqdm(iterable, **kwargs):
        """简单的tqdm替代"""
        desc = kwargs.get('desc', '')
        if desc:
            print(f"{desc}")
        return iterable

from life_NN.models.layers import BranchAwareLifeSequential
from life_NN.utils.branch_manager import BranchManager
from life_NN.utils.branch_factory import BranchFactory
from life_NN.trainers.branch_evolution_controller import BranchEvolutionController
from life_NN.utils.branch_config_parser import BranchConfigParser


def train(config: Dict) -> Dict[str, Any]:
    """
    分支进化训练的主入口函数（与标准训练器兼容）
    
    参数：
        config: 完整的配置字典
    
    返回：
        Dict: 训练结果统计
    """
    print("[Branch Evolution Trainer] Initializing from config...")
    
    # 导入必要的组件
    from life_NN.data.cifar import make_cifar100_loaders
    from life_NN.trainers.cifar100 import build_model_from_cfg
    from life_NN.utils.device_utils import get_device
    
    # 获取设备
    device = get_device()
    print(f"[Branch Evolution Trainer] Using device: {device}")
    
    # 创建数据加载器
    print("[Branch Evolution Trainer] Loading CIFAR-100 dataset...")
    train_loader, val_loader, test_loader = make_cifar100_loaders(
        config["dataset"]["path"],
        config["train"]["batch_size"],
        download=True,
        num_workers=int(config["train"].get("num_workers", 0)),
        normalization=str(config["dataset"].get("normalization", "imagenet")),
        seed=int(config.get("current_seed", config.get("seed_list", [0])[0])),
    )
    
    # 构建模型
    print("[Branch Evolution Trainer] Building model...")
    model = build_model_from_cfg(config, config["dataset"]["num_classes"])
    model = model.to(device)
    
    # 创建优化器
    print("[Branch Evolution Trainer] Creating optimizer...")
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["train"]["optimizer"]["lr"]),
        weight_decay=float(config["train"]["optimizer"].get("weight_decay", 0.0)),
    )
    
    # 创建损失函数
    criterion = nn.CrossEntropyLoss()
    
    # 提取训练参数
    num_epochs = int(config["train"]["epochs"])
    save_dir = config.get("output_dir", "./experiments/branch_evolution")
    
    # 获取配置文件路径（从 config 推断）
    config_path = config.get("config_file_path", "life_NN/configs/tasks/cifar100_branch_evolution.yaml")
    
    print(f"[Branch Evolution Trainer] Training for {num_epochs} epochs")
    print(f"[Branch Evolution Trainer] Output directory: {save_dir}")
    
    # 调用底层训练函数
    return train_with_branch_evolution(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        criterion=criterion,
        num_epochs=num_epochs,
        device=str(device),
        config_path=config_path,
        config_dict=config,  # 传递配置字典
        save_dir=save_dir,
        log_interval=int(config.get("train", {}).get("log_interval_steps", 100)),
        save_checkpoint=True,
        enable_branch_evolution=config.get("branch_evolution", {}).get("enabled", True),
    )


def train_with_branch_evolution(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: Optional[DataLoader] = None,
    optimizer: Optional[torch.optim.Optimizer] = None,
    criterion: Optional[nn.Module] = None,
    num_epochs: int = 50,
    device: str = 'cpu',
    config_path: str = 'config/master_config.yaml',
    config_dict: Optional[Dict] = None,  # 新增：直接传递配置字典
    save_dir: str = './experiments/branch_evolution',
    log_interval: int = 100,
    save_checkpoint: bool = True,
    enable_branch_evolution: bool = True,
    **kwargs
) -> Dict[str, Any]:
    """
    使用分支进化机制的训练函数
    
    参数：
        model: 神经网络模型（应该使用BranchAwareLifeSequential）
        train_loader: 训练数据加载器
        val_loader: 验证数据加载器（可选）
        optimizer: 优化器（如果为None，使用Adam）
        criterion: 损失函数（如果为None，使用CrossEntropyLoss）
        num_epochs: 训练轮数
        device: 设备（cpu/cuda）
        config_path: 配置文件路径
        save_dir: 保存目录
        log_interval: 日志记录间隔（步数）
        save_checkpoint: 是否保存检查点
        enable_branch_evolution: 是否启用分支进化
        **kwargs: 其他参数
    
    返回：
        Dict: 训练结果
            - best_val_acc: 最佳验证准确率
            - final_train_loss: 最终训练损失
            - evolution_summary: 进化历史总结
            - model_path: 保存的模型路径
    """
    # 创建保存目录
    os.makedirs(save_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_dir = os.path.join(save_dir, f"exp_{timestamp}")
    os.makedirs(exp_dir, exist_ok=True)
    
    # 移动模型到设备
    model = model.to(device)
    
    # 默认优化器和损失函数
    if optimizer is None:
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    if criterion is None:
        criterion = nn.CrossEntropyLoss()
    
    # 初始化分支进化组件（如果启用）
    evolution_controller = None
    if enable_branch_evolution:
        try:
            # 优先使用传入的配置字典，否则解析配置文件
            if config_dict and 'branch_evolution' in config_dict:
                print("📋 从配置字典加载分支进化设置...")
                branch_evo_config = config_dict['branch_evolution']
                
                # 检查是否启用
                if not branch_evo_config.get('enabled', False):
                    print("⚠️  分支进化在配置中被禁用，将使用标准训练")
                    enable_branch_evolution = False
                else:
                    # 直接从配置字典提取参数
                    lifecycle = branch_evo_config.get('lifecycle', {})
                    cooldown = branch_evo_config.get('cooldown', {})
                    fusion = branch_evo_config.get('fusion', {})
                    
                    # 创建分支管理器参数
                    mainnet_takeover_cfg = branch_evo_config.get('mainnet_takeover', {})
                    manager_params = {
                        'max_branches': branch_evo_config.get('max_branches', 5),
                        'growth_cooldown': cooldown.get('growth_cooldown', 100),
                        'death_cooldown': cooldown.get('death_cooldown', 100),
                        'enable_takeover': mainnet_takeover_cfg.get('enabled', True),
                        'takeover_health_threshold': mainnet_takeover_cfg.get('health_threshold', 0.3),
                        'takeover_advantage_margin': mainnet_takeover_cfg.get('advantage_margin', 0.15),
                    }
                    
                    branch_manager = BranchManager(**manager_params)
                    
                    # 创建分支工厂（使用建议的分支结构）
                    suggested_structures = branch_evo_config.get('suggested_structures', [])
                    branch_factory = BranchFactory(structure_hints=suggested_structures)
                    
                    # 创建进化控制器参数
                    mainnet_takeover_cfg = branch_evo_config.get('mainnet_takeover', {})
                    evolution_params = {
                        'evolution_interval': branch_evo_config.get('evolution_check_interval', 200),
                        'enable_growth': True,
                        'enable_death': True,
                        'enable_takeover': mainnet_takeover_cfg.get('enabled', True),
                        'growth_triggers': branch_evo_config.get('growth_triggers', []),
                        'death_triggers': branch_evo_config.get('death_triggers', []),
                        'importance': branch_evo_config.get('importance', {}),
                        'fusion': branch_evo_config.get('fusion', {}),
                        'redundancy': branch_evo_config.get('redundancy', {}),
                        'takeover': mainnet_takeover_cfg,  # 添加完整的takeover配置
                    }
                    
                    evolution_controller = BranchEvolutionController(
                        model=model,
                        branch_manager=branch_manager,
                        branch_factory=branch_factory,
                        evolution_params=evolution_params,
                        optimizer=optimizer,
                        device=device
                    )
                    
                    print("✓ 分支进化系统初始化成功")
                    print(f"  - 最大分支数: {manager_params['max_branches']}")
                    print(f"  - 进化间隔: {evolution_params['evolution_interval']}步")
                    print(f"  - 生长冷却期: {manager_params['growth_cooldown']}步")
                    
            else:
                # 回退到文件解析
                print("📋 从配置文件加载分支进化设置...")
                config_parser = BranchConfigParser(config_path)
                
                # 检查是否启用分支进化
                if not config_parser.is_enabled():
                    print("⚠️  分支进化在配置中被禁用，将使用标准训练")
                    enable_branch_evolution = False
                else:
                    branch_config = config_parser.parse_from_master_config()
                    
                    # 创建分支管理器
                    manager_params = config_parser.get_manager_params()
                    branch_manager = BranchManager(**manager_params)
                    
                    # 创建分支工厂
                    branch_factory = BranchFactory(
                        structure_hints=branch_config['structure_hints']
                    )
                    
                    # 创建进化控制器
                    evolution_params = config_parser.get_evolution_params()
                    evolution_controller = BranchEvolutionController(
                        model=model,
                        branch_manager=branch_manager,
                        branch_factory=branch_factory,
                        evolution_params=evolution_params,
                        optimizer=optimizer,
                        device=device
                    )
                    
                    print("✓ 分支进化系统初始化成功")
                    print(f"  - 最大分支数: {manager_params['max_branches']}")
                    print(f"  - 进化间隔: {evolution_params['evolution_interval']}步")
                    print(f"  - 生长冷却期: {manager_params['growth_cooldown']}步")
                
        except Exception as e:
            print(f"⚠️  分支进化初始化失败: {e}")
            import traceback
            traceback.print_exc()
            print("   将使用标准训练")
            enable_branch_evolution = False
            evolution_controller = None
    
    # 训练历史
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': [],
        'evolution_events': [],
    }
    
    best_val_acc = 0.0
    global_step = 0
    
    print("\n" + "=" * 70)
    print(f"开始训练 - {num_epochs} epochs")
    print("=" * 70)
    
    # 训练循环
    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")
        
        for batch_idx, (data, target) in enumerate(pbar):
            global_step += 1
            
            # 移动数据到设备
            data, target = data.to(device), target.to(device)
            
            # 前向传播
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            
            # 反向传播
            loss.backward()
            optimizer.step()
            
            # 统计
            epoch_loss += loss.item()
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()
            
            # 更新进度条
            train_acc = 100. * correct / total
            if hasattr(pbar, 'set_postfix'):  # tqdm 可用时才更新进度条
                pbar.set_postfix({
                    'loss': f"{loss.item():.4f}",
                    'acc': f"{train_acc:.2f}%"
                })
            elif batch_idx % 100 == 0:  # 无tqdm时，每100批次打印一次
                print(f"  Batch {batch_idx}/{len(train_loader)}: loss={loss.item():.4f}, acc={train_acc:.2f}%")
            
            # 分支进化检查（如果启用）
            if enable_branch_evolution and evolution_controller is not None:
                result = evolution_controller.check_and_evolve(
                    step=global_step,
                    loss=loss.item(),
                    accuracy=train_acc / 100.0
                )
                
                if result['evolved']:
                    history['evolution_events'].extend(result['events'])
            
            # 定期记录
            if global_step % log_interval == 0:
                history['train_loss'].append(loss.item())
                history['train_acc'].append(train_acc)
        
        # Epoch统计
        avg_train_loss = epoch_loss / len(train_loader)
        train_accuracy = 100. * correct / total
        
        print(f"\nEpoch {epoch+1} 训练完成:")
        print(f"  - 平均损失: {avg_train_loss:.4f}")
        print(f"  - 训练准确率: {train_accuracy:.2f}%")
        
        # 验证（如果提供了验证集）
        if val_loader is not None:
            val_loss, val_acc = evaluate(model, val_loader, criterion, device)
            history['val_loss'].append(val_loss)
            history['val_acc'].append(val_acc)
            
            print(f"  - 验证损失: {val_loss:.4f}")
            print(f"  - 验证准确率: {val_acc:.2f}%")
            
            # 保存最佳模型
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                if save_checkpoint:
                    best_model_path = os.path.join(exp_dir, 'best_model.pth')
                    torch.save({
                        'epoch': epoch,
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'val_acc': val_acc,
                        'train_acc': train_accuracy,
                    }, best_model_path)
                    print(f"  ✓ 保存最佳模型: {best_model_path}")
        
        # 定期保存检查点
        if save_checkpoint and (epoch + 1) % 10 == 0:
            checkpoint_path = os.path.join(exp_dir, f'checkpoint_epoch_{epoch+1}.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': avg_train_loss,
                'train_acc': train_accuracy,
            }, checkpoint_path)
    
    # 训练结束
    print("\n" + "=" * 70)
    print("训练完成！")
    print("=" * 70)
    
    # 保存最终模型
    if save_checkpoint:
        final_model_path = os.path.join(exp_dir, 'final_model.pth')
        torch.save({
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'history': history,
        }, final_model_path)
        print(f"✓ 最终模型已保存: {final_model_path}")
    
    # 保存训练历史
    history_path = os.path.join(exp_dir, 'training_history.json')
    with open(history_path, 'w', encoding='utf-8') as f:
        # 转换不可序列化的对象
        serializable_history = {
            'train_loss': history['train_loss'],
            'train_acc': history['train_acc'],
            'val_loss': history['val_loss'],
            'val_acc': history['val_acc'],
            'evolution_events': [
                {
                    'step': e.step,
                    'type': e.event_type,
                    'branch_id': e.branch_id,
                    'reasons': e.reasons,
                }
                for e in history['evolution_events']
            ]
        }
        json.dump(serializable_history, f, indent=2)
    print(f"✓ 训练历史已保存: {history_path}")
    
    # 保存进化日志（如果启用）
    evolution_summary = None
    if enable_branch_evolution and evolution_controller is not None:
        evolution_log_path = os.path.join(exp_dir, 'evolution_log.json')
        evolution_controller.save_evolution_log(evolution_log_path)
        
        evolution_summary = evolution_controller.get_evolution_summary()
        print(f"\n分支进化统计:")
        print(f"  - 总生长次数: {evolution_summary['growths']}")
        print(f"  - 总死亡次数: {evolution_summary['deaths']}")
        print(f"  - 总接管次数: {evolution_summary['takeovers']}")
        print(f"  - 当前存活分支: {evolution_summary['current_branches']}")
    
    print("=" * 70)
    
    # 返回结果
    return {
        'best_val_acc': best_val_acc,
        'final_train_loss': history['train_loss'][-1] if history['train_loss'] else 0.0,
        'final_train_acc': history['train_acc'][-1] if history['train_acc'] else 0.0,
        'evolution_summary': evolution_summary,
        'model_path': os.path.join(exp_dir, 'best_model.pth') if save_checkpoint else None,
        'exp_dir': exp_dir,
        'history': history,
    }


def evaluate(model: nn.Module,
            data_loader: DataLoader,
            criterion: nn.Module,
            device: str) -> tuple:
    """
    评估模型
    
    参数：
        model: 模型
        data_loader: 数据加载器
        criterion: 损失函数
        device: 设备
    
    返回：
        (val_loss, val_acc): 验证损失和准确率
    """
    model.eval()
    val_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for data, target in data_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            loss = criterion(output, target)
            
            val_loss += loss.item()
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()
    
    val_loss /= len(data_loader)
    val_acc = 100. * correct / total
    
    return val_loss, val_acc


# 示例使用函数
def train_cifar10_with_branch_evolution():
    """
    CIFAR-10数据集上的分支进化训练示例
    
    这是一个完整的示例，展示如何使用分支进化训练。
    """
    import torchvision
    import torchvision.transforms as transforms
    
    print("=" * 70)
    print("CIFAR-10 分支进化训练示例")
    print("=" * 70)
    
    # 设备
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\n使用设备: {device}")
    
    # 数据准备
    print("\n准备数据...")
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    
    trainset = torchvision.datasets.CIFAR10(
        root='./dataset/CIFAR-10', train=True, download=True, transform=transform
    )
    train_loader = DataLoader(trainset, batch_size=128, shuffle=True, num_workers=2)
    
    testset = torchvision.datasets.CIFAR10(
        root='./dataset/CIFAR-10', train=False, download=True, transform=transform
    )
    test_loader = DataLoader(testset, batch_size=128, shuffle=False, num_workers=2)
    
    print(f"训练集大小: {len(trainset)}")
    print(f"测试集大小: {len(testset)}")
    
    # 创建模型（简单的ResNet风格网络）
    print("\n创建模型...")
    
    # 使用BranchAwareLifeSequential
    model = BranchAwareLifeSequential([
        nn.Conv2d(3, 64, kernel_size=3, padding=1),
        nn.BatchNorm2d(64),
        nn.ReLU(),
        nn.MaxPool2d(2),
        
        nn.Conv2d(64, 128, kernel_size=3, padding=1),
        nn.BatchNorm2d(128),
        nn.ReLU(),
        nn.MaxPool2d(2),
        
        nn.Conv2d(128, 256, kernel_size=3, padding=1),
        nn.BatchNorm2d(256),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d((4, 4)),
        
        nn.Flatten(),
        nn.Linear(256 * 4 * 4, 512),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(512, 10),
    ])
    
    print(f"模型参数数量: {sum(p.numel() for p in model.parameters())}")
    
    # 开始训练
    result = train_with_branch_evolution(
        model=model,
        train_loader=train_loader,
        val_loader=test_loader,
        num_epochs=20,
        device=device,
        enable_branch_evolution=True,  # 启用分支进化
        save_checkpoint=True,
    )
    
    # 打印结果
    print("\n" + "=" * 70)
    print("训练结果:")
    print("=" * 70)
    print(f"最佳验证准确率: {result['best_val_acc']:.2f}%")
    print(f"最终训练准确率: {result['final_train_acc']:.2f}%")
    
    if result['evolution_summary']:
        print(f"\n分支进化统计:")
        summary = result['evolution_summary']
        print(f"  - 总进化事件: {summary['total_events']}")
        print(f"  - 分支生长: {summary['growths']}次")
        print(f"  - 分支死亡: {summary['deaths']}次")
        print(f"  - 主干接管: {summary['takeovers']}次")
        print(f"  - 当前分支数: {summary['current_branches']}")
    
    print(f"\n实验目录: {result['exp_dir']}")
    print("=" * 70)


if __name__ == "__main__":
    # 运行示例
    train_cifar10_with_branch_evolution()

