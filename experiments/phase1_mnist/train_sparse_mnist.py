import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import sys
import os
import time

# === 路径修复 (Path Fixing) ===
# 无论脚本从哪里运行，确保 src 目录在 sys.path 中
script_dir = os.path.dirname(os.path.abspath(__file__)) # .../experiments/phase1_mnist
project_root = os.path.dirname(os.path.dirname(os.path.dirname(script_dir))) # .../LifeNeuralNetwork
# 或者是直接定位到 DynamicPhysicalSparsity 根目录
# 我们假设结构是: DynamicPhysicalSparsity/experiments/phase1_mnist/train_sparse_mnist.py
# 所以 project_root 应该是 .../DynamicPhysicalSparsity

# 让我们用相对路径回溯，更安全
# ../../src
src_path = os.path.abspath(os.path.join(script_dir, '../../src'))

print(f"DEBUG: Script dir: {script_dir}")
print(f"DEBUG: Src path: {src_path}")

if not os.path.exists(src_path):
    print(f"CRITICAL ERROR: Src path not found at {src_path}")
    # 尝试另一种可能性 (如果 user 移动了目录)
    src_path = os.path.abspath(os.path.join(script_dir, '../../../src'))
    print(f"DEBUG: Trying alternative src path: {src_path}")

if src_path not in sys.path:
    sys.path.insert(0, src_path)

try:
    from core.life_linear import LifeLinear
    print("SUCCESS: Imported core.life_linear")
except ImportError as e:
    print(f"CRITICAL ERROR: Failed to import core modules. {e}")
    sys.exit(1)

import csv

# === 配置 ===
CONFIG = {
    'batch_size': 100,
    'lr': 1e-3,
    'epochs': 5,
    'prune_rate': 0.1,      # 每次剪掉 10%
    'prune_interval': 100,  # 每 100 batch 剪一次
    'min_neurons': 50,      # 每一层至少保留 50 个神经元
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    'log_file': 'mnist_training_log.csv'
}

class CSVLogger:
    def __init__(self, filename):
        self.filename = filename
        with open(self.filename, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['step', 'epoch', 'loss', 'val_acc', 'total_neurons'])
            
    def log(self, step, epoch, loss, val_acc, neurons):
        with open(self.filename, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([step, epoch, f"{loss:.4f}", f"{val_acc:.2f}", neurons])

class LifeMLP(nn.Module):
    def __init__(self):
        super().__init__()
        # 784 -> 1000 -> 1000 -> 10
        self.fc1 = LifeLinear(784, 1000)
        self.fc2 = LifeLinear(1000, 1000)
        self.fc3 = LifeLinear(1000, 10) # 输出层通常不剪枝，用普通 Linear 也可以，但为了统一用 LifeLinear
        
        self.relu = nn.ReLU()
        self.flatten = nn.Flatten()

    def forward(self, x):
        x = self.flatten(x)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x

    def get_total_neurons(self):
        return self.fc1.out_features + self.fc2.out_features

def train():
    print(f"Using device: {CONFIG['device']}")
    
    # 1. 数据准备
    # 路径优化：指向 DynamicPhysicalSparsity/dataset
    # project_root 在前面已经计算出来了
    dataset_root = os.path.join(project_root, 'dataset')
    
    # 确保 dataset 目录存在
    if not os.path.exists(dataset_root):
        os.makedirs(dataset_root, exist_ok=True)
        
    print(f"Using dataset root: {dataset_root}")
    
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
    # 注意：datasets.MNIST 会在 root 下自动创建 MNIST 文件夹
    train_dataset = datasets.MNIST(dataset_root, train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(dataset_root, train=False, transform=transform)
    
    train_loader = DataLoader(train_dataset, batch_size=CONFIG['batch_size'], shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=1000, shuffle=False)
    
    # 2. 模型与优化器
    model = LifeMLP().to(CONFIG['device'])
    optimizer = optim.Adam(model.parameters(), lr=CONFIG['lr'])
    criterion = nn.CrossEntropyLoss()
    
    print(f"Initial Network Size: {model.get_total_neurons()} hidden neurons")
    
    # 初始化 Logger
    logger = CSVLogger(os.path.join(os.path.dirname(__file__), CONFIG['log_file']))
    
    # 3. 训练循环
    global_step = 0
    
    for epoch in range(1, CONFIG['epochs'] + 1):
        model.train()
        epoch_loss = 0
        correct = 0
        total = 0
        
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(CONFIG['device']), target.to(CONFIG['device'])
            global_step += 1
            
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()
            total += target.size(0)
            
            # === 进化时刻 (Evolution Time) ===
            # 每 interval 步，且不是前 50 步 (Warmup)
            if global_step % CONFIG['prune_interval'] == 0 and global_step > 50:
                print(f"\n[Step {global_step}] Performing Surgery...")
                
                # 对每一层执行剪枝
                for layer_name, layer in [('fc1', model.fc1), ('fc2', model.fc2)]:
                    # 1. 计算要保留的索引
                    # 获取 fisher score
                    scores = layer.fisher_score 
                    n_current = layer.out_features
                    n_keep = int(n_current * (1 - CONFIG['prune_rate']))
                    n_keep = max(n_keep, CONFIG['min_neurons']) # 硬底线
                    
                    if n_keep < n_current:
                        # 选出分数最高的 topk
                        _, keep_indices = torch.topk(scores, n_keep)
                        keep_indices, _ = torch.sort(keep_indices) # 排序索引，保持相对顺序
                        
                        # 2. 执行物理剪枝
                        layer.prune_out_dim(keep_indices, optimizer)
                        
                        # 注意：级联处理 (Cascade)
                        # 如果 fc1 剪枝了，fc2 的 输入维度 必须同步剪枝
                        if layer_name == 'fc1':
                            model.fc2.prune_in_dim(keep_indices, optimizer)
                        elif layer_name == 'fc2':
                            model.fc3.prune_in_dim(keep_indices, optimizer)
                            
                        print(f"  -> Layer {layer_name}: Pruned to {n_keep} neurons")
                
                # 手术后清理显存
                torch.cuda.empty_cache()

            # 打印进度 (每 100 步)
            if batch_idx % 100 == 0:
                current_neurons = model.get_total_neurons()
                print(f'Train Epoch: {epoch} [{batch_idx * len(data)}/{len(train_loader.dataset)} '
                      f'({100. * batch_idx / len(train_loader):.0f}%)]\tLoss: {loss.item():.6f}\t'
                      f'Neurons: {current_neurons}')
                
                # 记录 Log (每 100 步)
                # 为了不频繁 eval，这里 val_acc 暂时填 0，epoch 结束再更新
                logger.log(global_step, epoch, loss.item(), 0.0, current_neurons)

        # Epoch 结束评估
        val_acc = evaluate(model, test_loader, CONFIG['device'])
        final_neurons = model.get_total_neurons()
        print(f"\nEpoch {epoch} Finished. Val Accuracy: {val_acc:.2f}% | Total Neurons: {final_neurons}")
        
        # 记录 Epoch 汇总
        logger.log(global_step, epoch, epoch_loss/len(train_loader), val_acc, final_neurons)


def evaluate(model, test_loader, device):
    model.eval()
    correct = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()
    return 100. * correct / len(test_loader.dataset)

if __name__ == '__main__':
    train()

