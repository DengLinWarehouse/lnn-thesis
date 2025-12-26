"""
调试脚本：检查 Fisher Score 的分布情况
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../')))

from src.core.life_linear import LifeLinear
from src.core.optimizer_wrapper import EvolutionaryOptimizerWrapper

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class LifeMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.layer1 = LifeLinear(784, 256)
        self.act1 = nn.ReLU()
        self.layer2 = LifeLinear(256, 128)
        self.act2 = nn.ReLU()
        self.layer3 = LifeLinear(128, 10)

    def forward(self, x):
        x = self.flatten(x)
        x = self.act1(self.layer1(x))
        x = self.act2(self.layer2(x))
        x = self.layer3(x)
        return x

def main():
    print(f"Device: {DEVICE}")
    
    # Data
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=100, shuffle=True)
    
    # Model
    model = LifeMLP().to(DEVICE)
    optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    wrapper = EvolutionaryOptimizerWrapper(optimizer, model)
    wrapper.chain_layers(model.layer1, model.layer2)
    wrapper.chain_layers(model.layer2, model.layer3)
    
    criterion = nn.CrossEntropyLoss()
    
    print("\n" + "="*60)
    print("Step 1: 检查初始 Fisher Score")
    print("="*60)
    
    for i, layer in enumerate(wrapper.life_layers):
        score = wrapper.evaluators[layer].get_score()
        if score is not None:
            print(f"Layer {i}: shape={score.shape}, sum={score.sum():.6f}, "
                  f"min={score.min():.6f}, max={score.max():.6f}")
        else:
            print(f"Layer {i}: score is None")
    
    print("\n" + "="*60)
    print("Step 2: 训练 1 个 Epoch，收集 Fisher Score")
    print("="*60)
    
    wrapper.attach_hooks()
    model.train()
    
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(DEVICE), target.to(DEVICE)
        
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        
        if batch_idx % 100 == 0:
            print(f"  Batch {batch_idx}/{len(train_loader)}")
    
    print("\n" + "="*60)
    print("Step 3: 检查训练后 Fisher Score")
    print("="*60)
    
    for i, layer in enumerate(wrapper.life_layers):
        score = wrapper.evaluators[layer].get_score()
        if score is not None:
            print(f"\nLayer {i} ({layer.out_features} neurons):")
            print(f"  Sum: {score.sum():.6f}")
            print(f"  Min: {score.min():.6f}")
            print(f"  Max: {score.max():.6f}")
            print(f"  Mean: {score.mean():.6f}")
            print(f"  Std: {score.std():.6f}")
            
            # 检查分数分布
            norm = torch.norm(score) + 1e-8
            normalized = score / norm
            print(f"  Normalized - Min: {normalized.min():.6f}, Max: {normalized.max():.6f}")
            
            # 检查 20% 阈值
            k = int(score.numel() * 0.2)
            if k > 0:
                threshold = torch.topk(normalized, k, largest=False).values.max()
                below_threshold = (normalized < threshold).sum().item()
                print(f"  20% threshold: {threshold:.6f}")
                print(f"  Neurons below threshold: {below_threshold}/{score.numel()}")
        else:
            print(f"Layer {i}: score is None!")
    
    print("\n" + "="*60)
    print("Step 4: 模拟全局剪枝")
    print("="*60)
    
    # 收集所有分数
    all_scores = []
    for layer in wrapper.life_layers:
        raw_score = wrapper.evaluators[layer].get_score()
        if raw_score is not None:
            norm = torch.norm(raw_score) + 1e-8
            normalized = raw_score / norm
            all_scores.append(normalized)
    
    if all_scores:
        flat_scores = torch.cat(all_scores)
        print(f"Total neurons: {flat_scores.numel()}")
        
        k = int(flat_scores.numel() * 0.2)
        print(f"Target to prune (20%): {k}")
        
        if k > 0:
            threshold = torch.topk(flat_scores, k, largest=False).values.max()
            below_threshold = (flat_scores < threshold).sum().item()
            print(f"Global threshold: {threshold:.6f}")
            print(f"Neurons below threshold: {below_threshold}")
            
            # 每层分析
            offset = 0
            for i, layer in enumerate(wrapper.life_layers):
                n = layer.out_features
                layer_scores = flat_scores[offset:offset+n]
                to_prune = (layer_scores < threshold).sum().item()
                print(f"  Layer {i}: {to_prune}/{n} neurons would be pruned")
                offset += n
    
    wrapper.detach_hooks()
    print("\n✅ 诊断完成")

if __name__ == '__main__':
    main()

