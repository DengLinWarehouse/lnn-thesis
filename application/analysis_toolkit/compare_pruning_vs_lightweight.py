# -*- coding: utf-8 -*-
"""
物理剪枝 ResNet vs 轻量化模型 对比实验
======================================

验证"物理剪枝后的大模型"相对于"原生轻量化模型"的优势。

对比模型:
- 物理剪枝ResNet-50 (SparseLifeResNet50): 本课题方法
- MobileNetV3-Small: 原生轻量化模型 (~2.5M参数)

对比指标:
1. 准确率 (Top-1 Accuracy)
2. 参数量 (Parameters)
3. 模型大小 (Model Size MB)
4. 推理时间 (Inference Time)
5. 训练稳定性

用法:
    # 运行完整对比实验（需要先训练好模型）
    python analysis_toolkit/compare_pruning_vs_lightweight.py --run-all
    
    # 仅生成对比报告（使用已有实验结果）
    python analysis_toolkit/compare_pruning_vs_lightweight.py --report-only
    
    # 指定已有实验目录
    python analysis_toolkit/compare_pruning_vs_lightweight.py --report-only \
        --sparse-exp experiments/sparse_xxx \
        --mobilenet-exp experiments/mobilenet/xxx

创建日期: 2026-01-15
"""

import os
import sys
import argparse
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, Tuple

if sys.platform == 'win32' and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

import torch
import torch.nn as nn
from torchvision import models
from tqdm import tqdm

# 添加路径
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / 'src'
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from models.lnn import SparseLifeResNet50, AdaptiveEvolutionScheduler
from data import get_loaders


# ==================== 工具函数 ====================

def count_parameters(model) -> Dict:
    """统计模型参数量"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {'total': total, 'trainable': trainable}


def get_model_size_mb(model) -> float:
    """获取模型大小（MB）"""
    param_size = 0
    buffer_size = 0
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()
    return (param_size + buffer_size) / 1024 / 1024


def count_connections(model) -> int:
    """统计稀疏模型的实际连接数"""
    total_connections = 0
    for name, m in model.named_modules():
        if hasattr(m, 'num_connections'):
            total_connections += m.num_connections
        elif hasattr(m, 'weight') and m.weight is not None:
            total_connections += m.weight.numel()
    return total_connections


@torch.no_grad()
def measure_inference_time(model, device, input_size=(1, 3, 224, 224), num_runs=100) -> Dict:
    """测量推理时间"""
    model.eval()
    dummy_input = torch.randn(*input_size).to(device)
    
    # 预热
    for _ in range(10):
        _ = model(dummy_input)
    
    if device.type == 'cuda':
        torch.cuda.synchronize()
    
    start_time = time.time()
    for _ in range(num_runs):
        _ = model(dummy_input)
        if device.type == 'cuda':
            torch.cuda.synchronize()
    end_time = time.time()
    
    avg_time = (end_time - start_time) / num_runs * 1000
    return {
        'avg_inference_time_ms': avg_time,
        'fps': 1000 / avg_time,
        'num_runs': num_runs
    }


@torch.no_grad()
def evaluate_model(model, loader, device) -> Dict:
    """评估模型性能"""
    model.eval()
    correct = 0
    total = 0
    
    all_preds = []
    all_labels = []
    
    for images, labels in tqdm(loader, desc='Evaluating'):
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = outputs.max(1)
        
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        all_preds.extend(predicted.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())
    
    accuracy = correct / total
    
    # 计算每类准确率
    from collections import defaultdict
    class_correct = defaultdict(int)
    class_total = defaultdict(int)
    for pred, label in zip(all_preds, all_labels):
        class_total[label] += 1
        if pred == label:
            class_correct[label] += 1
    
    class_accuracy = {
        cls: class_correct[cls] / class_total[cls] 
        for cls in sorted(class_total.keys())
    }
    
    return {
        'accuracy': accuracy,
        'class_accuracy': class_accuracy,
        'total_samples': total
    }


# ==================== 模型加载 ====================

def load_sparse_resnet(checkpoint_path: str, num_classes: int = 3, device='cpu'):
    """加载训练好的 SparseLifeResNet50"""
    model = SparseLifeResNet50(num_classes=num_classes)
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    return model.to(device)


def load_mobilenet(checkpoint_path: str, num_classes: int = 3, device='cpu'):
    """加载训练好的 MobileNetV3-Small"""
    model = models.mobilenet_v3_small(weights=None)
    in_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(in_features, num_classes)
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    return model.to(device)


# ==================== 对比分析 ====================

def analyze_model(model, name: str, loader, device) -> Dict:
    """分析单个模型的各项指标"""
    print(f"\n{'='*60}")
    print(f"分析模型: {name}")
    print('='*60)
    
    # 参数量
    params = count_parameters(model)
    print(f"参数量: {params['total']:,} ({params['total']/1e6:.2f}M)")
    
    # 模型大小
    model_size = get_model_size_mb(model)
    print(f"模型大小: {model_size:.2f} MB")
    
    # 连接数（稀疏模型）
    connections = count_connections(model)
    print(f"连接数: {connections:,}")
    
    # 推理时间
    print("测量推理时间...")
    inference = measure_inference_time(model, device)
    print(f"推理时间: {inference['avg_inference_time_ms']:.2f} ms")
    print(f"FPS: {inference['fps']:.1f}")
    
    # 准确率
    print("评估准确率...")
    eval_result = evaluate_model(model, loader, device)
    print(f"准确率: {eval_result['accuracy']*100:.2f}%")
    print(f"各类准确率: {eval_result['class_accuracy']}")
    
    return {
        'name': name,
        'params': params['total'],
        'model_size_mb': model_size,
        'connections': connections,
        'inference_time_ms': inference['avg_inference_time_ms'],
        'fps': inference['fps'],
        'accuracy': eval_result['accuracy'],
        'class_accuracy': eval_result['class_accuracy']
    }


def generate_comparison_report(sparse_result: Dict, mobilenet_result: Dict, save_path: Path):
    """生成对比报告"""
    
    report = []
    report.append("=" * 80)
    report.append("物理剪枝 ResNet vs 轻量化模型 对比报告")
    report.append(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report.append("=" * 80)
    report.append("")
    
    # 模型信息表
    report.append("## 模型对比")
    report.append("")
    report.append("| 指标 | 物理剪枝ResNet-50 | MobileNetV3-Small | 差异 |")
    report.append("|------|-------------------|-------------------|------|")
    
    # 准确率
    acc_diff = sparse_result['accuracy'] - mobilenet_result['accuracy']
    acc_sign = "+" if acc_diff > 0 else ""
    report.append(f"| 准确率 | {sparse_result['accuracy']*100:.2f}% | "
                  f"{mobilenet_result['accuracy']*100:.2f}% | "
                  f"{acc_sign}{acc_diff*100:.2f}% |")
    
    # 参数量
    param_ratio = sparse_result['params'] / mobilenet_result['params']
    report.append(f"| 参数量 | {sparse_result['params']:,} | "
                  f"{mobilenet_result['params']:,} | "
                  f"{param_ratio:.2f}x |")
    
    # 模型大小
    size_ratio = sparse_result['model_size_mb'] / mobilenet_result['model_size_mb']
    report.append(f"| 模型大小 | {sparse_result['model_size_mb']:.2f} MB | "
                  f"{mobilenet_result['model_size_mb']:.2f} MB | "
                  f"{size_ratio:.2f}x |")
    
    # 推理时间
    time_ratio = sparse_result['inference_time_ms'] / mobilenet_result['inference_time_ms']
    report.append(f"| 推理时间 | {sparse_result['inference_time_ms']:.2f} ms | "
                  f"{mobilenet_result['inference_time_ms']:.2f} ms | "
                  f"{time_ratio:.2f}x |")
    
    # FPS
    fps_ratio = sparse_result['fps'] / mobilenet_result['fps']
    report.append(f"| FPS | {sparse_result['fps']:.1f} | "
                  f"{mobilenet_result['fps']:.1f} | "
                  f"{fps_ratio:.2f}x |")
    
    report.append("")
    
    # 分析结论
    report.append("## 分析结论")
    report.append("")
    
    # 准确率分析
    if acc_diff > 0.02:
        report.append(f"### ✅ 准确率优势")
        report.append(f"物理剪枝ResNet-50准确率高出 {acc_diff*100:.2f}%，")
        report.append(f"验证了大模型剪枝后在特定任务上的性能优势。")
    elif acc_diff > 0:
        report.append(f"### ➕ 准确率略有优势")
        report.append(f"物理剪枝ResNet-50准确率略高 {acc_diff*100:.2f}%。")
    else:
        report.append(f"### ⚠️ 准确率对比")
        report.append(f"MobileNetV3-Small准确率高出 {-acc_diff*100:.2f}%，")
        report.append(f"可能需要进一步优化剪枝策略或训练参数。")
    
    report.append("")
    
    # 效率分析
    report.append("### 效率分析")
    if sparse_result['params'] < mobilenet_result['params'] * 3:
        report.append(f"- 物理剪枝后参数量为MobileNet的{param_ratio:.2f}倍")
        report.append(f"- 相比原始ResNet-50 (~23.5M)，实现了显著压缩")
    
    report.append("")
    
    # 理论优势总结
    report.append("## 物理剪枝的理论优势")
    report.append("")
    report.append("| 优势维度 | 物理剪枝大模型 | 原生轻量化模型 |")
    report.append("|----------|---------------|---------------|")
    report.append("| 冗余识别 | ✅ 任务自适应删除无效参数 | ❌ 通用设计，可能存在任务无关参数 |")
    report.append("| 表达能力 | ✅ 从大解空间中选拔最优结构 | ❌ 预设固定结构，缺乏自适应 |")
    report.append("| 迁移学习 | ✅ ImageNet预训练资源丰富 | ⚠️ 预训练效果相对较弱 |")
    report.append("| 方法通用性 | ✅ 可应用于任何模型 | ❌ 仅是一种特定网络设计 |")
    report.append("")
    
    report.append("## 结论")
    report.append("")
    if acc_diff > 0:
        report.append("物理剪枝方法在肺炎CT识别任务上展现了优势：")
        report.append(f"- 准确率高出 {acc_diff*100:.2f}%")
        report.append("- 验证了「大模型剪枝优于小模型直接训练」的假设")
        report.append("- 物理剪枝实现了任务自适应的结构优化")
    else:
        report.append("实验结果需要进一步分析：")
        report.append("- 可能需要更长的训练周期或更优的超参数")
        report.append("- 可以尝试不同的剪枝策略或比率")
    
    report.append("")
    report.append("=" * 80)
    
    # 保存报告
    report_text = "\n".join(report)
    
    with open(save_path / 'comparison_report.txt', 'w', encoding='utf-8') as f:
        f.write(report_text)
    
    with open(save_path / 'comparison_report.md', 'w', encoding='utf-8') as f:
        f.write(report_text.replace("=" * 80, "---"))
    
    # 保存JSON数据
    comparison_data = {
        'sparse_resnet': sparse_result,
        'mobilenet': mobilenet_result,
        'comparison': {
            'accuracy_diff': acc_diff,
            'param_ratio': param_ratio,
            'size_ratio': size_ratio,
            'time_ratio': time_ratio,
            'fps_ratio': fps_ratio
        },
        'timestamp': datetime.now().isoformat()
    }
    with open(save_path / 'comparison_data.json', 'w') as f:
        json.dump(comparison_data, f, indent=2)
    
    print("\n" + report_text)
    print(f"\n报告已保存到: {save_path}")
    
    return comparison_data


# ==================== 主函数 ====================

def find_latest_experiment(base_dir: Path, prefix: str) -> Optional[Path]:
    """查找最新的实验目录"""
    if not base_dir.exists():
        return None
    
    candidates = []
    for d in base_dir.iterdir():
        if d.is_dir() and d.name.startswith(prefix):
            candidates.append(d)
    
    if not candidates:
        # 递归搜索
        for d in base_dir.iterdir():
            if d.is_dir():
                for dd in d.iterdir():
                    if dd.is_dir() and dd.name.startswith(prefix):
                        candidates.append(dd)
    
    if candidates:
        return max(candidates, key=lambda x: x.stat().st_mtime)
    return None


def main():
    parser = argparse.ArgumentParser(description='物理剪枝 vs 轻量化模型对比实验')
    parser.add_argument('--run-all', action='store_true', help='运行完整对比实验')
    parser.add_argument('--report-only', action='store_true', help='仅生成对比报告')
    parser.add_argument('--sparse-exp', type=str, default=None, help='SparseLifeResNet实验目录')
    parser.add_argument('--mobilenet-exp', type=str, default=None, help='MobileNet实验目录')
    parser.add_argument('--sparse-checkpoint', type=str, default=None, help='SparseLifeResNet权重文件')
    parser.add_argument('--mobilenet-checkpoint', type=str, default=None, help='MobileNet权重文件')
    parser.add_argument('--num-classes', type=int, default=3, help='分类数')
    parser.add_argument('--batch-size', type=int, default=32, help='批大小')
    parser.add_argument('--save-dir', type=str, default='experiments/comparison', help='保存目录')
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    project_root = Path(SRC_DIR).parent
    
    # 加载数据
    print("\n加载测试数据...")
    _, test_loader = get_loaders(mode='lnn', batch_size=args.batch_size)
    if test_loader is None:
        print("数据加载失败！")
        return
    
    # 查找或指定模型
    sparse_checkpoint = None
    mobilenet_checkpoint = None
    
    # SparseLifeResNet
    if args.sparse_checkpoint:
        sparse_checkpoint = Path(args.sparse_checkpoint)
    elif args.sparse_exp:
        sparse_exp = Path(args.sparse_exp)
        sparse_checkpoint = sparse_exp / 'best.pth'
    else:
        # 自动查找
        sparse_exp = find_latest_experiment(project_root / 'experiments', 'sparse')
        if sparse_exp:
            sparse_checkpoint = sparse_exp / 'best.pth'
    
    # MobileNet
    if args.mobilenet_checkpoint:
        mobilenet_checkpoint = Path(args.mobilenet_checkpoint)
    elif args.mobilenet_exp:
        mobilenet_exp = Path(args.mobilenet_exp)
        mobilenet_checkpoint = mobilenet_exp / 'best.pth'
    else:
        # 自动查找
        mobilenet_exp = find_latest_experiment(project_root / 'experiments' / 'mobilenet', 'MobileNetV3')
        if mobilenet_exp:
            mobilenet_checkpoint = mobilenet_exp / 'best.pth'
    
    # 检查模型是否存在
    if sparse_checkpoint is None or not sparse_checkpoint.exists():
        print(f"\n⚠️ 未找到 SparseLifeResNet 权重文件")
        print("请先运行: python train_sparse_life_resnet.py --epochs 50")
        if not args.run_all:
            return
    
    if mobilenet_checkpoint is None or not mobilenet_checkpoint.exists():
        print(f"\n⚠️ 未找到 MobileNetV3-Small 权重文件")
        print("请先运行: python train_mobilenet.py --epochs 50")
        if not args.run_all:
            return
    
    # 如果需要运行完整实验
    if args.run_all:
        print("\n运行完整对比实验...")
        
        # 训练 SparseLifeResNet（如果不存在）
        if sparse_checkpoint is None or not sparse_checkpoint.exists():
            print("\n训练 SparseLifeResNet50...")
            os.system(f"python {SRC_DIR}/train_sparse_life_resnet.py --epochs 50")
            sparse_exp = find_latest_experiment(project_root / 'experiments', 'sparse')
            if sparse_exp:
                sparse_checkpoint = sparse_exp / 'best.pth'
        
        # 训练 MobileNet（如果不存在）
        if mobilenet_checkpoint is None or not mobilenet_checkpoint.exists():
            print("\n训练 MobileNetV3-Small...")
            os.system(f"python {SRC_DIR}/train_mobilenet.py --epochs 50")
            mobilenet_exp = find_latest_experiment(project_root / 'experiments' / 'mobilenet', 'MobileNetV3')
            if mobilenet_exp:
                mobilenet_checkpoint = mobilenet_exp / 'best.pth'
    
    # 再次检查
    if sparse_checkpoint is None or not sparse_checkpoint.exists():
        print(f"错误：找不到 SparseLifeResNet 权重文件")
        return
    if mobilenet_checkpoint is None or not mobilenet_checkpoint.exists():
        print(f"错误：找不到 MobileNetV3-Small 权重文件")
        return
    
    print(f"\nSparseLifeResNet 权重: {sparse_checkpoint}")
    print(f"MobileNetV3-Small 权重: {mobilenet_checkpoint}")
    
    # 创建保存目录
    save_dir = project_root / args.save_dir / f"comparison_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # 加载模型
    print("\n加载模型...")
    sparse_model = load_sparse_resnet(str(sparse_checkpoint), args.num_classes, device)
    mobilenet_model = load_mobilenet(str(mobilenet_checkpoint), args.num_classes, device)
    
    # 分析模型
    sparse_result = analyze_model(sparse_model, "物理剪枝ResNet-50 (SparseLife)", test_loader, device)
    mobilenet_result = analyze_model(mobilenet_model, "MobileNetV3-Small", test_loader, device)
    
    # 生成对比报告
    generate_comparison_report(sparse_result, mobilenet_result, save_dir)
    
    print("\n对比实验完成！")


if __name__ == '__main__':
    main()

