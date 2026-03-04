# -*- coding: utf-8 -*-
"""
ImageNet 子集下载与验证脚本
===========================

用于验证 LNN 压缩后的模型是否保留预训练知识。

方案说明：
1. ImageNette: Fast.ai 提供的 10 类 ImageNet 子集（推荐）
2. Tiny ImageNet: 200 类，每类 500 张，64x64 分辨率
3. 自定义采样: 从 ImageNet 验证集中采样

用法:
    # 下载 ImageNette（推荐，最简单）
    python download_imagenet_subset.py --dataset imagenette
    
    # 下载 Tiny ImageNet
    python download_imagenet_subset.py --dataset tiny-imagenet
    
    # 验证模型在 ImageNette 上的准确率
    python download_imagenet_subset.py --evaluate --model-path experiments/sparse_xxx/best.pth

创建日期: 2026-01-15
"""

import os
import sys
import argparse
import tarfile
import zipfile
import shutil
from pathlib import Path
from urllib.request import urlretrieve

if sys.platform == 'win32' and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms, datasets, models

# 添加路径
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)


# ==================== 下载工具 ====================

class DownloadProgressBar(tqdm):
    """下载进度条"""
    def update_to(self, b=1, bsize=1, tsize=None):
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)


def download_url(url, output_path):
    """下载文件并显示进度"""
    print(f"下载: {url}")
    with DownloadProgressBar(unit='B', unit_scale=True, miniters=1, desc=output_path.name) as t:
        urlretrieve(url, filename=output_path, reporthook=t.update_to)
    print(f"完成: {output_path}")


# ==================== ImageNette ====================

IMAGENETTE_URLS = {
    'full': 'https://s3.amazonaws.com/fast-ai-imageclas/imagenette2.tgz',      # ~1.5GB, 224px
    '320': 'https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz',   # ~340MB
    '160': 'https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz',   # ~100MB
}

# ImageNette 类别映射到 ImageNet 类别 ID
IMAGENETTE_CLASSES = {
    'n01440764': 0,    # tench
    'n02102040': 217,  # English springer
    'n02979186': 482,  # cassette player
    'n03000684': 491,  # chain saw
    'n03028079': 497,  # church
    'n03394916': 566,  # French horn
    'n03417042': 569,  # garbage truck
    'n03425413': 571,  # gas pump
    'n03445777': 574,  # golf ball
    'n03888257': 701,  # parachute
}

# ImageNette 类别名称
IMAGENETTE_CLASS_NAMES = [
    'tench', 'English springer', 'cassette player', 'chain saw', 'church',
    'French horn', 'garbage truck', 'gas pump', 'golf ball', 'parachute'
]


def download_imagenette(data_dir: Path, size: str = '320'):
    """下载 ImageNette 数据集"""
    url = IMAGENETTE_URLS.get(size, IMAGENETTE_URLS['320'])
    
    # 创建目录
    data_dir.mkdir(parents=True, exist_ok=True)
    
    # 下载
    archive_name = f"imagenette2-{size}.tgz" if size != 'full' else "imagenette2.tgz"
    archive_path = data_dir / archive_name
    
    if not archive_path.exists():
        download_url(url, archive_path)
    else:
        print(f"文件已存在: {archive_path}")
    
    # 解压
    extract_dir = data_dir / f"imagenette2-{size}" if size != 'full' else data_dir / "imagenette2"
    if not extract_dir.exists():
        print(f"解压到: {extract_dir}")
        with tarfile.open(archive_path, 'r:gz') as tar:
            tar.extractall(data_dir)
        print("解压完成")
    else:
        print(f"目录已存在: {extract_dir}")
    
    return extract_dir


# ==================== Tiny ImageNet ====================

TINY_IMAGENET_URL = 'http://cs231n.stanford.edu/tiny-imagenet-200.zip'


def download_tiny_imagenet(data_dir: Path):
    """下载 Tiny ImageNet 数据集"""
    data_dir.mkdir(parents=True, exist_ok=True)
    
    archive_path = data_dir / "tiny-imagenet-200.zip"
    extract_dir = data_dir / "tiny-imagenet-200"
    
    if not archive_path.exists():
        download_url(TINY_IMAGENET_URL, archive_path)
    else:
        print(f"文件已存在: {archive_path}")
    
    if not extract_dir.exists():
        print(f"解压到: {extract_dir}")
        with zipfile.ZipFile(archive_path, 'r') as zip_ref:
            zip_ref.extractall(data_dir)
        print("解压完成")
    else:
        print(f"目录已存在: {extract_dir}")
    
    return extract_dir


# ==================== ImageWoof (10个狗类，更难) ====================

IMAGEWOOF_URLS = {
    'full': 'https://s3.amazonaws.com/fast-ai-imageclas/imagewoof2.tgz',
    '320': 'https://s3.amazonaws.com/fast-ai-imageclas/imagewoof2-320.tgz',
    '160': 'https://s3.amazonaws.com/fast-ai-imageclas/imagewoof2-160.tgz',
}


def download_imagewoof(data_dir: Path, size: str = '320'):
    """下载 ImageWoof 数据集（10个狗类，更难）"""
    url = IMAGEWOOF_URLS.get(size, IMAGEWOOF_URLS['320'])
    data_dir.mkdir(parents=True, exist_ok=True)
    
    archive_name = f"imagewoof2-{size}.tgz" if size != 'full' else "imagewoof2.tgz"
    archive_path = data_dir / archive_name
    
    if not archive_path.exists():
        download_url(url, archive_path)
    else:
        print(f"文件已存在: {archive_path}")
    
    extract_dir = data_dir / f"imagewoof2-{size}" if size != 'full' else data_dir / "imagewoof2"
    if not extract_dir.exists():
        print(f"解压到: {extract_dir}")
        with tarfile.open(archive_path, 'r:gz') as tar:
            tar.extractall(data_dir)
        print("解压完成")
    else:
        print(f"目录已存在: {extract_dir}")
    
    return extract_dir


# ==================== 数据加载 ====================

def get_imagenette_loaders(data_dir: Path, batch_size: int = 32, num_workers: int = 4):
    """获取 ImageNette 数据加载器"""
    # 数据增强
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    train_dir = data_dir / 'train'
    val_dir = data_dir / 'val'
    
    train_dataset = datasets.ImageFolder(train_dir, transform=train_transform)
    val_dataset = datasets.ImageFolder(val_dir, transform=val_transform)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, 
                              num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=True)
    
    print(f"训练集: {len(train_dataset)} 张图片")
    print(f"验证集: {len(val_dataset)} 张图片")
    print(f"类别数: {len(train_dataset.classes)}")
    
    return train_loader, val_loader, train_dataset.classes


# ==================== 模型评估 ====================

@torch.no_grad()
def evaluate_on_imagenette(model, val_loader, device, class_to_imagenet_idx=None):
    """
    在 ImageNette 上评估模型
    
    Args:
        model: 要评估的模型（需要是 1000 类的 ImageNet 预训练模型）
        val_loader: ImageNette 验证集
        device: 设备
        class_to_imagenet_idx: ImageNette 类别到 ImageNet 类别 ID 的映射
    """
    model.eval()
    
    # 如果没有提供映射，使用默认的 ImageNette 映射
    if class_to_imagenet_idx is None:
        class_to_imagenet_idx = list(IMAGENETTE_CLASSES.values())
    
    correct = 0
    total = 0
    
    for images, labels in tqdm(val_loader, desc='Evaluating'):
        images = images.to(device)
        labels = labels.to(device)
        
        outputs = model(images)
        
        # 只取 ImageNette 对应的类别输出
        imagenette_outputs = outputs[:, class_to_imagenet_idx]
        
        _, predicted = imagenette_outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
    
    accuracy = correct / total
    return accuracy


def evaluate_pretrained_knowledge(model_path: str, data_dir: Path, device, num_classes: int = 3):
    """
    评估压缩后的模型是否保留了预训练知识
    
    思路：
    1. 加载压缩后的模型（肺炎分类，3类）
    2. 替换最后的分类层为 1000 类或 10 类
    3. 在 ImageNette 上评估（不训练，直接测试）
    
    如果压缩后的特征提取器仍然有效，则在 ImageNette 上应该有较好的表现。
    """
    from models.lnn import SparseLifeResNet50
    
    print(f"\n加载模型: {model_path}")
    
    # 加载压缩后的模型
    model = SparseLifeResNet50(num_classes=num_classes)
    checkpoint = torch.load(model_path, map_location=device)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    # 获取特征维度
    fc_in_features = model.fc.in_features if hasattr(model.fc, 'in_features') else model.fc.weight.shape[1]
    print(f"FC 层输入维度: {fc_in_features}")
    
    # 方案1：替换分类头为 10 类（ImageNette）
    model.fc = nn.Linear(fc_in_features, 10)
    model = model.to(device)
    
    # 加载数据
    _, val_loader, classes = get_imagenette_loaders(data_dir, batch_size=32, num_workers=0)
    
    print("\n评估压缩模型在 ImageNette 上的表现（未微调）...")
    print("如果特征提取器保留了预训练知识，应该有一定的准确率。")
    
    # 直接评估（不训练）
    model.eval()
    correct = 0
    total = 0
    
    # 创建类别映射：ImageNette 文件夹名 -> ImageNet ID
    folder_to_idx = {folder: i for i, folder in enumerate(classes)}
    
    for images, labels in tqdm(val_loader, desc='Testing'):
        images = images.to(device)
        labels = labels.to(device)
        
        with torch.no_grad():
            outputs = model(images)
            _, predicted = outputs.max(1)
        
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
    
    accuracy = correct / total
    
    print(f"\n未微调准确率: {accuracy*100:.2f}%")
    print(f"（随机猜测应为 10%，高于此说明保留了部分预训练知识）")
    
    # 方案2：简单微调后评估
    print("\n进行少量微调 (5 epochs)...")
    train_loader, val_loader, _ = get_imagenette_loaders(data_dir, batch_size=32, num_workers=0)
    
    # 冻结特征提取器，只训练分类头
    for param in model.parameters():
        param.requires_grad = False
    for param in model.fc.parameters():
        param.requires_grad = True
    
    optimizer = torch.optim.Adam(model.fc.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    
    for epoch in range(5):
        model.train()
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
        
        # 验证
        model.eval()
        correct = 0
        total = 0
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            with torch.no_grad():
                outputs = model(images)
                _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
        
        acc = correct / total
        print(f"  Epoch {epoch+1}/5: {acc*100:.2f}%")
    
    print(f"\n微调后准确率: {acc*100:.2f}%")
    print("（较高的微调准确率说明特征提取器仍然有效）")
    
    return {
        'unfinetuned_accuracy': accuracy,
        'finetuned_accuracy': acc,
        'model_path': model_path,
    }


# ==================== 主函数 ====================

def main():
    parser = argparse.ArgumentParser(description='ImageNet 子集下载与验证')
    parser.add_argument('--dataset', type=str, default='imagenette',
                        choices=['imagenette', 'imagewoof', 'tiny-imagenet'],
                        help='要下载的数据集')
    parser.add_argument('--size', type=str, default='320',
                        choices=['full', '320', '160'],
                        help='图片尺寸（仅 imagenette/imagewoof）')
    parser.add_argument('--data-dir', type=str, default='data',
                        help='数据保存目录（默认为 data/）')
    parser.add_argument('--evaluate', action='store_true',
                        help='评估模型在子集上的表现')
    parser.add_argument('--model-path', type=str, default=None,
                        help='要评估的模型路径')
    parser.add_argument('--num-classes', type=int, default=3,
                        help='原始模型的类别数')
    args = parser.parse_args()
    
    project_root = Path(SRC_DIR).parent
    data_dir = project_root / args.data_dir
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 下载数据集
    print(f"\n下载 {args.dataset} 数据集...")
    
    if args.dataset == 'imagenette':
        extract_dir = download_imagenette(data_dir, args.size)
    elif args.dataset == 'imagewoof':
        extract_dir = download_imagewoof(data_dir, args.size)
    elif args.dataset == 'tiny-imagenet':
        extract_dir = download_tiny_imagenet(data_dir)
    
    print(f"\n数据集位置: {extract_dir}")
    
    # 如果需要评估
    if args.evaluate and args.model_path:
        print("\n" + "=" * 60)
        print("评估压缩模型的预训练知识保留情况")
        print("=" * 60)
        
        result = evaluate_pretrained_knowledge(
            args.model_path, 
            extract_dir, 
            device,
            num_classes=args.num_classes
        )
        
        print("\n" + "=" * 60)
        print("评估结果总结")
        print("=" * 60)
        print(f"模型路径: {result['model_path']}")
        print(f"未微调准确率: {result['unfinetuned_accuracy']*100:.2f}%")
        print(f"微调后准确率: {result['finetuned_accuracy']*100:.2f}%")
        
        if result['finetuned_accuracy'] > 0.7:
            print("\n✅ 结论：压缩后的特征提取器仍保留了较好的预训练知识")
        elif result['finetuned_accuracy'] > 0.5:
            print("\n⚠️ 结论：压缩后的特征提取器保留了部分预训练知识")
        else:
            print("\n❌ 结论：压缩后的特征提取器可能丢失了大量预训练知识")
    
    print("\n完成！")


if __name__ == '__main__':
    main()

