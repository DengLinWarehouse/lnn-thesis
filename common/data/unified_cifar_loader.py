"""
统一的CIFAR数据加载器 - 消除life_NN和classic_NN的重复代码
参考文档：生命神经网络技术文档2.0.md 第4.1节 - 技术对比分析

功能：
1. 统一的CIFAR-100数据加载和预处理
2. 支持多种数据增强策略
3. 灵活的批次大小和工作进程配置
4. 完整的数据统计和验证功能

作者：Aether Code
创建日期：2025年9月12日
"""

import torch
import torch.utils.data as data
import torchvision
import torchvision.transforms as transforms
from typing import Tuple, Dict, Any, Optional, List
import numpy as np
import logging
import os

class UnifiedCifarLoader:
    """
    统一的CIFAR数据加载器
    
    核心功能：
    - 支持CIFAR-10和CIFAR-100数据集
    - 灵活的数据增强配置
    - 统一的预处理流程
    - 完整的数据统计和验证
    
    输入参数：
    - dataset_name (str): 数据集名称，'CIFAR-10'或'CIFAR-100'
    - data_root (str): 数据根目录
    - batch_size (int): 批次大小，默认256
    - num_workers (int): 工作进程数，默认4
    - augmentation_config (dict): 数据增强配置
    - download (bool): 是否下载数据集，默认True
    
    输出结果：
    - 训练和验证数据加载器
    - 数据集统计信息
    - 类别信息和标签映射
    
    异常情况：
    - 数据集不存在时：自动下载或提供错误信息
    - 内存不足时：建议减少批次大小或工作进程数
    - 数据损坏时：提供重新下载建议
    """
    
    # CIFAR数据集信息
    DATASET_INFO = {
        'CIFAR-10': {
            'num_classes': 10,
            'class_names': [
                'airplane', 'automobile', 'bird', 'cat', 'deer',
                'dog', 'frog', 'horse', 'ship', 'truck'
            ]
        },
        'CIFAR-100': {
            'num_classes': 100,
            'class_names': None  # CIFAR-100有100个类，这里不列举
        }
    }
    
    def __init__(self,
                 dataset_name: str = 'CIFAR-100',
                 data_root: str = 'dataset',
                 batch_size: int = 256,
                 num_workers: int = 4,
                 augmentation_config: Optional[Dict] = None,
                 download: bool = True):
        
        self.dataset_name = dataset_name
        self.data_root = data_root
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.download = download
        
        # 验证数据集名称
        if dataset_name not in self.DATASET_INFO:
            raise ValueError(f"不支持的数据集: {dataset_name}. 支持的数据集: {list(self.DATASET_INFO.keys())}")
            
        self.dataset_info = self.DATASET_INFO[dataset_name]
        
        # 数据增强配置
        self.augmentation_config = augmentation_config or self._get_default_augmentation_config()
        
        # 数据变换
        self.train_transform = self._build_train_transform()
        self.val_transform = self._build_val_transform()
        
        # 数据集路径
        self.dataset_path = os.path.join(data_root, dataset_name.replace('-', ''))
        
        self.logger = logging.getLogger(__name__)
        
    def _get_default_augmentation_config(self) -> Dict:
        """获取默认的数据增强配置"""
        return {
            'horizontal_flip': {'enabled': True, 'p': 0.5},
            'random_crop': {'enabled': True, 'size': 32, 'padding': 4},
            'cutout': {'enabled': True, 'n_holes': 1, 'length': 16},
            'random_erasing': {
                'enabled': True, 
                'p': 0.5, 
                'scale': [0.02, 0.33], 
                'ratio': [0.3, 3.3]
            },
            'color_jitter': {
                'enabled': True,
                'brightness': 0.4,
                'contrast': 0.4,
                'saturation': 0.4,
                'hue': 0.1
            },
            'normalize': {
                'enabled': True,
                'mean': [0.5071, 0.4867, 0.4408],  # CIFAR-100默认值
                'std': [0.2675, 0.2565, 0.2761]
            }
        }
    
    def _build_train_transform(self) -> transforms.Compose:
        """构建训练数据变换"""
        transform_list = []
        
        # 随机水平翻转
        if self.augmentation_config['horizontal_flip']['enabled']:
            transform_list.append(
                transforms.RandomHorizontalFlip(
                    p=self.augmentation_config['horizontal_flip']['p']
                )
            )
        
        # 随机裁剪
        if self.augmentation_config['random_crop']['enabled']:
            crop_config = self.augmentation_config['random_crop']
            transform_list.append(
                transforms.RandomCrop(
                    crop_config['size'], 
                    padding=crop_config['padding']
                )
            )
        
        # 颜色抖动
        if self.augmentation_config['color_jitter']['enabled']:
            jitter_config = self.augmentation_config['color_jitter']
            transform_list.append(
                transforms.ColorJitter(
                    brightness=jitter_config['brightness'],
                    contrast=jitter_config['contrast'],
                    saturation=jitter_config['saturation'],
                    hue=jitter_config['hue']
                )
            )
        
        # 转换为张量
        transform_list.append(transforms.ToTensor())
        
        # 标准化
        if self.augmentation_config['normalize']['enabled']:
            norm_config = self.augmentation_config['normalize']
            transform_list.append(
                transforms.Normalize(
                    mean=norm_config['mean'],
                    std=norm_config['std']
                )
            )
        
        # 随机擦除
        if self.augmentation_config['random_erasing']['enabled']:
            erase_config = self.augmentation_config['random_erasing']
            transform_list.append(
                transforms.RandomErasing(
                    p=erase_config['p'],
                    scale=erase_config['scale'],
                    ratio=erase_config['ratio']
                )
            )
        
        return transforms.Compose(transform_list)
    
    def _build_val_transform(self) -> transforms.Compose:
        """构建验证数据变换"""
        transform_list = [transforms.ToTensor()]
        
        # 标准化
        if self.augmentation_config['normalize']['enabled']:
            norm_config = self.augmentation_config['normalize']
            transform_list.append(
                transforms.Normalize(
                    mean=norm_config['mean'],
                    std=norm_config['std']
                )
            )
        
        return transforms.Compose(transform_list)
    
    def create_loaders(self) -> Tuple[data.DataLoader, data.DataLoader]:
        """
        创建训练和验证数据加载器
        
        返回：
        - (train_loader, val_loader): 训练和验证数据加载器
        """
        try:
            # 创建数据集
            if self.dataset_name == 'CIFAR-10':
                train_dataset = torchvision.datasets.CIFAR10(
                    root=self.dataset_path,
                    train=True,
                    download=self.download,
                    transform=self.train_transform
                )
                val_dataset = torchvision.datasets.CIFAR10(
                    root=self.dataset_path,
                    train=False,
                    download=self.download,
                    transform=self.val_transform
                )
            else:  # CIFAR-100
                train_dataset = torchvision.datasets.CIFAR100(
                    root=self.dataset_path,
                    train=True,
                    download=self.download,
                    transform=self.train_transform
                )
                val_dataset = torchvision.datasets.CIFAR100(
                    root=self.dataset_path,
                    train=False,
                    download=self.download,
                    transform=self.val_transform
                )
            
            # 创建数据加载器
            train_loader = data.DataLoader(
                train_dataset,
                batch_size=self.batch_size,
                shuffle=True,
                num_workers=self.num_workers,
                pin_memory=torch.cuda.is_available(),
                drop_last=True
            )
            
            val_loader = data.DataLoader(
                val_dataset,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=self.num_workers,
                pin_memory=torch.cuda.is_available(),
                drop_last=False
            )
            
            self.logger.info(f"成功创建{self.dataset_name}数据加载器")
            self.logger.info(f"训练集大小: {len(train_dataset)}, 验证集大小: {len(val_dataset)}")
            self.logger.info(f"批次大小: {self.batch_size}, 工作进程数: {self.num_workers}")
            
            return train_loader, val_loader
            
        except Exception as e:
            self.logger.error(f"创建数据加载器失败: {e}")
            raise
    
    def get_dataset_stats(self) -> Dict:
        """
        获取数据集统计信息
        
        返回：
        - 数据集统计信息字典
        """
        stats = {
            'dataset_name': self.dataset_name,
            'num_classes': self.dataset_info['num_classes'],
            'class_names': self.dataset_info['class_names'],
            'image_size': (32, 32),
            'channels': 3,
            'train_samples': 50000,
            'val_samples': 10000,
            'batch_size': self.batch_size,
            'num_workers': self.num_workers,
            'augmentation_config': self.augmentation_config
        }
        
        return stats
    
    def validate_data(self, num_samples: int = 10) -> Dict:
        """
        验证数据加载器的正确性
        
        参数：
        - num_samples: 验证的样本数量
        
        返回：
        - 验证结果字典
        """
        try:
            train_loader, val_loader = self.create_loaders()
            
            # 获取一个批次的数据
            train_batch = next(iter(train_loader))
            val_batch = next(iter(val_loader))
            
            train_images, train_labels = train_batch
            val_images, val_labels = val_batch
            
            validation_results = {
                'data_loading_success': True,
                'train_batch_shape': train_images.shape,
                'train_labels_shape': train_labels.shape,
                'val_batch_shape': val_images.shape,
                'val_labels_shape': val_labels.shape,
                'image_value_range': {
                    'min': train_images.min().item(),
                    'max': train_images.max().item(),
                    'mean': train_images.mean().item(),
                    'std': train_images.std().item()
                },
                'label_range': {
                    'min': train_labels.min().item(),
                    'max': train_labels.max().item(),
                    'unique_labels': len(torch.unique(train_labels))
                },
                'data_types': {
                    'images': str(train_images.dtype),
                    'labels': str(train_labels.dtype)
                }
            }
            
            # 验证数据范围
            expected_classes = self.dataset_info['num_classes']
            if validation_results['label_range']['max'] >= expected_classes:
                validation_results['label_validation_error'] = f"标签超出预期范围 [0, {expected_classes-1}]"
            
            self.logger.info("数据验证完成")
            return validation_results
            
        except Exception as e:
            self.logger.error(f"数据验证失败: {e}")
            return {
                'data_loading_success': False,
                'error_message': str(e)
            }
    
    def compute_dataset_statistics(self) -> Dict:
        """
        计算数据集的详细统计信息
        
        返回：
        - 详细的数据集统计信息
        """
        try:
            train_loader, _ = self.create_loaders()
            
            # 计算均值和标准差
            mean = torch.zeros(3)
            std = torch.zeros(3)
            total_samples = 0
            
            for images, _ in train_loader:
                batch_samples = images.size(0)
                images = images.view(batch_samples, images.size(1), -1)
                mean += images.mean(2).sum(0)
                std += images.std(2).sum(0)
                total_samples += batch_samples
            
            mean /= total_samples
            std /= total_samples
            
            # 计算类别分布
            class_counts = torch.zeros(self.dataset_info['num_classes'])
            for _, labels in train_loader:
                for label in labels:
                    class_counts[label] += 1
            
            statistics = {
                'computed_mean': mean.tolist(),
                'computed_std': std.tolist(),
                'configured_mean': self.augmentation_config['normalize']['mean'],
                'configured_std': self.augmentation_config['normalize']['std'],
                'class_distribution': class_counts.tolist(),
                'class_balance': {
                    'min_samples': class_counts.min().item(),
                    'max_samples': class_counts.max().item(),
                    'mean_samples': class_counts.mean().item(),
                    'std_samples': class_counts.std().item()
                },
                'total_samples': total_samples
            }
            
            return statistics
            
        except Exception as e:
            self.logger.error(f"计算数据集统计信息失败: {e}")
            return {'error': str(e)}


def create_cifar_loaders(config: Dict[str, Any]) -> Tuple[data.DataLoader, data.DataLoader]:
    """
    便捷函数：从配置创建CIFAR数据加载器
    
    参数：
    - config: 配置字典
    
    返回：
    - (train_loader, val_loader): 训练和验证数据加载器
    """
    # 提取配置参数
    dataset_config = config.get('dataset', {})
    train_config = config.get('train', {})
    
    # 创建数据加载器
    cifar_loader = UnifiedCifarLoader(
        dataset_name=dataset_config.get('name', 'CIFAR-100'),
        data_root=dataset_config.get('path', 'dataset'),
        batch_size=train_config.get('batch_size', 256),
        num_workers=train_config.get('num_workers', 4),
        augmentation_config=dataset_config.get('augmentation', None),
        download=dataset_config.get('download', True)
    )
    
    return cifar_loader.create_loaders()


def get_cifar_dataset_info(dataset_name: str = 'CIFAR-100') -> Dict:
    """
    获取CIFAR数据集信息
    
    参数：
    - dataset_name: 数据集名称
    
    返回：
    - 数据集信息字典
    """
    if dataset_name not in UnifiedCifarLoader.DATASET_INFO:
        raise ValueError(f"不支持的数据集: {dataset_name}")
        
    return UnifiedCifarLoader.DATASET_INFO[dataset_name].copy()
