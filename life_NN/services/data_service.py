# life_NN/services/data_service.py
"""
统一数据服务实现

整合所有数据加载和处理功能，提供统一的数据接口，支持：
1. 多种数据集的加载（CIFAR-100、信用卡欺诈、PTB等）
2. 数据预处理和增强
3. 数据加载器的创建和管理
4. 数据集的验证和分析
5. 自定义数据集的支持

作者: DengLinWarehouse
版本: 1.0 - 架构重构版
日期: 2025年9月22日
"""

from typing import Dict, Any, Tuple, Optional, List, Callable, Union
import logging
from pathlib import Path
import json
import os

import torch
from torch.utils.data import DataLoader, Dataset, random_split
import torchvision
import torchvision.transforms as transforms
import pandas as pd
import numpy as np

# 可选导入sklearn
try:
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False
    train_test_split = None
    StandardScaler = None

from life_NN.core.interfaces.data_interface import IDataService
from life_NN.core.base_classes.base_service import BaseService


class DatasetType:
    """
    数据集类型枚举类
    
    定义了支持的数据集类型，用于数据加载和处理。
    """
    # 图像数据集
    CIFAR10 = "cifar10"
    CIFAR100 = "cifar100"
    MNIST = "mnist"
    IMAGENET = "imagenet"
    
    # 表格数据集
    CREDIT_FRAUD = "creditcardfraud"
    CREDIT = "credit"
    TABULAR = "tabular"
    
    # 文本数据集
    PTB = "ptb"
    IMDB = "imdb"
    TEXT = "text"
    
    # 自定义数据集
    CUSTOM = "custom"


class DataProcessor:
    """
    数据处理器类
    
    负责数据的预处理、增强和转换。
    """
    
    def __init__(self):
        self.logger = logging.getLogger(self.__class__.__name__)
    
    def get_image_transforms(self, dataset_type: str, is_training: bool = True) -> transforms.Compose:
        """
        获取图像数据的变换
        
        Args:
            dataset_type: 数据集类型
            is_training: 是否为训练模式
            
        Returns:
            图像变换组合
        """
        if dataset_type in [DatasetType.CIFAR10, DatasetType.CIFAR100]:
            if is_training:
                return transforms.Compose([
                    transforms.RandomCrop(32, padding=4),
                    transforms.RandomHorizontalFlip(),
                    transforms.ToTensor(),
                    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
                ])
            else:
                return transforms.Compose([
                    transforms.ToTensor(),
                    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
                ])
        
        elif dataset_type == DatasetType.MNIST:
            return transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.1307,), (0.3081,))
            ])
        
        else:
            # 默认变换
            return transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
            ])
    
    def process_tabular_data(self, data: pd.DataFrame, target_column: str, 
                           test_size: float = 0.2) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        处理表格数据
        
        Args:
            data: 原始数据DataFrame
            target_column: 目标列名
            test_size: 测试集比例
            
        Returns:
            (X_train, X_test, y_train, y_test): 处理后的数据
        """
        # 分离特征和标签
        X = data.drop(columns=[target_column]).values
        y = data[target_column].values
        
        # 数据标准化
        scaler = StandardScaler()
        X = scaler.fit_transform(X)
        
        # 分割数据
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        
        return X_train, X_test, y_train, y_test
    
    def process_text_data(self, texts: List[str], vocab_size: int = 10000) -> Tuple[List[List[int]], Dict[str, int]]:
        """
        处理文本数据
        
        Args:
            texts: 文本列表
            vocab_size: 词汇表大小
            
        Returns:
            (tokenized_texts, vocab): 分词后的文本和词汇表
        """
        # 简单的分词和词汇表构建
        word_counts = {}
        for text in texts:
            words = text.lower().split()
            for word in words:
                word_counts[word] = word_counts.get(word, 0) + 1
        
        # 构建词汇表
        sorted_words = sorted(word_counts.items(), key=lambda x: x[1], reverse=True)
        vocab = {'<PAD>': 0, '<UNK>': 1}
        for i, (word, _) in enumerate(sorted_words[:vocab_size-2]):
            vocab[word] = i + 2
        
        # 文本转换为数字序列
        tokenized_texts = []
        for text in texts:
            words = text.lower().split()
            tokens = [vocab.get(word, vocab['<UNK>']) for word in words]
            tokenized_texts.append(tokens)
        
        return tokenized_texts, vocab


class CustomDataset(Dataset):
    """
    自定义数据集类
    
    用于处理各种格式的数据集。
    """
    
    def __init__(self, data: Union[np.ndarray, torch.Tensor], 
                 targets: Union[np.ndarray, torch.Tensor],
                 transform: Optional[Callable] = None):
        """
        初始化自定义数据集
        
        Args:
            data: 输入数据
            targets: 目标标签
            transform: 数据变换函数
        """
        self.data = torch.tensor(data, dtype=torch.float32) if isinstance(data, np.ndarray) else data
        self.targets = torch.tensor(targets, dtype=torch.long) if isinstance(targets, np.ndarray) else targets
        self.transform = transform
    
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        sample = self.data[idx]
        target = self.targets[idx]
        
        if self.transform:
            sample = self.transform(sample)
        
        return sample, target


class DatasetLoader:
    """
    数据集加载器类
    
    负责加载各种类型的数据集。
    """
    
    def __init__(self, data_root: str = "./dataset"):
        self.data_root = Path(data_root)
        self.logger = logging.getLogger(self.__class__.__name__)
        self.data_processor = DataProcessor()
    
    def load_cifar_dataset(self, dataset_type: str, download: bool = True) -> Tuple[Dataset, Dataset]:
        """
        加载CIFAR数据集
        
        Args:
            dataset_type: 数据集类型（cifar10或cifar100）
            download: 是否下载数据集
            
        Returns:
            (train_dataset, test_dataset): 训练和测试数据集
        """
        # 获取数据变换
        train_transform = self.data_processor.get_image_transforms(dataset_type, is_training=True)
        test_transform = self.data_processor.get_image_transforms(dataset_type, is_training=False)
        
        # 加载数据集
        if dataset_type == DatasetType.CIFAR10:
            train_dataset = torchvision.datasets.CIFAR10(
                root=self.data_root, train=True, download=download, transform=train_transform
            )
            test_dataset = torchvision.datasets.CIFAR10(
                root=self.data_root, train=False, download=download, transform=test_transform
            )
        elif dataset_type == DatasetType.CIFAR100:
            train_dataset = torchvision.datasets.CIFAR100(
                root=self.data_root, train=True, download=download, transform=train_transform
            )
            test_dataset = torchvision.datasets.CIFAR100(
                root=self.data_root, train=False, download=download, transform=test_transform
            )
        else:
            raise ValueError(f"不支持的CIFAR数据集类型: {dataset_type}")
        
        self.logger.info(f"✅ 成功加载{dataset_type.upper()}数据集")
        return train_dataset, test_dataset
    
    def load_credit_dataset(self) -> Tuple[Dataset, Dataset]:
        """
        加载信用卡欺诈检测数据集
        
        Returns:
            (train_dataset, test_dataset): 训练和测试数据集
        """
        # 数据文件路径
        data_path = self.data_root / "creditcardfraud" / "creditcardfraud.csv"
        
        if not data_path.exists():
            raise FileNotFoundError(f"信用卡数据集文件不存在: {data_path}")
        
        # 加载数据
        self.logger.info("📊 加载信用卡欺诈检测数据集...")
        data = pd.read_csv(data_path)
        
        # 处理数据
        X_train, X_test, y_train, y_test = self.data_processor.process_tabular_data(
            data, target_column='Class'
        )
        
        # 创建数据集
        train_dataset = CustomDataset(X_train, y_train)
        test_dataset = CustomDataset(X_test, y_test)
        
        self.logger.info(f"✅ 成功加载信用卡数据集 - 训练样本: {len(train_dataset)}, 测试样本: {len(test_dataset)}")
        return train_dataset, test_dataset
    
    def load_ptb_dataset(self) -> Tuple[Dataset, Dataset]:
        """
        加载PTB文本数据集
        
        Returns:
            (train_dataset, test_dataset): 训练和测试数据集
        """
        # 数据文件路径
        data_dir = self.data_root / "PTB"
        train_path = data_dir / "train.txt"
        test_path = data_dir / "test.txt"
        
        if not train_path.exists() or not test_path.exists():
            raise FileNotFoundError(f"PTB数据集文件不存在: {data_dir}")
        
        # 加载文本数据
        self.logger.info("📚 加载PTB文本数据集...")
        
        with open(train_path, 'r', encoding='utf-8') as f:
            train_texts = f.readlines()
        
        with open(test_path, 'r', encoding='utf-8') as f:
            test_texts = f.readlines()
        
        # 处理文本数据
        all_texts = train_texts + test_texts
        tokenized_texts, vocab = self.data_processor.process_text_data(all_texts)
        
        # 分割数据
        train_tokens = tokenized_texts[:len(train_texts)]
        test_tokens = tokenized_texts[len(train_texts):]
        
        # 创建数据集（简化处理，实际应用中需要更复杂的处理）
        # TODO: 实现更完整的文本数据集处理
        self.logger.warning("⚠️ PTB数据集处理为简化版本")
        
        # 暂时返回空数据集
        train_dataset = CustomDataset(np.array([]), np.array([]))
        test_dataset = CustomDataset(np.array([]), np.array([]))
        
        return train_dataset, test_dataset
    
    def load_custom_dataset(self, config: Dict[str, Any]) -> Tuple[Dataset, Dataset]:
        """
        加载自定义数据集
        
        Args:
            config: 数据集配置
            
        Returns:
            (train_dataset, test_dataset): 训练和测试数据集
        """
        data_path = config.get('data_path')
        data_format = config.get('format', 'csv')
        
        if not data_path or not Path(data_path).exists():
            raise FileNotFoundError(f"自定义数据集文件不存在: {data_path}")
        
        self.logger.info(f"📁 加载自定义数据集: {data_path}")
        
        if data_format == 'csv':
            data = pd.read_csv(data_path)
            target_column = config.get('target_column', 'target')
            
            X_train, X_test, y_train, y_test = self.data_processor.process_tabular_data(
                data, target_column
            )
            
            train_dataset = CustomDataset(X_train, y_train)
            test_dataset = CustomDataset(X_test, y_test)
        
        else:
            raise ValueError(f"不支持的数据格式: {data_format}")
        
        self.logger.info(f"✅ 成功加载自定义数据集")
        return train_dataset, test_dataset


class UnifiedDataService(BaseService, IDataService):
    """
    统一数据服务
    
    实现IDataService接口，提供统一的数据管理功能。
    整合了数据加载、处理、验证等功能。
    """
    
    def __init__(self, data_root: str = "./dataset"):
        """
        初始化统一数据服务
        
        Args:
            data_root: 数据根目录
        """
        super().__init__(service_name="LNN.UnifiedData")
        
        # 初始化组件
        self.data_root = Path(data_root)
        self.dataset_loader = DatasetLoader(data_root)
        self.data_processor = DataProcessor()
        
        # 数据集缓存
        self.dataset_cache = {}
        
        self.logger.info("📊 统一数据服务初始化完成")
    
    def _do_initialize(self, *args, **kwargs):
        """
        具体的初始化逻辑
        """
        self.logger.info("📋 统一数据服务配置完成")
        
        # 检查数据根目录
        if not self.data_root.exists():
            self.data_root.mkdir(parents=True, exist_ok=True)
            self.logger.info(f"📁 创建数据根目录: {self.data_root}")
        
        # 检查可用数据集
        available_datasets = self._scan_available_datasets()
        self.logger.info(f"🎯 发现可用数据集: {len(available_datasets)}个")
        for dataset in available_datasets[:5]:  # 只显示前5个
            self.logger.debug(f"  - {dataset}")
    
    def get_data_loaders(self, task_name: str, config: Dict[str, Any]) -> Tuple[DataLoader, DataLoader, DataLoader]:
        """
        根据任务名称和配置获取数据加载器
        
        Args:
            task_name: 任务名称（如"cifar100", "credit", "ptb"）
            config: 数据配置
            
        Returns:
            (train_loader, val_loader, test_loader): 训练、验证、测试数据加载器
        """
        self.logger.info(f"🔄 为任务 '{task_name}' 创建数据加载器")
        
        try:
            # 检查缓存
            cache_key = f"{task_name}_{hash(str(sorted(config.items())))}"
            if cache_key in self.dataset_cache and config.get('use_cache', True):
                self.logger.info("📦 从缓存加载数据集")
                train_dataset, test_dataset = self.dataset_cache[cache_key]
            else:
                # 加载数据集
                train_dataset, test_dataset = self._load_dataset(task_name, config)
                
                # 缓存数据集
                if config.get('use_cache', True):
                    self.dataset_cache[cache_key] = (train_dataset, test_dataset)
            
            # 创建验证集
            val_dataset = None
            val_split = config.get('val_split', 0.1)
            if val_split > 0:
                train_size = int((1 - val_split) * len(train_dataset))
                val_size = len(train_dataset) - train_size
                train_dataset, val_dataset = random_split(
                    train_dataset, [train_size, val_size],
                    generator=torch.Generator().manual_seed(42)
                )
            
            # 创建数据加载器
            batch_size = config.get('batch_size', 32)
            num_workers = config.get('num_workers', 4)
            
            train_loader = DataLoader(
                train_dataset, batch_size=batch_size, shuffle=True,
                num_workers=num_workers, pin_memory=True
            )
            
            val_loader = None
            if val_dataset:
                val_loader = DataLoader(
                    val_dataset, batch_size=batch_size, shuffle=False,
                    num_workers=num_workers, pin_memory=True
                )
            
            test_loader = DataLoader(
                test_dataset, batch_size=batch_size, shuffle=False,
                num_workers=num_workers, pin_memory=True
            )
            
            # 如果没有验证集，使用测试集作为验证集
            if val_loader is None:
                val_loader = test_loader
            
            self.logger.info(f"✅ 数据加载器创建完成 - 批大小: {batch_size}")
            return train_loader, val_loader, test_loader
        
        except Exception as e:
            self.logger.error(f"❌ 数据加载器创建失败: {e}")
            raise
    
    def _load_dataset(self, task_name: str, config: Dict[str, Any]) -> Tuple[Dataset, Dataset]:
        """
        加载指定任务的数据集
        
        Args:
            task_name: 任务名称
            config: 数据配置
            
        Returns:
            (train_dataset, test_dataset): 训练和测试数据集
        """
        task_name = task_name.lower()
        
        if task_name == "cifar100":
            return self.dataset_loader.load_cifar_dataset(DatasetType.CIFAR100)
        elif task_name == "cifar10":
            return self.dataset_loader.load_cifar_dataset(DatasetType.CIFAR10)
        elif task_name in ["credit", "creditcardfraud"]:
            return self.dataset_loader.load_credit_dataset()
        elif task_name == "ptb":
            return self.dataset_loader.load_ptb_dataset()
        elif task_name == "custom":
            return self.dataset_loader.load_custom_dataset(config)
        else:
            raise ValueError(f"不支持的任务类型: {task_name}")
    
    def _scan_available_datasets(self) -> List[str]:
        """扫描可用的数据集"""
        available_datasets = []
        
        # 检查CIFAR数据集
        cifar_path = self.data_root / "cifar-10-batches-py"
        if cifar_path.exists():
            available_datasets.append("cifar10")
        
        cifar100_path = self.data_root / "cifar-100-python"
        if cifar100_path.exists():
            available_datasets.append("cifar100")
        
        # 检查信用卡数据集
        credit_path = self.data_root / "creditcardfraud" / "creditcardfraud.csv"
        if credit_path.exists():
            available_datasets.append("creditcardfraud")
        
        # 检查PTB数据集
        ptb_path = self.data_root / "PTB"
        if ptb_path.exists() and (ptb_path / "train.txt").exists():
            available_datasets.append("ptb")
        
        return available_datasets
    
    def validate_dataset(self, task_name: str) -> Dict[str, Any]:
        """
        验证数据集的完整性和有效性
        
        Args:
            task_name: 任务名称
            
        Returns:
            验证结果字典
        """
        self.logger.info(f"🔍 验证数据集: {task_name}")
        
        validation_result = {
            'task_name': task_name,
            'is_valid': False,
            'issues': [],
            'statistics': {}
        }
        
        try:
            # 尝试加载数据集
            train_dataset, test_dataset = self._load_dataset(task_name, {})
            
            # 检查数据集大小
            train_size = len(train_dataset)
            test_size = len(test_dataset)
            
            validation_result['statistics'] = {
                'train_size': train_size,
                'test_size': test_size,
                'total_size': train_size + test_size
            }
            
            # 检查数据集是否为空
            if train_size == 0:
                validation_result['issues'].append("训练集为空")
            if test_size == 0:
                validation_result['issues'].append("测试集为空")
            
            # 检查数据集大小是否合理
            if train_size < 100:
                validation_result['issues'].append(f"训练集过小: {train_size}")
            if test_size < 10:
                validation_result['issues'].append(f"测试集过小: {test_size}")
            
            # 如果没有问题，标记为有效
            if not validation_result['issues']:
                validation_result['is_valid'] = True
            
            self.logger.info(f"✅ 数据集验证完成: {task_name}")
        
        except Exception as e:
            validation_result['issues'].append(f"加载失败: {str(e)}")
            self.logger.error(f"❌ 数据集验证失败: {e}")
        
        return validation_result
    
    def get_dataset_info(self, task_name: str) -> Dict[str, Any]:
        """
        获取数据集信息
        
        Args:
            task_name: 任务名称
            
        Returns:
            数据集信息字典
        """
        try:
            train_dataset, test_dataset = self._load_dataset(task_name, {})
            
            # 获取样本信息
            if len(train_dataset) > 0:
                sample_data, sample_target = train_dataset[0]
                data_shape = sample_data.shape if hasattr(sample_data, 'shape') else None
                data_type = type(sample_data).__name__
                target_type = type(sample_target).__name__
            else:
                data_shape = None
                data_type = "unknown"
                target_type = "unknown"
            
            info = {
                'task_name': task_name,
                'train_size': len(train_dataset),
                'test_size': len(test_dataset),
                'data_shape': data_shape,
                'data_type': data_type,
                'target_type': target_type,
                'total_samples': len(train_dataset) + len(test_dataset)
            }
            
            return info
        
        except Exception as e:
            self.logger.error(f"❌ 获取数据集信息失败: {e}")
            return {'task_name': task_name, 'error': str(e)}
    
    def clear_cache(self):
        """清空数据集缓存"""
        self.dataset_cache.clear()
        self.logger.info("🗑️ 数据集缓存已清空")
    
    def get_supported_tasks(self) -> List[str]:
        """
        获取支持的任务列表
        
        Returns:
            支持的任务名称列表
        """
        return ["cifar10", "cifar100", "credit", "creditcardfraud", "ptb", "custom"]
    
    def get_cache_info(self) -> Dict[str, Any]:
        """
        获取缓存信息
        
        Returns:
            缓存信息字典
        """
        return {
            'cached_datasets': len(self.dataset_cache),
            'cache_keys': list(self.dataset_cache.keys())
        }
    
    def load_dataset(self, task_name: str, config: Dict[str, Any]) -> Tuple[DataLoader, DataLoader, DataLoader]:
        """
        加载数据集（实现抽象方法）
        
        Args:
            task_name: 任务名称
            config: 数据配置
            
        Returns:
            训练、验证、测试数据加载器
        """
        return self.get_data_loaders(task_name, config)
    
    def get_dataset_info(self, task_name: str) -> Dict[str, Any]:
        """
        获取数据集信息
        
        Args:
            task_name: 任务名称
            
        Returns:
            数据集信息字典
        """
        try:
            dataset_info = {
                'task_name': task_name,
                'supported': task_name in self.get_supported_tasks(),
                'description': '',
                'input_shape': None,
                'num_classes': None,
                'dataset_size': None
            }
            
            if task_name == "cifar100":
                dataset_info.update({
                    'description': 'CIFAR-100 图像分类数据集',
                    'input_shape': (3, 32, 32),
                    'num_classes': 100,
                    'dataset_size': {'train': 50000, 'test': 10000}
                })
            elif task_name == "creditcardfraud":
                dataset_info.update({
                    'description': '信用卡欺诈检测数据集',
                    'input_shape': (30,),
                    'num_classes': 2,
                    'dataset_size': {'total': 284807}
                })
            elif task_name == "ptb":
                dataset_info.update({
                    'description': 'Penn Treebank 语言模型数据集',
                    'input_shape': 'variable',
                    'vocab_size': 10000,
                    'dataset_size': {'train': 42068, 'valid': 3761, 'test': 4047}
                })
            else:
                dataset_info['description'] = f'未知数据集: {task_name}'
            
            return dataset_info
            
        except Exception as e:
            self.logger.error(f"❌ 获取数据集信息失败: {e}")
            return {'error': str(e), 'task_name': task_name}
    
    def validate_data_config(self, config: Dict[str, Any]) -> bool:
        """
        验证数据配置
        
        Args:
            config: 数据配置
            
        Returns:
            配置是否有效
        """
        try:
            # 检查必需字段
            if 'batch_size' in config:
                batch_size = config['batch_size']
                if not isinstance(batch_size, int) or batch_size <= 0:
                    self.logger.error(f"❌ batch_size必须是正整数: {batch_size}")
                    return False
            
            if 'num_workers' in config:
                num_workers = config['num_workers']
                if not isinstance(num_workers, int) or num_workers < 0:
                    self.logger.error(f"❌ num_workers必须是非负整数: {num_workers}")
                    return False
            
            # 检查数据路径
            if 'data_dir' in config:
                import os
                data_dir = config['data_dir']
                if not os.path.exists(data_dir):
                    self.logger.warning(f"⚠️ 数据目录不存在，将自动创建: {data_dir}")
            
            self.logger.debug("✅ 数据配置验证通过")
            return True
            
        except Exception as e:
            self.logger.error(f"❌ 数据配置验证失败: {e}")
            return False
