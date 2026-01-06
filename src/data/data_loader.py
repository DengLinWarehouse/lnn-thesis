# -*- coding: utf-8 -*-
"""
数据加载模块

负责数据的加载、预处理、增强等功能。
支持基础ResNet和LNN两种配置模式。
"""

import os
import zipfile
import random
import numpy as np
from PIL import Image, ImageEnhance
import torch
from torch.utils.data import DataLoader, Dataset
from typing import Optional, Tuple, List, Callable

# 导入配置
from configs import base_config
from configs import lnn_config


class DataConfig:
    """数据配置类，统一管理不同模式的配置"""
    
    def __init__(self, mode: str = 'base'):
        """
        参数:
            mode: 'base' 或 'lnn'
        """
        self.mode = mode
        
        if mode == 'lnn':
            self.batch_size = lnn_config.BATCH_SIZE
            self.data_path = {
                "0": os.path.join(lnn_config.PROJECT_ROOT, 'data', 'input_data', 'NORMAL'),
                "1": os.path.join(lnn_config.PROJECT_ROOT, 'data', 'input_data', 'Viral_Pneumonia'),
                "2": os.path.join(lnn_config.PROJECT_ROOT, 'data', 'input_data', 'COVID'),
            }
            self.src_path = os.path.join(lnn_config.PROJECT_ROOT, 'data', 'input_data.zip')
            self.dst_path = os.path.join(lnn_config.PROJECT_ROOT, 'data')
        else:
            self.batch_size = base_config.BATCH_SIZE
            self.data_path = base_config.DATA_PATH
            self.src_path = base_config.SRC_PATH
            self.dst_path = base_config.DST_PATH


# 默认配置实例
_config = DataConfig('base')


def set_mode(mode: str = 'base'):
    """设置数据加载模式"""
    global _config
    _config = DataConfig(mode)


def unzip_data():
    """
    检查数据是否已经解压，如果没有，就解压压缩包。
    """
    if not os.path.isdir(_config.data_path["0"]) or \
       not os.path.isdir(_config.data_path["1"]) or \
       not os.path.isdir(_config.data_path["2"]):
        print("正在解压数据集，请稍候...")
        try:
            z = zipfile.ZipFile(_config.src_path, "r")
            z.extractall(path=_config.dst_path)
            z.close()
            print("数据集解压完成！")
        except Exception as e:
            print(f"解压失败，请检查压缩包位置: {_config.src_path}")
            print(f"错误信息: {e}")
    else:
        print("数据集已存在，无需重复解压。")


def get_data_list(lab_no: int, path: str) -> Tuple[List, List]:
    """
    读取文件夹里的图片，按 9:1 的比例分成训练集和测试集。
    
    参数:
        lab_no: 标签数字 (0, 1, 或 2)
        path: 图片文件夹路径
        
    返回:
        (训练列表, 测试列表)
    """
    tmp_train_list = []
    tmp_test_list = []
    
    if not os.path.exists(path):
        print(f"警告: 路径不存在 {path}")
        return [], []

    all_files = os.listdir(path)
    if len(all_files) > 1:
        all_files = all_files[:-1]  # 最后一张留作推理演示
    
    for idx, img in enumerate(all_files):
        img_path = os.path.join(path, img)
        if idx % 10 == 0:
            tmp_test_list.append([img_path, lab_no])
        else:
            tmp_train_list.append([img_path, lab_no])
            
    return tmp_train_list, tmp_test_list


def get_infer_data() -> List:
    """获取推理用的样本数据（每个类别取最后一张）"""
    tmp_infer_list = []
    for lab_no, path in _config.data_path.items():
        if os.path.exists(path):
            files = os.listdir(path)
            if len(files) > 0:
                img_name = files[-1]
                img_path = os.path.join(path, img_name)
                tmp_infer_list.append([img_path, int(lab_no)])
    return tmp_infer_list


def image_augment(img: Image.Image, prob: float = 0.5) -> Image.Image:
    """
    数据增强：随机调整图片的亮度、对比度、角度等。
    
    参数:
        img: PIL Image对象
        prob: 执行变换的概率
        
    返回:
        增强后的图片
    """
    if random.random() < prob:
        x = random.uniform(0.5, 1.5)
        img = ImageEnhance.Brightness(img).enhance(x)
    
    if random.random() < prob:
        x = random.uniform(0.5, 1.5)
        img = ImageEnhance.Contrast(img).enhance(x)
    
    if random.random() < prob:
        x = random.uniform(0.5, 1.5)
        img = ImageEnhance.Color(img).enhance(x)
    
    if random.random() < prob:
        angle = random.choice(range(-30, 30))
        img = img.rotate(angle)
    
    return img


def preprocess_image(
    img_path: str, 
    augment: Optional[Callable] = None,
    size: int = 224
) -> torch.Tensor:
    """
    图片预处理：将图片文件转换为Tensor。
    
    参数:
        img_path: 图片路径
        augment: 增强函数（可选）
        size: 输出尺寸
        
    返回:
        预处理后的Tensor [C, H, W]
    """
    img = Image.open(img_path).convert("RGB")
    img = img.resize((size, size), Image.LANCZOS)

    if augment is not None:
        img = augment(img)

    img = np.array(img).astype("float32")
    img = img.transpose((2, 0, 1))  # HWC -> CHW
    img = torch.from_numpy(img / 255.0)
    
    return img


# 兼容旧接口
def data_mapper(img_path: str, augment: Optional[Callable] = None) -> torch.Tensor:
    """兼容旧版本接口"""
    return preprocess_image(img_path, augment)


class MyDataset(Dataset):
    """
    自定义数据集类
    """
    def __init__(
        self, 
        label_list: List, 
        transform: Callable, 
        augment: Optional[Callable] = None
    ):
        super(MyDataset, self).__init__()
        random.shuffle(label_list)
        self.label_list = label_list
        self.transform = transform
        self.augment = augment

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        img_path, label = self.label_list[index]
        img = self.transform(img_path, augment=self.augment)
        return img, int(label)

    def __len__(self) -> int:
        return len(self.label_list)


def get_loaders(
    mode: str = 'base',
    batch_size: Optional[int] = None
) -> Tuple[Optional[DataLoader], Optional[DataLoader]]:
    """
    获取数据加载器（主接口）
    
    参数:
        mode: 'base' 或 'lnn'
        batch_size: 批大小（可选，覆盖配置）
        
    返回:
        (train_loader, test_loader)
    """
    # 设置模式
    set_mode(mode)
    
    # 确保已解压
    unzip_data()
    
    # 收集数据路径
    train_list = []
    test_list = []
    
    for lab_no in _config.data_path:
        path = _config.data_path[lab_no]
        t_train, t_test = get_data_list(int(lab_no), path)
        train_list += t_train
        test_list += t_test
        
    print(f"训练集数量: {len(train_list)}, 测试集数量: {len(test_list)}")

    if len(train_list) == 0:
        print("错误：未找到训练数据，请检查 data 文件夹下的图片是否解压成功。")
        return None, None

    # 创建Dataset
    train_dataset = MyDataset(train_list, preprocess_image, augment=image_augment)
    test_dataset = MyDataset(test_list, preprocess_image, augment=None)
    
    # 确定批大小
    bs = batch_size if batch_size is not None else _config.batch_size
    
    # 创建DataLoader
    train_loader = DataLoader(
        train_dataset, 
        batch_size=bs, 
        shuffle=True,
        num_workers=0
    )
    
    test_loader = DataLoader(
        test_dataset, 
        batch_size=bs, 
        shuffle=False,
        num_workers=0
    )
    
    return train_loader, test_loader


# === 便捷函数 ===

def get_base_loaders(batch_size: Optional[int] = None):
    """获取基础ResNet的数据加载器"""
    return get_loaders(mode='base', batch_size=batch_size)


def get_lnn_loaders(batch_size: Optional[int] = None):
    """获取LNN的数据加载器"""
    return get_loaders(mode='lnn', batch_size=batch_size)

