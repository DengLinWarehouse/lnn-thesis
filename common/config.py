"""
配置工具模块：YAML配置文件加载和随机种子管理

这个模块故意保持很小的接口，这样其他组件可以依赖它而不会造成循环导入。
主要功能：
- 加载和验证YAML配置文件
- 设置全局随机种子确保实验可重复
- 获取计算设备（GPU或CPU）
- 创建目录等基础工具
"""
from __future__ import annotations

import os
import random
from typing import Any, Dict

import yaml
import numpy as np


def load_config(path: str) -> Dict[str, Any]:
    """
    加载YAML配置文件到字典中
    
    这个函数读取YAML格式的配置文件，并将其转换为Python字典。
    YAML是一种人类可读的数据序列化格式，常用于配置文件。
    
    参数:
        path: YAML文件的路径
    
    返回:
        包含配置值的字典
    
    异常:
        ValueError: 如果文件内容不是字典格式
    """
    # 使用UTF-8编码打开文件，确保中文字符正确读取
    with open(path, "r", encoding="utf-8") as f:
        # 使用safe_load安全地加载YAML，避免执行恶意代码
        cfg = yaml.safe_load(f)
    # 检查加载的内容是否为字典类型
    if not isinstance(cfg, dict):
        raise ValueError(f"Invalid config at {path}: expected dict, got {type(cfg)}")
    return cfg


def validate_config(cfg: Dict[str, Any]) -> None:
    """
    轻量级配置验证，防止配置文件格式错误
    
    这个函数检查配置文件中必需的键是否存在，以及它们的基本类型是否正确。
    故意设计得很简单（不依赖外部库），不会过度干预用户配置。
    
    参数:
        cfg: 配置字典
    
    异常:
        ValueError: 当发现关键配置问题时抛出
    """
    # 检查必需的顶级配置键
    # experiment: 实验名称，output_dir: 输出目录，dataset: 数据集配置，train: 训练配置
    for key in ("experiment", "output_dir", "dataset", "train"):
        if key not in cfg:
            raise ValueError(f"Missing required config key: {key}")

    # 验证数据集配置
    ds = cfg.get("dataset", {})
    if not isinstance(ds, dict):
        raise ValueError("dataset must be a mapping")
    # 数据集必须有名称（如cifar100, ptb等）
    if "name" not in ds or not isinstance(ds["name"], str):
        raise ValueError("dataset.name must be a string")
    # 数据集必须有路径（数据文件存放位置）
    if "path" not in ds or not isinstance(ds["path"], str):
        raise ValueError("dataset.path must be a string")

    # 验证训练配置
    tr = cfg.get("train", {})
    if not isinstance(tr, dict):
        raise ValueError("train must be a mapping")
    # 训练轮数必须是整数
    if "epochs" not in tr or not isinstance(tr["epochs"], int):
        raise ValueError("train.epochs must be an int")
    # 批次大小必须是整数（一次训练处理多少个样本）
    if "batch_size" not in tr or not isinstance(tr["batch_size"], int):
        raise ValueError("train.batch_size must be an int")
    # 优化器配置必须包含学习率
    opt = tr.get("optimizer", {})
    if not isinstance(opt, dict) or "lr" not in opt:
        raise ValueError("train.optimizer.lr must be provided")

    # 公平性配置（可选）
    fr = cfg.get("fairness", None)
    if fr is not None:
        if not isinstance(fr, dict):
            raise ValueError("fairness must be a mapping when provided")
        # 如果有对齐配置，必须是列表格式
        if "align" in fr and not isinstance(fr["align"], list):
            raise ValueError("fairness.align must be a list when provided")

    # 模型配置（可选，但如果存在必须是字典格式）
    md = cfg.get("model", None)
    if md is not None and not isinstance(md, dict):
        raise ValueError("model must be a mapping when provided")


def set_global_seed(seed: int) -> None:
    """
    设置全局随机种子，确保实验结果可重复
    
    在机器学习实验中，为了确保结果可重复，需要固定所有随机数生成器的种子。
    这个函数会设置Python、NumPy和PyTorch（如果可用）的随机种子。
    
    参数:
        seed: 随机种子值，通常使用整数如42、123等
    """
    # 设置Python内置random模块的种子
    random.seed(seed)
    # 设置NumPy随机数生成器的种子
    np.random.seed(seed)
    try:
        # 局部导入PyTorch，避免在导入时产生硬依赖
        import torch
        
        # 设置PyTorch CPU随机种子
        torch.manual_seed(seed)
        # 设置所有GPU的随机种子
        torch.cuda.manual_seed_all(seed)
        # 让cuDNN使用确定性算法，牺牲一些性能换取可重复性
        torch.backends.cudnn.deterministic = True
        # 关闭cuDNN的自动优化，确保每次运行结果一致
        torch.backends.cudnn.benchmark = False
    except Exception:
        # 如果PyTorch未安装或不可用，只设置Python和NumPy的种子
        pass


def get_device() -> torch.device:
    """
    获取合适的计算设备（如果有GPU就用GPU，否则用CPU）
    
    现代深度学习通常需要GPU加速。这个函数自动检测系统是否有可用的
    CUDA GPU，如果有就返回GPU设备，否则返回CPU设备。
    
    返回:
        torch.device: 'cuda'设备（如果GPU可用）或'cpu'设备
    """
    # 局部导入PyTorch
    import torch
    # 检查CUDA是否可用，如果可用返回cuda设备，否则返回cpu设备
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def ensure_dir(path: str) -> None:
    """
    确保目录存在，如果不存在就创建它
    
    在保存模型、日志等文件之前，需要确保目标目录存在。
    这个函数会创建指定路径的目录，如果目录已存在则不会报错。
    
    参数:
        path: 要创建的目录路径
    """
    # exist_ok=True表示如果目录已存在不会抛出异常
    os.makedirs(path, exist_ok=True)


