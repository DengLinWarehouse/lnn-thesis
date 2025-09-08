"""
设备工具模块

提供设备选择和管理的通用功能，替代原common.config模块。
"""

import torch


def get_device() -> str:
    """
    获取可用的计算设备
    
    Returns:
        str: 设备名称 ('cuda' 或 'cpu')
    """
    return "cuda" if torch.cuda.is_available() else "cpu"


def set_device(device_name: str = "auto") -> str:
    """
    设置计算设备
    
    Args:
        device_name: 设备名称 ('auto', 'cuda', 'cpu')
        
    Returns:
        str: 实际使用的设备名称
    """
    if device_name == "auto":
        return get_device()
    elif device_name == "cuda" and not torch.cuda.is_available():
        print("⚠️  CUDA不可用，回退到CPU")
        return "cpu"
    else:
        return device_name
