"""
pytest配置和共享fixtures

提供测试所需的通用fixtures和配置。
"""
import pytest
import torch
import numpy as np


@pytest.fixture
def device():
    """提供测试设备（CPU或CUDA）"""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture
def seed():
    """固定随机种子，确保测试可重现"""
    seed_value = 42
    torch.manual_seed(seed_value)
    np.random.seed(seed_value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed_value)
        torch.cuda.manual_seed_all(seed_value)
    return seed_value


@pytest.fixture
def sample_batch():
    """提供样本批次数据"""
    batch_size = 4
    in_features = 10
    return torch.randn(batch_size, in_features)


@pytest.fixture
def life_config():
    """提供默认的生命机制配置"""
    return {
        "life_init": 1.0,
        "life_min": 0.0,
        "life_max": 10.0,
        "life_decay": 1e-3,
        "ema_alpha": 0.9,
        "death_threshold": 0.1,
        "kill_fraction_max": 0.3,
    }

