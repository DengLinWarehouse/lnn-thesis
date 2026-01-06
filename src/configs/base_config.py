# -*- coding: utf-8 -*-
"""
基础配置文件 (原始ResNet)

存放所有基础配置项，作为其他配置的基类。
"""

import os

# ==================== 路径设置 ====================
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.dirname(CURRENT_DIR)
PROJECT_ROOT = os.path.dirname(SRC_DIR)

# ==================== 数据集配置 ====================
# 类别数（正常/病毒性肺炎/COVID-19）
CLASS_DIM = 3

# 标签字典
LAB_DICT = {
    "0": "正常肺部",
    "1": "病毒性肺炎",
    "2": "新冠肺炎",
}

# 数据路径
DATA_ROOT = os.path.join(PROJECT_ROOT, "data")
SRC_PATH = os.path.join(DATA_ROOT, "input_data.zip")
DST_PATH = DATA_ROOT

DATA_PATH = {
    "0": os.path.join(DST_PATH, "input_data", "NORMAL"),
    "1": os.path.join(DST_PATH, "input_data", "Viral_Pneumonia"),
    "2": os.path.join(DST_PATH, "input_data", "COVID"),
}

# ==================== 训练配置 ====================
BATCH_SIZE = 64
EPOCHS = 8
LOG_GAP = 30

# ==================== 学习率配置 ====================
INIT_LR = 3e-4
LR_DECAY = 0.6

# ==================== 早停配置 ====================
EARLY_STOPPING = {
    'enabled': True,     # 是否启用早停
    'patience': 5,       # 允许无改善的epoch数
    'min_delta': 0.1,    # 最小改善量（准确率%）
}

# ==================== 输出配置 ====================
CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, "checkpoints")
MODEL_PATH = os.path.join(CHECKPOINT_DIR, "ResNet.pth")

# 确保目录存在
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

