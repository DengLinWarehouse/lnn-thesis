# -*- coding: utf-8 -*-
"""
LNN训练配置文件

针对肺炎CT影像识别任务优化的生命神经网络配置。

配置说明：
1. 网络配置：LifeResNet深度、通道数等
2. 进化配置：剪枝率、生长率、手术间隔等
3. 训练配置：学习率、批大小、轮数等
4. 调度配置：三阶段进化策略参数
"""

import os

# ==================== 基础路径设置 ====================
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.dirname(CURRENT_DIR)
PROJECT_ROOT = os.path.dirname(SRC_DIR)

# ==================== 数据集配置 ====================
DATA_CONFIG = {
    # 类别数（正常/病毒性肺炎/COVID-19）
    'num_classes': 3,
    
    # 标签映射
    'label_dict': {
        0: '正常肺部',
        1: '病毒性肺炎',
        2: 'COVID-19肺炎',
    },
    
    # 数据路径
    'data_root': os.path.join(PROJECT_ROOT, 'data', 'input_data'),
    
    # 训练/测试划分比例
    'train_ratio': 0.9,
    
    # 批大小（根据显存调整）
    'batch_size': 32,  # LNN需要额外显存，建议比原始更小
    
    # 数据增强
    'augmentation': {
        'random_crop': True,
        'random_flip': True,
        'brightness_range': (0.8, 1.2),
        'contrast_range': (0.8, 1.2),
        'rotation_range': 15,
    },
    
    # 输入尺寸
    'input_size': 224,
}

# ==================== 网络架构配置 ====================
MODEL_CONFIG = {
    # ResNet深度: 18, 34, 50
    # 说明：保留ResNet-50以支持未来更大数据集，LNN会自动通过剪枝适应当前数据规模
    'depth': 50,  # ResNet-50 Bottleneck结构
    
    # 基础通道数
    'base_channels': 64,
    
    # 每层最小通道数（防止完全剪枝）
    'min_channels': 8,
    
    # 输入通道数
    'in_channels': 3,
    
    # 是否使用稀疏分类器（启用连接级剪枝）
    # True: 分类器使用 SparseLifeLinear（支持混合模式：神经元级+连接级）
    # False: 分类器使用 LifeLinear（仅神经元级）
    'use_sparse_fc': False,
}

# ==================== 进化策略配置 ====================
EVOLUTION_CONFIG = {
    # === 剪枝模式 ===
    # 'neuron': 神经元级（通道级）剪枝 - 传统LNN模式
    # 'connection': 连接级物理剪枝 - 更细粒度的稀疏化（需要稀疏层支持）
    # 'hybrid': 混合模式 - 同时使用两种剪枝策略
    'pruning_mode': 'neuron',  # 当前模型使用神经元级剪枝
    
    # === 基础剪枝/生长率 ===
    'base_prune_rate': 0.08,   # 每次剪枝的基础比例
    'base_grow_rate': 0.05,    # 每次生长的基础比例
    
    # === 连接级剪枝专用配置 ===
    'connection_prune_rate': 0.05,  # 连接级剪枝比例
    'connection_grow_rate': 0.3,    # 连接级生长比例（相对于剪枝数量）
    'min_connections_ratio': 0.05,  # 最小连接保留比例
    'enable_neuron_death': True,    # 是否启用死亡神经元自动删除
    
    # === 手术间隔（步数）===
    'surgery_interval': 50,    # 每多少步执行一次手术
    
    # === 神经元约束 ===
    'max_neurons': 512,        # 每层最大神经元数
    'min_neurons': 8,          # 每层最小神经元数
    
    # === Fisher重要性评估 ===
    'fisher_beta': 0.99,       # EMA平滑系数
    
    # === 三阶段调度 (2:4:4 配比) ===
    'explore_phase_ratio': 0.2,    # 探索期占比 20% (训练初期快速拓扑搜索)
    'finetune_phase_ratio': 0.6,   # 精调期开始点 60% (后40%为精调期)
    'min_surgery_rate': 0.03,      # 收敛期最小手术率
    'finetune_rate': 0.02,         # 精调期手术率
    
    # === 熵门控 ===
    'entropy_gate_threshold': 1.2,  # 精调期熵门控阈值
}

# ==================== 训练超参数配置 ====================
TRAINING_CONFIG = {
    # 总训练轮数
    'epochs': 30,  # LNN需要更多轮次来适应结构变化
    
    # === 优化器配置 ===
    'optimizer': 'Adam',  # 'Adam' 或 'SGD'
    
    # Adam配置
    'adam': {
        'lr': 1e-4,  # 比原始更小的学习率，适应动态结构
        'betas': (0.9, 0.999),
        'weight_decay': 1e-4,
    },
    
    # SGD配置（备选）
    'sgd': {
        'lr': 0.01,
        'momentum': 0.9,
        'weight_decay': 5e-4,
    },
    
    # === 学习率调度 ===
    'lr_scheduler': 'cosine',  # 'cosine', 'step', 'plateau'
    
    'cosine': {
        'T_max': 30,
        'eta_min': 1e-6,
    },
    
    'step': {
        'step_size': 10,
        'gamma': 0.5,
    },
    
    'plateau': {
        'factor': 0.5,
        'patience': 3,
        'min_lr': 1e-6,
    },
    
    # === 预热 ===
    'warmup_epochs': 2,    # 前N轮禁止手术（让网络稳定）
    'cooldown_epochs': 3,  # 最后N轮禁止手术（精调权重）
    
    # === 早停 ===
    'early_stopping': {
        'enabled': True,
        'patience': 8,
        'min_delta': 0.001,
    },
    
    # === 日志 ===
    'log_interval': 20,  # 每多少批次打印一次
}

# ==================== 输出配置 ====================
OUTPUT_CONFIG = {
    # 模型保存路径
    'model_dir': os.path.join(PROJECT_ROOT, 'checkpoints'),
    
    # 最佳模型
    'best_model_name': 'life_resnet_best.pth',
    
    # 最终模型
    'final_model_name': 'life_resnet_final.pth',
    
    # 进化日志
    'evolution_log': 'evolution_log.csv',
    
    # 训练曲线图
    'plot_name': 'training_curves.png',
    
    # TensorBoard日志（可选）
    'tensorboard': False,
    'tensorboard_dir': os.path.join(PROJECT_ROOT, 'runs'),
}

# ==================== 设备配置 ====================
DEVICE_CONFIG = {
    # 自动选择设备
    'device': 'auto',  # 'auto', 'cuda', 'cpu'
    
    # 混合精度训练（节省显存）
    'amp': False,  # 动态结构与AMP兼容性待验证
    
    # 数据加载线程数
    'num_workers': 0,  # Windows建议为0
    
    # 显存优化
    'empty_cache_freq': 10,  # 每多少步清理一次显存
}

# ==================== 快捷访问 ====================
# 便于直接导入常用配置

BATCH_SIZE = DATA_CONFIG['batch_size']
EPOCHS = TRAINING_CONFIG['epochs']
NUM_CLASSES = DATA_CONFIG['num_classes']
RESNET_DEPTH = MODEL_CONFIG['depth']
INIT_LR = TRAINING_CONFIG['adam']['lr']
LOG_GAP = TRAINING_CONFIG['log_interval']

# 模型保存路径
MODEL_PATH = os.path.join(OUTPUT_CONFIG['model_dir'], OUTPUT_CONFIG['best_model_name'])

# 标签字典（兼容原有代码）
LAB_DICT = {str(k): v for k, v in DATA_CONFIG['label_dict'].items()}


def get_config_summary() -> str:
    """返回配置摘要字符串"""
    pruning_mode = EVOLUTION_CONFIG['pruning_mode']
    mode_desc = {
        'neuron': '神经元级（通道级）',
        'connection': '连接级物理剪枝',
        'hybrid': '混合模式（神经元+连接）',
    }
    
    lines = [
        "=" * 60,
        "LNN 肺炎CT影像识别 配置摘要",
        "=" * 60,
        f"网络深度: ResNet-{MODEL_CONFIG['depth']}",
        f"分类数: {NUM_CLASSES}",
        f"批大小: {BATCH_SIZE}",
        f"训练轮数: {EPOCHS}",
        f"初始学习率: {INIT_LR}",
        "-" * 60,
        "进化配置:",
        f"  剪枝模式: {mode_desc.get(pruning_mode, pruning_mode)}",
        f"  基础剪枝率: {EVOLUTION_CONFIG['base_prune_rate']}",
        f"  基础生长率: {EVOLUTION_CONFIG['base_grow_rate']}",
        f"  手术间隔: 每{EVOLUTION_CONFIG['surgery_interval']}步",
        f"  最大神经元: {EVOLUTION_CONFIG['max_neurons']}/层",
        f"  最小神经元: {EVOLUTION_CONFIG['min_neurons']}/层",
    ]
    
    # 如果是连接级模式，添加相关配置
    if pruning_mode in ['connection', 'hybrid']:
        lines.extend([
            "-" * 60,
            "连接级剪枝配置:",
            f"  连接剪枝率: {EVOLUTION_CONFIG['connection_prune_rate']}",
            f"  连接生长率: {EVOLUTION_CONFIG['connection_grow_rate']}",
            f"  最小连接保留: {EVOLUTION_CONFIG['min_connections_ratio']*100:.1f}%",
        ])
    
    lines.extend([
        "-" * 60,
        "三阶段调度:",
        f"  探索期: 0 - {int(EVOLUTION_CONFIG['explore_phase_ratio'] * EPOCHS)}轮",
        f"  收敛期: {int(EVOLUTION_CONFIG['explore_phase_ratio'] * EPOCHS)} - {int(EVOLUTION_CONFIG['finetune_phase_ratio'] * EPOCHS)}轮",
        f"  精调期: {int(EVOLUTION_CONFIG['finetune_phase_ratio'] * EPOCHS)} - {EPOCHS}轮",
        "=" * 60,
    ])
    return "\n".join(lines)


if __name__ == '__main__':
    print(get_config_summary())

