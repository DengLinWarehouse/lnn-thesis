"""
层级动态变化配置模块

定义层级生命周期管理的全局配置参数。
"""


class LayerDynamicsConfig:
    """层级动态变化的配置参数"""
    
    # 安全约束
    MIN_NETWORK_DEPTH = 3  # 最小网络深度
    MAX_LAYER_CHANGES_PER_EPOCH = 1  # 每个epoch最多的层级变化次数
    LAYER_CHANGE_COOLDOWN = 50  # 层级变化后的冷却期（训练步数）
    
    # 层级死亡阈值
    LAYER_DEATH_NEURON_RATIO = 0.05  # 层内存活神经元比例阈值
    LAYER_DEATH_LIFE_THRESHOLD = 0.02  # 层级生命值阈值
    LAYER_DEATH_ACTIVATION_THRESHOLD = 1e-6  # 激活能量阈值
    LAYER_DEATH_GRADIENT_THRESHOLD = 1e-8  # 梯度流阈值
    LAYER_DEATH_CONSECUTIVE_PERIODS = 5  # 连续低生命值的周期数
    
    # 层级生长阈值
    LAYER_BIRTH_OVERFIT_SIGNAL = 3  # 过拟合信号的连续周期数
    LAYER_BIRTH_GRADIENT_ANOMALY = 1e-3  # 梯度异常检测阈值
    LAYER_BIRTH_CAPACITY_THRESHOLD = 0.9  # 容量饱和阈值
    
    # 权重系数
    ALPHA_ACTIVITY = 0.4  # 活跃度权重
    BETA_INFO_FLOW = 0.3  # 信息流权重
    GAMMA_STRUCTURE = 0.3  # 结构贡献权重
