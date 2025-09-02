"""
训练器模块

提供LNN和经典NN的训练器实现，采用继承体系减少代码重复：
- base: 公共基类和抽象接口
- life_nn: LNN特有的训练器实现
- classic_nn: 经典NN训练器实现
"""

# 导入公共基类
from .base.base_trainer import BaseTrainer
from .base.checkpoint_manager import CheckpointManager
from .base.metrics_tracker import MetricsTracker

# 导入LNN训练器
from .life_nn.life_trainer_base import LifeTrainerBase
from .life_nn.cifar100_trainer import CIFAR100LifeTrainer
from .life_nn.credit_trainer import CreditLifeTrainer
from .life_nn.ptb_trainer import PTBLifeTrainer

# 导入经典NN训练器
from .classic_nn.classic_trainer_base import ClassicTrainerBase
from .classic_nn.cifar100_trainer import CIFAR100ClassicTrainer
from .classic_nn.credit_trainer import CreditClassicTrainer
from .classic_nn.ptb_trainer import PTBClassicTrainer

__all__ = [
    # 基类
    'BaseTrainer', 'CheckpointManager', 'MetricsTracker',
    # LNN训练器
    'LifeTrainerBase', 'CIFAR100LifeTrainer', 'CreditLifeTrainer', 'PTBLifeTrainer',
    # 经典NN训练器
    'ClassicTrainerBase', 'CIFAR100ClassicTrainer', 'CreditClassicTrainer', 'PTBClassicTrainer',
]
