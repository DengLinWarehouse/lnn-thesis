"""
生命神经网络实验包

这个包实现了生命神经网络（Life Neural Network, LNN）的完整框架。
LNN是一种具有自适应结构的神经网络，能够在训练过程中动态调整网络结构。

主要特性：
- 神经元"死亡"和"重生"机制
- 层级动态插入和删除
- 分支网络自由拓扑进化（v3.0新增）
- 基于重要性分数的动态结构优化
- 在线掩码和周期性重建策略
- 优化器状态迁移保证训练稳定性

作者：DengLinWarehouse
版本：3.0
"""

__version__ = '3.0.0'
__author__ = 'DengLinWarehouse'

# ============================================================================
# 分支进化模块导入（v3.0新增）
# ============================================================================

_has_branch_evolution = False
BranchConfig = None
BranchModule = None
BranchManager = None

try:
    from life_NN.models.branch_module import BranchConfig, BranchModule
    from life_NN.utils.branch_manager import BranchManager
    _has_branch_evolution = True
except ImportError as e:
    import warnings
    warnings.warn(f"分支进化模块导入失败: {e}。部分功能不可用。", ImportWarning)


# ============================================================================
# 公开接口定义
# ============================================================================

__all__ = [
    # 版本信息
    '__version__',
    '__author__',
    
    # 分支进化模块（v3.0）
    'BranchConfig',
    'BranchModule',
    'BranchManager',
    
    # 工具函数
    'has_branch_evolution',
]


# ============================================================================
# 工具函数
# ============================================================================

def has_branch_evolution():
    """
    检查分支进化功能是否可用
    
    返回：
        bool: 如果分支进化模块已正确加载则返回True
    
    示例：
        >>> import life_NN
        >>> if life_NN.has_branch_evolution():
        ...     print("分支进化功能可用")
    """
    return _has_branch_evolution


def get_version():
    """
    获取版本信息
    
    返回：
        str: 版本号
    """
    return __version__


def print_info():
    """
    打印包信息
    """
    print("=" * 60)
    print("生命神经网络 (Life Neural Network)")
    print("=" * 60)
    print(f"版本: {__version__}")
    print(f"作者: {__author__}")
    print(f"\n功能状态:")
    print(f"  - 分支进化: {'[OK] 可用' if _has_branch_evolution else '[NO] 不可用'}")
    print("=" * 60)


# ============================================================================
# 包初始化完成
# ============================================================================

# 如果以模块方式运行，打印信息
if __name__ == '__main__':
    print_info()

