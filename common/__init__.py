"""
通用组件包 - 消除life_NN和classic_NN之间的代码重复
参考文档：生命神经网络技术文档2.0.md 第4.1节 - 技术对比分析

功能：
1. 提供统一的主干网络实现
2. 统一的数据加载器
3. 通用工具函数
4. 消除代码重复，提升维护效率

作者：Aether Code
创建日期：2025年9月12日
"""

__version__ = "1.0.0"
__author__ = "Aether Code"

# 导入通用组件
from .backbones import *
from .data import *
from .utils import *
