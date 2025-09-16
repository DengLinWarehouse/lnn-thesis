"""
插入机会查找器模块

提供层级插入机会的识别和评估功能。

主要组件:
- OpportunityFinder: 机会查找器
- CompatibilityChecker: 兼容性检查器
- ScoreAdjuster: 评分调整器
"""

from .opportunity_finder import OpportunityFinder
from .compatibility_checker import CompatibilityChecker
from .score_adjuster import ScoreAdjuster

__all__ = [
    'OpportunityFinder',
    'CompatibilityChecker',
    'ScoreAdjuster'
]

__version__ = "1.0.0"
__author__ = "DengLinWarehouse"
