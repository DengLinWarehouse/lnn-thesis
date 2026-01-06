# -*- coding: utf-8 -*-
"""
配置模块

提供基础配置和LNN配置的统一访问接口。
"""

from .base_config import *
from . import lnn_config

__all__ = ['lnn_config']

