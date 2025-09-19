"""
数据存储管理模块

包含历史数据的存储和管理功能：
- csv_manager: CSV文件管理和表头升级
- backup_utils: 备份和容错处理
"""

from .csv_manager import save_to_historical_csv, ensure_historical_data_dirs
from .backup_utils import create_backup, restore_from_backup

__all__ = ['save_to_historical_csv', 'ensure_historical_data_dirs', 'create_backup', 'restore_from_backup']
