# -*- coding: utf-8 -*-
"""
警告管理器

管理和去重警告信息。

作者：DengLinWarehouse
版本：v1.0 - 警告管理模块
"""

from typing import Dict, List, Optional, Any, Set
import time


class WarningManager:
    """警告管理器"""
    
    def __init__(self):
        """初始化警告管理器"""
        self.warning_cache: Set[str] = set()
        self.warning_history: List[Dict[str, Any]] = []
        self.warning_counts: Dict[str, int] = {}
        
    def print_warning_once(self, warning_msg: str, warning_key: Optional[str] = None) -> bool:
        """
        打印警告信息（去重）
        
        参数:
            warning_msg: 警告信息
            warning_key: 警告键（用于去重，如果为None则使用warning_msg）
            
        返回:
            是否是首次出现的警告
        """
        key = warning_key if warning_key is not None else warning_msg
        
        if key not in self.warning_cache:
            self.warning_cache.add(key)
            print(f"⚠️ {warning_msg}")
            
            # 记录警告历史
            self._record_warning(warning_msg, key)
            return True
        else:
            # 更新计数
            self.warning_counts[key] = self.warning_counts.get(key, 1) + 1
            return False
    
    def _record_warning(self, warning_msg: str, warning_key: str):
        """记录警告历史"""
        warning_record = {
            'timestamp': time.time(),
            'message': warning_msg,
            'key': warning_key,
            'count': 1
        }
        self.warning_history.append(warning_record)
        self.warning_counts[warning_key] = 1
        
        # 保持历史记录在合理范围内
        if len(self.warning_history) > 1000:
            self.warning_history = self.warning_history[-500:]
    
    def clear_warning_cache(self):
        """清空警告缓存"""
        self.warning_cache.clear()
        print("🔄 警告缓存已清空")
    
    def get_warning_statistics(self) -> Dict[str, Any]:
        """
        获取警告统计信息
        
        返回:
            警告统计字典
        """
        return {
            'total_unique_warnings': len(self.warning_cache),
            'total_warning_instances': sum(self.warning_counts.values()),
            'most_frequent_warnings': self._get_most_frequent_warnings(5),
            'recent_warnings': self.warning_history[-10:] if self.warning_history else []
        }
    
    def _get_most_frequent_warnings(self, top_n: int = 5) -> List[Dict[str, Any]]:
        """获取最频繁的警告"""
        sorted_warnings = sorted(
            self.warning_counts.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        return [
            {'key': key, 'count': count}
            for key, count in sorted_warnings[:top_n]
        ]
    
    def has_warning(self, warning_key: str) -> bool:
        """
        检查是否存在特定警告
        
        参数:
            warning_key: 警告键
            
        返回:
            是否存在该警告
        """
        return warning_key in self.warning_cache
    
    def get_warning_count(self, warning_key: str) -> int:
        """
        获取特定警告的出现次数
        
        参数:
            warning_key: 警告键
            
        返回:
            警告出现次数
        """
        return self.warning_counts.get(warning_key, 0)
    
    def remove_warning(self, warning_key: str) -> bool:
        """
        移除特定警告
        
        参数:
            warning_key: 警告键
            
        返回:
            是否成功移除
        """
        if warning_key in self.warning_cache:
            self.warning_cache.remove(warning_key)
            if warning_key in self.warning_counts:
                del self.warning_counts[warning_key]
            return True
        return False
    
    def reset_warning_manager(self):
        """重置警告管理器"""
        self.warning_cache.clear()
        self.warning_history.clear()
        self.warning_counts.clear()
        print("🔄 警告管理器已重置")
