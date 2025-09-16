# -*- coding: utf-8 -*-
"""
初始化模板管理器

管理不同复杂度级别的网络初始化模板。

作者：DengLinWarehouse
版本：v1.0 - 模板管理模块
"""

from typing import Dict, List, Optional, Tuple, Any
import torch
import torch.nn as nn


class TemplateManager:
    """初始化模板管理器"""
    
    def __init__(self):
        """初始化模板管理器"""
        self.templates = self._build_initialization_templates()
        self.custom_templates = {}
    
    def _build_initialization_templates(self) -> Dict[str, Dict]:
        """构建初始化模板库"""
        return {
            "简单": {
                "initial_depth": 3,
                "initial_width_multiplier": 1.0,
                "evolution_strategy": "conservative",
                "life_params": {
                    "life_init": 2.0,
                    "death_threshold": 0.15,
                    "life_decay": 0.002,
                    "surgery_interval": 300
                },
                "insertion_params": {
                    "insertion_probability": 0.3,
                    "max_insertions_per_epoch": 1,
                    "cooldown_period": 200
                }
            },
            
            "中等": {
                "initial_depth": 4,
                "initial_width_multiplier": 1.2,
                "evolution_strategy": "balanced",
                "life_params": {
                    "life_init": 2.5,
                    "death_threshold": 0.12,
                    "life_decay": 0.001,
                    "surgery_interval": 200
                },
                "insertion_params": {
                    "insertion_probability": 0.5,
                    "max_insertions_per_epoch": 2,
                    "cooldown_period": 100
                }
            },
            
            "复杂": {
                "initial_depth": 5,
                "initial_width_multiplier": 1.5,
                "evolution_strategy": "aggressive",
                "life_params": {
                    "life_init": 3.0,
                    "death_threshold": 0.10,
                    "life_decay": 0.0005,
                    "surgery_interval": 100
                },
                "insertion_params": {
                    "insertion_probability": 0.7,
                    "max_insertions_per_epoch": 3,
                    "cooldown_period": 50
                }
            }
        }
    
    def get_template(self, complexity_level: str) -> Dict[str, Any]:
        """
        获取指定复杂度的模板
        
        参数:
            complexity_level: 复杂度级别 ("简单", "中等", "复杂")
            
        返回:
            初始化模板字典
        """
        if complexity_level in self.templates:
            return self.templates[complexity_level].copy()
        elif complexity_level in self.custom_templates:
            return self.custom_templates[complexity_level].copy()
        else:
            print(f"⚠️ 未找到复杂度级别 '{complexity_level}' 的模板，使用默认中等模板")
            return self.templates["中等"].copy()
    
    def add_custom_template(self, name: str, template: Dict[str, Any]) -> None:
        """
        添加自定义模板
        
        参数:
            name: 模板名称
            template: 模板配置
        """
        required_keys = ["initial_depth", "initial_width_multiplier", "evolution_strategy", 
                        "life_params", "insertion_params"]
        
        if all(key in template for key in required_keys):
            self.custom_templates[name] = template.copy()
            print(f"✅ 成功添加自定义模板: {name}")
        else:
            missing_keys = [key for key in required_keys if key not in template]
            print(f"❌ 自定义模板缺少必要字段: {missing_keys}")
    
    def list_available_templates(self) -> List[str]:
        """
        列出所有可用的模板
        
        返回:
            模板名称列表
        """
        all_templates = list(self.templates.keys()) + list(self.custom_templates.keys())
        return all_templates
    
    def validate_template(self, template: Dict[str, Any]) -> Tuple[bool, List[str]]:
        """
        验证模板的完整性
        
        参数:
            template: 待验证的模板
            
        返回:
            (是否有效, 错误信息列表)
        """
        errors = []
        
        # 检查必要字段
        required_fields = {
            "initial_depth": int,
            "initial_width_multiplier": (int, float),
            "evolution_strategy": str,
            "life_params": dict,
            "insertion_params": dict
        }
        
        for field, expected_type in required_fields.items():
            if field not in template:
                errors.append(f"缺少字段: {field}")
            elif not isinstance(template[field], expected_type):
                errors.append(f"字段 {field} 类型错误，期望 {expected_type}")
        
        # 检查life_params子字段
        if "life_params" in template:
            life_required = ["life_init", "death_threshold", "life_decay", "surgery_interval"]
            for field in life_required:
                if field not in template["life_params"]:
                    errors.append(f"life_params缺少字段: {field}")
        
        # 检查insertion_params子字段
        if "insertion_params" in template:
            insertion_required = ["insertion_probability", "max_insertions_per_epoch", "cooldown_period"]
            for field in insertion_required:
                if field not in template["insertion_params"]:
                    errors.append(f"insertion_params缺少字段: {field}")
        
        # 检查数值范围
        if "initial_depth" in template and template["initial_depth"] < 1:
            errors.append("initial_depth必须大于0")
        
        if "initial_width_multiplier" in template and template["initial_width_multiplier"] <= 0:
            errors.append("initial_width_multiplier必须大于0")
        
        return len(errors) == 0, errors
    
    def merge_templates(self, base_template: str, override_params: Dict[str, Any]) -> Dict[str, Any]:
        """
        合并模板参数
        
        参数:
            base_template: 基础模板名称
            override_params: 覆盖参数
            
        返回:
            合并后的模板
        """
        base = self.get_template(base_template)
        
        # 深度合并字典
        def deep_merge(base_dict, override_dict):
            result = base_dict.copy()
            for key, value in override_dict.items():
                if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                    result[key] = deep_merge(result[key], value)
                else:
                    result[key] = value
            return result
        
        merged = deep_merge(base, override_params)
        return merged
