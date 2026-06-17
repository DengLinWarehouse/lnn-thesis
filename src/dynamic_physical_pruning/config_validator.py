# -*- coding: utf-8 -*-
"""
配置验证器
==========

功能：
1. 验证配置完整性
2. 类型检查
3. 取值范围检查
4. 依赖关系检查

创建日期: 2026-01-27
"""

from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass
from enum import Enum


class ValidationLevel(Enum):
    """验证级别"""
    ERROR = "error"      # 致命错误，必须修复
    WARNING = "warning"  # 警告，可能影响训练
    INFO = "info"        # 提示信息


@dataclass
class ValidationResult:
    """验证结果"""
    level: ValidationLevel
    path: str           # 配置路径，如 'training.epochs'
    message: str        # 错误/警告信息
    suggestion: str = ""  # 修复建议


class ConfigValidator:
    """
    配置验证器
    
    验证规则：
    1. 必填字段检查
    2. 类型检查
    3. 取值范围检查
    4. 依赖关系检查
    """
    
    # 必填字段定义
    REQUIRED_FIELDS = [
        'experiment.name',
        'training.epochs',
        'training.optimizer.lr',
        'model.type',
    ]
    
    # 类型定义
    TYPE_RULES = {
        'experiment.name': (str, type(None)),
        'experiment.seed': int,
        'training.epochs': int,
        'training.optimizer.lr': (int, float),
        'training.optimizer.weight_decay': (int, float),
        'data.batch_size': int,
        'data.num_classes': int,
        'evolution.enabled': bool,
        'evolution.budget_targeted.target_filter_ratio': (int, float),
        'evolution.budget_targeted.target_prune_intensity': (int, float),
        'evolution.pruning.connection_ratio': (int, float),
        'evolution.pruning.filter_ratio': (int, float),
        'evolution.growth.connection_ratio': (int, float),
        'evolution.growth.filter_ratio': (int, float),
        'evolution.protection.max_connection_sparsity': (int, float),
        'evolution.protection.max_filter_sparsity': (int, float),
        'evolution.protection.sparsity_cooldown_factor': bool,
        'evolution.protection.acc_drop_threshold': (int, float),
        'evolution.protection.acc_drop_pause_epochs': int,
        'evolution.protection.nan_early_stop': bool,
        'evolution.protection.evolution_patience': int,
        'evolution.protection.min_filters': int,
        'evolution.protection.evolve_stem': bool,
        'evolution.protection.evolve_fc': bool,
    }
    
    # 取值范围定义 (min, max)
    RANGE_RULES = {
        'training.epochs': (1, 10000),
        'training.optimizer.lr': (0, 10),
        'data.batch_size': (1, 1024),
        'data.num_classes': (2, 1000),
        'evolution.budget_targeted.target_filter_ratio': (0, 1),
        'evolution.budget_targeted.target_prune_intensity': (0, 1),
        'evolution.pruning.connection_ratio': (0, 1),
        'evolution.pruning.filter_ratio': (0, 1),
        'evolution.growth.connection_ratio': (0, 1),
        'evolution.growth.filter_ratio': (0, 1),
        'evolution.protection.max_connection_sparsity': (0, 1),
        'evolution.protection.max_filter_sparsity': (0, 1),
        'evolution.protection.acc_drop_threshold': (0, 1),
        'evolution.protection.acc_drop_pause_epochs': (0, 10000),
        'evolution.protection.evolution_patience': (0, 10000),
        'evolution.protection.min_filters': (1, 100000),
    }
    
    def __init__(self, strict: bool = False):
        """
        初始化验证器
        
        Args:
            strict: 是否严格模式（警告也视为错误）
        """
        self.strict = strict
    
    def validate(self, config: Dict[str, Any]) -> List[ValidationResult]:
        """
        验证配置
        
        Args:
            config: 配置字典
            
        Returns:
            验证结果列表
            
        Raises:
            ValueError: 严格模式下存在错误或警告时抛出
        """
        results = []
        
        # 1. 必填字段检查
        results.extend(self._check_required(config))
        
        # 2. 类型检查
        results.extend(self._check_types(config))
        
        # 3. 取值范围检查
        results.extend(self._check_ranges(config))
        
        # 4. 依赖关系检查
        results.extend(self._check_dependencies(config))
        
        # 5. 逻辑一致性检查
        results.extend(self._check_consistency(config))
        
        # 默认返回结构化结果，便于 HPO 等流程把错误写入审计；严格模式才抛异常。
        errors = [r for r in results if r.level == ValidationLevel.ERROR]
        warnings = [r for r in results if r.level == ValidationLevel.WARNING]

        if self.strict and (errors or warnings):
            error_msgs = [f"[{r.level.value}] {r.path}: {r.message}" for r in errors + warnings]
            raise ValueError("配置验证失败:\n" + "\n".join(error_msgs))

        return results
    
    def _check_required(self, config: Dict) -> List[ValidationResult]:
        """检查必填字段"""
        results = []
        
        for field in self.REQUIRED_FIELDS:
            value = self._get_nested(config, field)
            if value is None:
                results.append(ValidationResult(
                    level=ValidationLevel.ERROR,
                    path=field,
                    message=f"必填字段缺失",
                    suggestion=f"请在配置中添加 {field}"
                ))
        
        return results
    
    def _check_types(self, config: Dict) -> List[ValidationResult]:
        """检查字段类型"""
        results = []
        
        for field, expected_type in self.TYPE_RULES.items():
            value = self._get_nested(config, field)
            if value is not None and not isinstance(value, expected_type):
                results.append(ValidationResult(
                    level=ValidationLevel.ERROR,
                    path=field,
                    message=f"类型错误: 期望 {expected_type}, 实际 {type(value).__name__}",
                    suggestion=f"请将 {field} 修改为 {expected_type} 类型"
                ))
        
        return results
    
    def _check_ranges(self, config: Dict) -> List[ValidationResult]:
        """检查取值范围"""
        results = []
        
        for field, (min_val, max_val) in self.RANGE_RULES.items():
            value = self._get_nested(config, field)
            if value is not None and isinstance(value, (int, float)):
                if value < min_val or value > max_val:
                    # 剪枝/保护比例越界会直接改变结构手术语义，应作为硬错误而非普通建议。
                    hard_error_prefixes = ('evolution.', 'training.epochs', 'data.batch_size', 'data.num_classes')
                    results.append(ValidationResult(
                        level=ValidationLevel.ERROR if field.startswith(hard_error_prefixes) else ValidationLevel.WARNING,
                        path=field,
                        message=f"取值 {value} 超出允许范围 [{min_val}, {max_val}]",
                        suggestion=f"请检查 {field} 的值是否合理"
                    ))
        
        return results
    
    def _check_dependencies(self, config: Dict) -> List[ValidationResult]:
        """检查依赖关系"""
        results = []
        
        # 定向灭活依赖检查（target_filter_ratio > 0 时自动启用）
        target_ratio = self._get_nested(config, 'evolution.budget_targeted.target_filter_ratio')
        if target_ratio and target_ratio > 0:
            # 需要启用进化
            evolution_enabled = self._get_nested(config, 'evolution.enabled')
            if evolution_enabled is False:
                results.append(ValidationResult(
                    level=ValidationLevel.ERROR,
                    path='evolution.budget_targeted.target_filter_ratio',
                    message="定向灭活需要启用进化 (evolution.enabled=true)",
                    suggestion="设置 evolution.enabled=true 或将 target_filter_ratio 设为 0"
                ))
            
            # 需要启用被动死亡
            passive_death = self._get_nested(config, 'evolution.passive_death.enabled')
            if passive_death is False:
                results.append(ValidationResult(
                    level=ValidationLevel.WARNING,
                    path='evolution.passive_death.enabled',
                    message="定向灭活需要启用被动死亡机制",
                    suggestion="设置 evolution.passive_death.enabled=true"
                ))
        
        return results
    
    def _check_consistency(self, config: Dict) -> List[ValidationResult]:
        """检查逻辑一致性"""
        results = []
        
        # 学习率检查
        lr = self._get_nested(config, 'training.optimizer.lr')
        if lr and lr > 0.1:
            results.append(ValidationResult(
                level=ValidationLevel.WARNING,
                path='training.optimizer.lr',
                message=f"学习率 {lr} 较大，可能导致训练不稳定",
                suggestion="建议学习率设置在 0.0001-0.01 之间"
            ))
        
        # batch_size 与 GPU 显存
        batch_size = self._get_nested(config, 'data.batch_size')
        if batch_size and batch_size > 64:
            results.append(ValidationResult(
                level=ValidationLevel.INFO,
                path='data.batch_size',
                message=f"batch_size={batch_size} 较大，请确保GPU显存足够",
                suggestion="如果出现OOM，请减小batch_size"
            ))
        
        # 进化参数检查
        conn_prune = self._get_nested(config, 'evolution.pruning.connection_ratio')
        conn_grow = self._get_nested(config, 'evolution.growth.connection_ratio')
        if conn_prune and conn_grow:
            if conn_prune > 0.2 and conn_grow < conn_prune * 0.3:
                results.append(ValidationResult(
                    level=ValidationLevel.WARNING,
                    path='evolution.pruning.connection_ratio',
                    message=f"剪枝率 {conn_prune} 较高但生长率 {conn_grow} 较低",
                    suggestion="可能导致模型容量持续下降，建议增加生长率"
                ))
        
        return results
    
    def _get_nested(self, config: Dict, path: str) -> Any:
        """
        获取嵌套配置值
        
        Args:
            config: 配置字典
            path: 路径，如 'training.epochs'
            
        Returns:
            配置值，不存在返回 None
        """
        keys = path.split('.')
        current = config
        
        for key in keys:
            if not isinstance(current, dict) or key not in current:
                return None
            current = current[key]
        
        return current
    
    def print_results(self, results: List[ValidationResult]):
        """打印验证结果"""
        if not results:
            print("[OK] Config validation passed")
            return
        
        errors = [r for r in results if r.level == ValidationLevel.ERROR]
        warnings = [r for r in results if r.level == ValidationLevel.WARNING]
        infos = [r for r in results if r.level == ValidationLevel.INFO]
        
        if errors:
            print(f"\n[ERROR] ({len(errors)}):")
            for r in errors:
                print(f"  [{r.path}] {r.message}")
                if r.suggestion:
                    print(f"    -> {r.suggestion}")
        
        if warnings:
            print(f"\n[WARN] ({len(warnings)}):")
            for r in warnings:
                print(f"  [{r.path}] {r.message}")
                if r.suggestion:
                    print(f"    -> {r.suggestion}")
        
        if infos:
            print(f"\n[INFO] ({len(infos)}):")
            for r in infos:
                print(f"  [{r.path}] {r.message}")


if __name__ == '__main__':
    # 测试代码
    validator = ConfigValidator()
    
    # 测试配置
    test_config = {
        'experiment': {
            'name': 'test_experiment',
            'seed': 42,
        },
        'training': {
            'epochs': 100,
            'optimizer': {
                'lr': 0.001,
                'weight_decay': 0.0001,
            },
        },
        'model': {
            'type': 'DPPHybridResNet50',
        },
        'data': {
            'batch_size': 32,
            'num_classes': 3,
        },
        'evolution': {
            'enabled': True,
            'budget_targeted': {
                'target_filter_ratio': 0.05,
                'target_prune_intensity': 0.9,
            },
            'pruning': {
                'connection_ratio': 0.1,
                'filter_ratio': 0.0,
            },
            'growth': {
                'connection_ratio': 0.05,
                'filter_ratio': 0.05,
            },
        },
    }
    
    print("配置验证测试:")
    results = validator.validate(test_config)
    validator.print_results(results)

