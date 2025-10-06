"""
遗留兼容性层

这个文件提供了一个统一的兼容性层，帮助用户从旧架构平滑迁移到新架构。
它提供了自动检测、迁移建议和兼容性检查等功能。

主要功能：
1. 自动检测旧代码的使用模式
2. 提供迁移建议和指南
3. 兼容性检查和警告
4. 渐进式迁移支持

作者: DengLinWarehouse
版本: 1.0
日期: 2025年9月22日
"""

import sys
import warnings
from typing import Dict, Any, List, Optional, Callable
from pathlib import Path
import importlib.util

# 导入适配器
from .config_adapter import EnhancedConfigManagerAdapter, SimplifiedConfigManagerAdapter
from .surgery_adapter import SurgeryModuleAdapter, CoordinatorAdapter


class LegacyCompatibilityLayer:
    """
    遗留兼容性层
    
    这个类提供了一个统一的接口来管理所有的向后兼容性功能。
    它可以帮助用户识别需要迁移的代码，并提供相应的适配器。
    """
    
    def __init__(self):
        """初始化遗留兼容性层"""
        self.adapters = {}
        self.migration_warnings = []
        self.compatibility_checks = []
        
        print("🔄 遗留兼容性层初始化完成")
    
    def register_config_adapter(self, adapter_type: str = "auto") -> Any:
        """
        注册配置适配器
        
        参数说明：
            adapter_type (str): 适配器类型 ("enhanced", "simplified", "auto")
            
        返回值：
            配置适配器实例
        """
        if adapter_type == "auto":
            # 自动检测应该使用哪种适配器
            adapter_type = self._detect_config_adapter_type()
        
        if adapter_type == "enhanced":
            adapter = EnhancedConfigManagerAdapter()
            self.adapters['config'] = adapter
            print("🔄 注册增强配置管理器适配器")
        elif adapter_type == "simplified":
            adapter = SimplifiedConfigManagerAdapter()
            self.adapters['config'] = adapter
            print("🎯 注册简化配置管理器适配器")
        else:
            raise ValueError(f"不支持的配置适配器类型: {adapter_type}")
        
        return adapter
    
    def register_surgery_adapter(self) -> SurgeryModuleAdapter:
        """
        注册手术模块适配器
        
        返回值：
            SurgeryModuleAdapter: 手术模块适配器实例
        """
        adapter = SurgeryModuleAdapter()
        self.adapters['surgery'] = adapter
        print("🔧 注册手术模块适配器")
        return adapter
    
    def register_coordinator_adapter(self, coordinator_type: str = "master") -> CoordinatorAdapter:
        """
        注册协调器适配器
        
        参数说明：
            coordinator_type (str): 协调器类型
            
        返回值：
            CoordinatorAdapter: 协调器适配器实例
        """
        adapter = CoordinatorAdapter(coordinator_type)
        self.adapters[f'coordinator_{coordinator_type}'] = adapter
        print(f"👑 注册{coordinator_type}协调器适配器")
        return adapter
    
    def check_compatibility(self, project_path: Optional[Path] = None) -> Dict[str, Any]:
        """
        检查项目的兼容性状况
        
        参数说明：
            project_path (Optional[Path]): 项目路径，默认为当前目录
            
        返回值：
            Dict[str, Any]: 兼容性检查报告
        """
        if project_path is None:
            project_path = Path.cwd()
        
        print(f"🔍 检查项目兼容性: {project_path}")
        
        report = {
            'project_path': str(project_path),
            'legacy_imports': [],
            'deprecated_usage': [],
            'migration_suggestions': [],
            'compatibility_score': 0.0
        }
        
        # 扫描Python文件中的旧导入
        python_files = list(project_path.rglob("*.py"))
        legacy_patterns = [
            '# 注意：配置管理器已被删除，请使用适配器',
            '# from life_NN.configs.enhanced_config_manager import',
            '# from life_NN.configs.simplified_config_manager import',
            'from life_NN.utils.surgery import',
            'from life_NN.utils.surgery.',
        ]
        
        legacy_count = 0
        total_files = len(python_files)
        
        for py_file in python_files:
            try:
                with open(py_file, 'r', encoding='utf-8') as f:
                    content = f.read()
                    
                for pattern in legacy_patterns:
                    if pattern in content:
                        report['legacy_imports'].append({
                            'file': str(py_file.relative_to(project_path)),
                            'pattern': pattern,
                            'line_count': content.count(pattern)
                        })
                        legacy_count += 1
                        
            except Exception as e:
                print(f"⚠️ 无法读取文件 {py_file}: {e}")
        
        # 计算兼容性评分
        if total_files > 0:
            compatibility_score = max(0.0, 100.0 - (legacy_count / total_files * 100))
            report['compatibility_score'] = round(compatibility_score, 2)
        
        # 生成迁移建议
        if legacy_count > 0:
            report['migration_suggestions'] = self._generate_migration_suggestions(report['legacy_imports'])
        
        print(f"📊 兼容性检查完成，评分: {report['compatibility_score']}/100")
        return report
    
    def generate_migration_plan(self, compatibility_report: Dict[str, Any]) -> Dict[str, Any]:
        """
        生成迁移计划
        
        参数说明：
            compatibility_report (Dict[str, Any]): 兼容性检查报告
            
        返回值：
            Dict[str, Any]: 迁移计划
        """
        print("📋 生成迁移计划...")
        
        plan = {
            'migration_steps': [],
            'estimated_effort': 'low',
            'priority_order': [],
            'risk_assessment': 'low'
        }
        
        legacy_imports = compatibility_report.get('legacy_imports', [])
        
        if not legacy_imports:
            plan['migration_steps'].append({
                'step': 1,
                'description': '项目已使用新架构，无需迁移',
                'effort': 'none'
            })
            return plan
        
        # 分析迁移步骤
        config_imports = [imp for imp in legacy_imports if 'config' in imp['pattern']]
        surgery_imports = [imp for imp in legacy_imports if 'surgery' in imp['pattern']]
        
        step_num = 1
        
        if config_imports:
            plan['migration_steps'].append({
                'step': step_num,
                'description': '迁移配置管理器到统一配置服务',
                'affected_files': len(config_imports),
                'effort': 'low',
                'instructions': [
                    '1. 导入新的UnifiedConfigService',
                    '2. 替换配置管理器实例化',
                    '3. 更新配置加载方法调用',
                    '4. 测试配置加载功能'
                ]
            })
            step_num += 1
        
        if surgery_imports:
            plan['migration_steps'].append({
                'step': step_num,
                'description': '迁移手术模块到统一手术服务',
                'affected_files': len(surgery_imports),
                'effort': 'medium',
                'instructions': [
                    '1. 导入新的UnifiedSurgeryService',
                    '2. 替换手术函数调用',
                    '3. 更新协调器使用方式',
                    '4. 测试手术功能'
                ]
            })
            step_num += 1
        
        # 评估总体工作量
        total_files = len(set(imp['file'] for imp in legacy_imports))
        if total_files <= 5:
            plan['estimated_effort'] = 'low'
        elif total_files <= 15:
            plan['estimated_effort'] = 'medium'
        else:
            plan['estimated_effort'] = 'high'
        
        # 设置优先级
        plan['priority_order'] = ['配置管理器迁移', '手术模块迁移', '测试验证']
        
        print(f"✅ 迁移计划生成完成，预估工作量: {plan['estimated_effort']}")
        return plan
    
    def enable_compatibility_mode(self, strict: bool = False) -> None:
        """
        启用兼容性模式
        
        参数说明：
            strict (bool): 是否启用严格模式（会显示更多警告）
        """
        print("🔄 启用兼容性模式...")
        
        # 设置警告级别
        if strict:
            warnings.filterwarnings('always', category=DeprecationWarning)
            print("⚠️ 严格兼容性模式已启用，将显示所有弃用警告")
        else:
            warnings.filterwarnings('once', category=DeprecationWarning)
            print("🔄 标准兼容性模式已启用")
        
        # 注册默认适配器
        self.register_config_adapter("auto")
        self.register_surgery_adapter()
        self.register_coordinator_adapter("master")
        
        print("✅ 兼容性模式启用完成")
    
    def _detect_config_adapter_type(self) -> str:
        """
        自动检测应该使用哪种配置适配器
        
        返回值：
            str: 适配器类型
        """
        # 检查项目中是否存在高级配置文件
        project_root = Path.cwd()
        config_path = project_root / "life_NN" / "configs"
        
        if (config_path / "features").exists():
            print("🔍 检测到高级配置结构，使用增强适配器")
            return "enhanced"
        elif (config_path / "simplified").exists():
            print("🔍 检测到简化配置结构，使用简化适配器")
            return "simplified"
        else:
            print("🔍 未检测到特定配置结构，默认使用增强适配器")
            return "enhanced"
    
    def _generate_migration_suggestions(self, legacy_imports: List[Dict[str, Any]]) -> List[str]:
        """
        生成迁移建议
        
        参数说明：
            legacy_imports (List[Dict[str, Any]]): 遗留导入列表
            
        返回值：
            List[str]: 迁移建议列表
        """
        suggestions = []
        
        # 分析导入模式并生成建议
        config_files = [imp for imp in legacy_imports if 'config' in imp['pattern']]
        surgery_files = [imp for imp in legacy_imports if 'surgery' in imp['pattern']]
        
        if config_files:
            suggestions.append(
                "配置管理器迁移：使用 UnifiedConfigService 替代 EnhancedLNNConfigManager 和 SimplifiedConfigManager"
            )
        
        if surgery_files:
            suggestions.append(
                "手术模块迁移：使用 UnifiedSurgeryService 替代分散的手术函数和协调器"
            )
        
        suggestions.append("建议使用适配器进行渐进式迁移，确保向后兼容性")
        suggestions.append("迁移完成后运行完整测试套件验证功能正确性")
        
        return suggestions
    
    def get_migration_status(self) -> Dict[str, Any]:
        """
        获取迁移状态
        
        返回值：
            Dict[str, Any]: 迁移状态信息
        """
        return {
            'registered_adapters': list(self.adapters.keys()),
            'migration_warnings_count': len(self.migration_warnings),
            'compatibility_checks_count': len(self.compatibility_checks),
            'adapters_info': {
                name: type(adapter).__name__ 
                for name, adapter in self.adapters.items()
            }
        }


# 全局兼容性层实例
_global_compatibility_layer = None


def get_compatibility_layer() -> LegacyCompatibilityLayer:
    """
    获取全局兼容性层实例
    
    返回值：
        LegacyCompatibilityLayer: 兼容性层实例
    """
    global _global_compatibility_layer
    if _global_compatibility_layer is None:
        _global_compatibility_layer = LegacyCompatibilityLayer()
    return _global_compatibility_layer


def enable_legacy_support(strict: bool = False) -> LegacyCompatibilityLayer:
    """
    启用遗留支持的便捷函数
    
    参数说明：
        strict (bool): 是否启用严格模式
        
    返回值：
        LegacyCompatibilityLayer: 兼容性层实例
    """
    compatibility_layer = get_compatibility_layer()
    compatibility_layer.enable_compatibility_mode(strict)
    return compatibility_layer


def check_project_compatibility(project_path: Optional[Path] = None) -> Dict[str, Any]:
    """
    检查项目兼容性的便捷函数
    
    参数说明：
        project_path (Optional[Path]): 项目路径
        
    返回值：
        Dict[str, Any]: 兼容性检查报告
    """
    compatibility_layer = get_compatibility_layer()
    return compatibility_layer.check_compatibility(project_path)


def show_migration_guide():
    """显示完整的迁移指南"""
    print("🚀 生命神经网络架构迁移指南")
    print("=" * 60)
    print()
    print("📋 迁移步骤：")
    print("1. 运行兼容性检查：check_project_compatibility()")
    print("2. 启用兼容性模式：enable_legacy_support()")
    print("3. 逐步替换旧接口为新接口")
    print("4. 运行测试验证功能正确性")
    print("5. 移除适配器，完成迁移")
    print()
    print("🔧 配置管理器迁移：")
    print("  旧: EnhancedLNNConfigManager() / SimplifiedConfigManager()")
    print("  新: UnifiedConfigService()")
    print()
    print("🔧 手术模块迁移：")
    print("  旧: from life_NN.utils.surgery import ...")
    print("  新: from life_NN.services.surgery_service import UnifiedSurgeryService")
    print()
    print("📞 获取帮助：")
    print("  - 查看适配器文档：life_NN/adapters/")
    print("  - 运行测试脚本：test_architecture_refactor.py")
    print("  - 查看示例代码：examples/")
    print("=" * 60)
