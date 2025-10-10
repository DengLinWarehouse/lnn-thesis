"""
分支进化配置解析器

从YAML配置文件读取分支进化参数，创建BranchConfig对象。

功能：
- 读取master_config.yaml中的branch_evolution配置
- 验证配置完整性和合法性
- 创建BranchConfig对象
- 提供配置模板生成

作者：DengLinWarehouse
创建日期：2025-10-09
版本：1.0
"""

import yaml
import sys
import os
from typing import Dict, Any, Optional, List
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from life_NN.models.branch_module import BranchConfig


class BranchConfigParser:
    """
    分支进化配置解析器
    
    用法示例：
        >>> parser = BranchConfigParser()
        >>> config = parser.parse_from_master_config()
        >>> branch_config = parser.create_branch_config(config, branch_id="branch_001")
    """
    
    def __init__(self, master_config_path: str = "config/master_config.yaml"):
        """
        初始化解析器
        
        参数：
            master_config_path: master_config.yaml的路径
        """
        self.master_config_path = master_config_path
        self._cached_config = None
    
    def parse_from_master_config(self) -> Dict[str, Any]:
        """
        从master_config.yaml读取分支进化配置
        
        返回：
            Dict: 分支进化配置字典
        
        异常：
            FileNotFoundError: 配置文件不存在
            KeyError: 缺少必需的配置项
            ValueError: 配置值不合法
        """
        if self._cached_config is not None:
            return self._cached_config
        
        # 读取YAML文件
        if not os.path.exists(self.master_config_path):
            raise FileNotFoundError(f"配置文件不存在: {self.master_config_path}")
        
        with open(self.master_config_path, 'r', encoding='utf-8') as f:
            master_config = yaml.safe_load(f)
        
        # 提取branch_evolution配置
        if 'defaults' not in master_config:
            raise KeyError("master_config.yaml缺少'defaults'配置段")
        
        if 'branch_evolution' not in master_config['defaults']:
            raise KeyError("master_config.yaml缺少'defaults.branch_evolution'配置段")
        
        branch_config = master_config['defaults']['branch_evolution']
        
        # 验证配置完整性
        self._validate_config(branch_config)
        
        self._cached_config = branch_config
        return branch_config
    
    def _validate_config(self, config: Dict[str, Any]) -> None:
        """
        验证配置完整性和合法性
        
        参数：
            config: 配置字典
        
        异常：
            KeyError: 缺少必需配置项
            ValueError: 配置值不合法
        """
        required_sections = ['life', 'dynamics', 'importance', 'fusion', 
                           'redundancy', 'growth_triggers', 'death_triggers',
                           'cooldown', 'takeover', 'structure_hints']
        
        for section in required_sections:
            if section not in config:
                raise KeyError(f"分支进化配置缺少'{section}'段")
        
        # 验证重要性评估方法和权重匹配
        methods = config['importance']['methods']
        weights = config['importance']['weights']
        
        if len(methods) != len(weights):
            raise ValueError(
                f"重要性评估方法数量({len(methods)})与权重数量({len(weights)})不匹配"
            )
        
        # 验证数值范围
        life_config = config['life']
        if not (life_config['life_min'] <= life_config['birth_life_value'] <= life_config['life_max']):
            raise ValueError(
                f"生命值参数不合法: life_min={life_config['life_min']}, "
                f"birth_life_value={life_config['birth_life_value']}, "
                f"life_max={life_config['life_max']}"
            )
    
    def create_branch_config(self, 
                           config: Optional[Dict[str, Any]] = None,
                           branch_id: Optional[str] = None,
                           **overrides) -> BranchConfig:
        """
        创建BranchConfig对象
        
        参数：
            config: 配置字典，如果为None则从master_config读取
            branch_id: 分支ID，如果为None则自动生成
            **overrides: 覆盖的配置参数
        
        返回：
            BranchConfig: 分支配置对象
        """
        if config is None:
            config = self.parse_from_master_config()
        
        # 提取各个配置段
        life_config = config['life']
        dynamics_config = config['dynamics']
        importance_config = config['importance']
        fusion_config = config['fusion']
        redundancy_config = config['redundancy']
        
        # 构建BranchConfig参数
        branch_params = {
            'branch_id': branch_id,  # 如果为None，BranchConfig会自动生成
            'birth_life_value': life_config['birth_life_value'],
            'death_threshold': life_config['death_threshold'],
            'life_decay': life_config['life_decay'],
            'life_min': life_config['life_min'],
            'life_max': life_config['life_max'],
            'importance_alpha': dynamics_config['importance_alpha'],
            'metabolism_gamma': dynamics_config['metabolism_gamma'],
            'competition_lambda': dynamics_config['competition_lambda'],
            'importance_methods': importance_config['methods'],
            'importance_weights': importance_config['weights'],
            'ema_alpha': importance_config['ema_alpha'],
            'fusion_method': fusion_config['method'],
            'warmup_steps': fusion_config['warmup_steps'],
            'adaptive_weights': fusion_config['adaptive_weight'],  # 注意：这里是adaptive_weights（复数）
            'redundancy_threshold': redundancy_config['threshold'],
            'redundancy_check_interval': redundancy_config['check_interval'],
        }
        
        # 应用覆盖参数
        branch_params.update(overrides)
        
        return BranchConfig(**branch_params)
    
    def get_manager_params(self, config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        获取BranchManager的初始化参数
        
        参数：
            config: 配置字典，如果为None则从master_config读取
        
        返回：
            Dict: BranchManager初始化参数
        """
        if config is None:
            config = self.parse_from_master_config()
        
        cooldown_config = config['cooldown']
        takeover_config = config['takeover']
        
        return {
            'max_branches': config['max_branches'],
            'growth_cooldown': cooldown_config['growth_cooldown'],
            'death_cooldown': cooldown_config['death_cooldown'],
            'enable_takeover': takeover_config['enabled'],
            'takeover_health_threshold': takeover_config['health_threshold'],
            'takeover_advantage_margin': takeover_config['advantage_margin'],
        }
    
    def get_evolution_params(self, config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        获取分支进化的运行参数
        
        参数：
            config: 配置字典，如果为None则从master_config读取
        
        返回：
            Dict: 分支进化运行参数
        """
        if config is None:
            config = self.parse_from_master_config()
        
        growth_triggers = config['growth_triggers']
        death_triggers = config['death_triggers']
        
        return {
            'enabled': config['enabled'],
            'evolution_interval': config['evolution_interval'],
            'growth_triggers': growth_triggers,
            'death_triggers': death_triggers,
            'structure_hints': config['structure_hints'],
        }
    
    def is_enabled(self, config: Optional[Dict[str, Any]] = None) -> bool:
        """
        检查分支进化是否启用
        
        参数：
            config: 配置字典，如果为None则从master_config读取
        
        返回：
            bool: 是否启用分支进化
        """
        if config is None:
            config = self.parse_from_master_config()
        
        return config.get('enabled', False)
    
    @staticmethod
    def generate_template_config() -> Dict[str, Any]:
        """
        生成分支进化配置模板
        
        返回：
            Dict: 配置模板
        """
        return {
            'enabled': False,
            'max_branches': 3,
            'evolution_interval': 200,
            'life': {
                'birth_life_value': 3.0,
                'death_threshold': 0.5,
                'life_decay': 0.05,
                'life_min': 0.0,
                'life_max': 10.0,
            },
            'dynamics': {
                'importance_alpha': 0.2,
                'metabolism_gamma': 0.01,
                'competition_lambda': 0.1,
            },
            'importance': {
                'methods': ['gradient', 'fisher', 'activation'],
                'weights': [0.4, 0.3, 0.3],
                'ema_alpha': 0.9,
            },
            'fusion': {
                'method': 'addition',
                'warmup_steps': 100,
                'adaptive_weight': True,
            },
            'redundancy': {
                'threshold': 0.9,
                'check_interval': 50,
                'method': 'shadow_output',
            },
            'growth_triggers': {
                'gradient_health_threshold': 0.3,
                'information_bottleneck': True,
                'capacity_saturation': 0.95,
                'loss_stagnation_steps': 10,
                'urgency_threshold': 0.2,
            },
            'death_triggers': {
                'life_value_check': True,
                'low_importance_check': True,
                'low_importance_threshold': 0.1,
                'redundancy_check': True,
            },
            'cooldown': {
                'growth_cooldown': 200,
                'death_cooldown': 100,
            },
            'takeover': {
                'enabled': True,
                'health_threshold': 0.3,
                'advantage_margin': 0.15,
            },
            'structure_hints': {
                'conv_residual': {
                    'hidden_dim_ratio': 0.5,
                    'depth': 2,
                    'activation': 'relu',
                },
                'mlp_branch': {
                    'hidden_dim_ratio': 0.75,
                    'depth': 3,
                    'activation': 'relu',
                    'dropout': 0.1,
                },
            },
        }
    
    def save_template(self, output_path: str = "branch_evolution_template.yaml") -> None:
        """
        保存配置模板到文件
        
        参数：
            output_path: 输出文件路径
        """
        template = self.generate_template_config()
        
        with open(output_path, 'w', encoding='utf-8') as f:
            yaml.dump(template, f, default_flow_style=False, allow_unicode=True)
        
        print(f"配置模板已保存到: {output_path}")


# 便捷函数
def load_branch_config_from_master(branch_id: Optional[str] = None, 
                                  **overrides) -> BranchConfig:
    """
    从master_config.yaml加载分支配置的便捷函数
    
    参数：
        branch_id: 分支ID
        **overrides: 覆盖的配置参数
    
    返回：
        BranchConfig: 分支配置对象
    """
    parser = BranchConfigParser()
    return parser.create_branch_config(branch_id=branch_id, **overrides)


def is_branch_evolution_enabled() -> bool:
    """
    检查分支进化是否启用的便捷函数
    
    返回：
        bool: 是否启用
    """
    try:
        parser = BranchConfigParser()
        return parser.is_enabled()
    except Exception:
        return False


if __name__ == "__main__":
    # 测试代码
    print("=" * 70)
    print("分支进化配置解析器测试")
    print("=" * 70)
    
    try:
        parser = BranchConfigParser()
        
        # 1. 读取配置
        print("\n1. 读取master_config.yaml...")
        config = parser.parse_from_master_config()
        print(f"   ✓ 配置读取成功")
        print(f"   - 是否启用: {config['enabled']}")
        print(f"   - 最大分支数: {config['max_branches']}")
        print(f"   - 进化间隔: {config['evolution_interval']}步")
        
        # 2. 创建BranchConfig
        print("\n2. 创建BranchConfig...")
        branch_config = parser.create_branch_config(branch_id="test_branch")
        print(f"   ✓ BranchConfig创建成功")
        print(f"   - 分支ID: {branch_config.branch_id}")
        print(f"   - 初始生命值: {branch_config.birth_life_value}")
        print(f"   - 融合方法: {branch_config.fusion_method}")
        
        # 3. 获取Manager参数
        print("\n3. 获取BranchManager参数...")
        manager_params = parser.get_manager_params()
        print(f"   ✓ 参数提取成功")
        print(f"   - 最大分支数: {manager_params['max_branches']}")
        print(f"   - 生长冷却期: {manager_params['growth_cooldown']}")
        print(f"   - 死亡冷却期: {manager_params['death_cooldown']}")
        
        # 4. 获取进化参数
        print("\n4. 获取分支进化参数...")
        evolution_params = parser.get_evolution_params()
        print(f"   ✓ 参数提取成功")
        print(f"   - 进化间隔: {evolution_params['evolution_interval']}")
        print(f"   - 生长触发器数: {len(evolution_params['growth_triggers'])}")
        print(f"   - 死亡触发器数: {len(evolution_params['death_triggers'])}")
        
        # 5. 测试便捷函数
        print("\n5. 测试便捷函数...")
        is_enabled = is_branch_evolution_enabled()
        print(f"   ✓ 分支进化启用状态: {is_enabled}")
        
        branch_config2 = load_branch_config_from_master(
            branch_id="test_branch_2",
            birth_life_value=5.0
        )
        print(f"   ✓ 便捷加载成功，初始生命值: {branch_config2.birth_life_value}")
        
        print("\n" + "=" * 70)
        print("✅ 所有测试通过！")
        print("=" * 70)
        
    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()

