"""
BranchConfig单元测试

测试BranchConfig数据类的所有功能：
- 参数验证
- YAML序列化/反序列化
- 默认值设置
- 边界条件处理

作者：DengLinWarehouse
创建日期：2025-10-09
"""

import pytest
import tempfile
import sys
import os

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from life_NN.models.branch_module import BranchConfig


class TestBranchConfigBasic:
    """基础功能测试"""
    
    def test_default_initialization(self):
        """测试默认初始化"""
        config = BranchConfig()
        
        # 验证默认值
        assert config.birth_life_value == 3.0
        assert config.death_threshold == 0.5
        assert config.life_decay == 0.002
        assert config.warmup_steps == 500
        assert config.fusion_method == 'addition'
        
        # 验证自动生成的branch_id
        assert config.branch_id.startswith('branch_')
        assert len(config.branch_id) == len('branch_') + 8  # UUID hex[:8]
    
    def test_custom_initialization(self):
        """测试自定义初始化"""
        config = BranchConfig(
            branch_id="test_branch_001",
            birth_life_value=5.0,
            warmup_steps=1000
        )
        
        assert config.branch_id == "test_branch_001"
        assert config.birth_life_value == 5.0
        assert config.warmup_steps == 1000
        # 其他参数使用默认值
        assert config.death_threshold == 0.5


class TestBranchConfigValidation:
    """参数验证测试"""
    
    def test_valid_config(self):
        """测试合法配置"""
        config = BranchConfig(
            birth_life_value=5.0,
            death_threshold=0.3,
            life_decay=0.001
        )
        # 初始化时自动验证，不抛出异常即为通过
        assert config is not None
    
    def test_invalid_life_value_order(self):
        """测试生命值顺序不合法"""
        with pytest.raises(ValueError, match="生命值参数不合法"):
            BranchConfig(
                life_min=1.0,
                birth_life_value=0.5,  # < life_min
                life_max=10.0
            )
    
    def test_invalid_life_value_range(self):
        """测试生命值超出范围"""
        with pytest.raises(ValueError, match="生命值参数不合法"):
            BranchConfig(birth_life_value=15.0)  # > 10
    
    def test_invalid_death_threshold(self):
        """测试死亡阈值不合法"""
        with pytest.raises(ValueError, match="死亡阈值不合法"):
            BranchConfig(
                death_threshold=-0.1  # < 0
            )
    
    def test_invalid_life_decay(self):
        """测试衰减率超出范围"""
        with pytest.raises(ValueError, match="生命衰减率不合法"):
            BranchConfig(life_decay=1.5)  # > 1
    
    def test_invalid_importance_alpha(self):
        """测试重要性增益系数不合法"""
        with pytest.raises(ValueError, match="重要性增益系数必须 >= 0"):
            BranchConfig(importance_alpha=-0.1)
    
    def test_invalid_fusion_method(self):
        """测试不支持的融合方法"""
        with pytest.raises(ValueError, match="融合方法.*不支持"):
            BranchConfig(fusion_method='invalid_method')
    
    def test_invalid_importance_weights_mismatch(self):
        """测试重要性方法与权重数量不匹配"""
        with pytest.raises(ValueError, match="重要性方法数量.*不匹配"):
            BranchConfig(
                importance_methods=['gradient', 'fisher'],
                importance_weights=[0.3, 0.25, 0.15]  # 3个权重但只有2个方法
            )
    
    def test_invalid_importance_method(self):
        """测试不支持的重要性评估方法"""
        with pytest.raises(ValueError, match="重要性评估方法.*不支持"):
            BranchConfig(
                importance_methods=['invalid_method'],
                importance_weights=[1.0]
            )
    
    def test_negative_warmup_steps(self):
        """测试负数预热步数"""
        with pytest.raises(ValueError, match="预热步数必须 > 0"):
            BranchConfig(warmup_steps=-100)


class TestBranchConfigSerialization:
    """序列化测试"""
    
    def test_to_dict(self):
        """测试转换为字典"""
        config = BranchConfig(
            branch_id="test_001",
            birth_life_value=4.0
        )
        
        config_dict = config.to_dict()
        
        assert isinstance(config_dict, dict)
        assert config_dict['branch_id'] == "test_001"
        assert config_dict['birth_life_value'] == 4.0
        assert 'warmup_steps' in config_dict
    
    def test_from_dict(self):
        """测试从字典创建"""
        config_dict = {
            'branch_id': 'test_002',
            'birth_life_value': 5.0,
            'warmup_steps': 800,
            'life_decay': 0.001
        }
        
        config = BranchConfig.from_dict(config_dict)
        
        assert config.branch_id == 'test_002'
        assert config.birth_life_value == 5.0
        assert config.warmup_steps == 800
    
    def test_yaml_roundtrip(self):
        """测试YAML序列化和反序列化"""
        original_config = BranchConfig(
            branch_id="yaml_test",
            birth_life_value=4.5,
            warmup_steps=600,
            importance_methods=['gradient', 'fisher'],
            importance_weights=[0.6, 0.4]
        )
        
        # 创建临时文件
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            temp_file = f.name
        
        try:
            # 保存到YAML
            original_config.to_yaml(temp_file)
            
            # 从YAML加载
            loaded_config = BranchConfig.from_yaml(temp_file)
            
            # 验证一致性
            assert loaded_config.branch_id == original_config.branch_id
            assert loaded_config.birth_life_value == original_config.birth_life_value
            assert loaded_config.warmup_steps == original_config.warmup_steps
            assert loaded_config.importance_methods == original_config.importance_methods
            assert loaded_config.importance_weights == original_config.importance_weights
        
        finally:
            # 清理临时文件
            if os.path.exists(temp_file):
                os.remove(temp_file)


class TestBranchConfigEdgeCases:
    """边界情况测试"""
    
    def test_zero_life_decay(self):
        """测试零衰减率（边界值）"""
        config = BranchConfig(life_decay=0.0)
        assert config.life_decay == 0.0
    
    def test_max_life_decay(self):
        """测试最大衰减率（边界值）"""
        config = BranchConfig(life_decay=1.0)
        assert config.life_decay == 1.0
    
    def test_zero_competition_lambda(self):
        """测试零竞争强度（允许）"""
        config = BranchConfig(competition_lambda=0.0)
        assert config.competition_lambda == 0.0
    
    def test_single_importance_method(self):
        """测试单一重要性评估方法"""
        config = BranchConfig(
            importance_methods=['gradient'],
            importance_weights=[1.0]
        )
        assert len(config.importance_methods) == 1
        assert config.importance_weights[0] == 1.0


if __name__ == '__main__':
    pytest.main([__file__, '-v'])

