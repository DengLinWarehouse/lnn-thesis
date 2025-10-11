"""
LifeLinear核心算法单元测试

测试生命线性层的所有核心功能：
1. 基础前向传播
2. 生命值更新机制
3. 神经元压缩(compact)
4. 神经元再生(regrow)
5. 重要性计算
"""
import pytest
import torch
import torch.nn as nn

from life_NN.models.layers.life_linear import LifeLinear


class TestLifeLinearBasics:
    """测试LifeLinear基础功能"""
    
    def test_init(self, life_config):
        """测试初始化"""
        layer = LifeLinear(10, 20, **life_config)
        
        assert layer.in_features == 10
        assert layer.out_features == 20
        assert layer.weight.shape == (20, 10)
        assert layer.life.shape == (20,)
        assert torch.all(layer.life == 1.0)  # 初始生命值
        assert torch.all(layer.alive_mask == True)  # 所有神经元初始存活
    
    def test_forward_shape(self, life_config, sample_batch):
        """测试前向传播输出形状"""
        layer = LifeLinear(10, 20, **life_config)
        output = layer(sample_batch)
        
        assert output.shape == (4, 20)  # batch_size=4, out_features=20
    
    def test_forward_with_dead_neurons(self, life_config, sample_batch):
        """测试死亡神经元的输出屏蔽"""
        layer = LifeLinear(10, 20, **life_config)
        
        # 手动设置一半神经元死亡
        layer.alive_mask[:10] = False
        
        output = layer(sample_batch)
        
        # 检查死亡神经元的输出被屏蔽为0
        assert torch.allclose(output[:, :10], torch.zeros_like(output[:, :10]))
        # 检查存活神经元有输出
        assert not torch.allclose(output[:, 10:], torch.zeros_like(output[:, 10:]))
    
    def test_training_mode_updates_ema(self, life_config, sample_batch):
        """测试训练模式下EMA统计量更新"""
        layer = LifeLinear(10, 20, **life_config)
        layer.train()
        
        initial_ema = layer.ema_input_magnitude.clone()
        
        # 前向传播
        _ = layer(sample_batch)
        
        # EMA应该被更新
        assert not torch.allclose(layer.ema_input_magnitude, initial_ema)


class TestLifeValueUpdates:
    """测试生命值更新机制"""
    
    def test_step_life_basic(self, life_config):
        """测试基础生命值更新"""
        layer = LifeLinear(10, 20, **life_config)
        
        # 设置初始重要性（标准化后的值）
        layer.ema_importance = torch.ones(20) * 0.5
        
        initial_life = layer.life.clone()
        
        # 执行生命值更新（当前API无参数，使用内部固定值）
        alive_indices, dead_indices = layer.step_life()
        
        # 验证生命值已更新（使用内部公式：life * (1-decay) + 0.10*clamp(u_norm, min=0) - 0.05*clamp(-u_norm, min=0)）
        # 由于所有重要性相同，u_norm为0，所以主要是自然衰减
        assert not torch.allclose(layer.life, initial_life)
        # 验证返回了活着和死亡的索引
        assert isinstance(alive_indices, torch.Tensor)
        assert isinstance(dead_indices, torch.Tensor)
    
    def test_step_life_clamping(self, life_config):
        """测试生命值边界限制"""
        layer = LifeLinear(10, 20, **life_config)
        
        # 测试下限
        layer.life = torch.zeros(20)
        layer.ema_importance = torch.zeros(20)
        layer.step_life()
        assert torch.all(layer.life >= 0.0)  # 不应低于life_min
        
        # 测试上限
        layer.life = torch.full((20,), 9.5)
        layer.ema_importance = torch.ones(20) * 10.0
        layer.step_life()
        assert torch.all(layer.life <= 10.0)  # 不应高于life_max
    
    def test_step_life_with_different_importance(self, life_config):
        """测试不同重要性导致不同生命值变化"""
        layer = LifeLinear(10, 20, **life_config)
        
        # 设置差异化的重要性：前10个高，后10个低
        layer.ema_importance[:10] = 1.0
        layer.ema_importance[10:] = 0.1
        
        layer.step_life()
        
        # 高重要性神经元生命值应该更高
        assert torch.all(layer.life[:10] > layer.life[10:])


class TestNeuronCompaction:
    """测试神经元压缩功能"""
    
    def test_compact_out_basic(self, life_config):
        """测试基础压缩功能"""
        layer = LifeLinear(10, 20, **life_config)
        
        # 设置alive_mask，保留前10个神经元（索引0-9）
        layer.alive_mask[:10] = True
        layer.alive_mask[10:] = False
        
        # 当前API无参数，自动获取alive_mask
        new_layer, kept_indices = layer.compact_out()
        
        assert new_layer.out_features == 10
        assert new_layer.weight.shape == (10, 10)
        assert new_layer.life.shape == (10,)
        assert new_layer.alive_mask.shape == (10,)
    
    def test_compact_out_preserves_weights(self, life_config):
        """测试压缩保留正确的权重"""
        layer = LifeLinear(10, 20, **life_config)
        
        original_weights = layer.weight.data.clone()
        
        # 设置alive_mask，保留偶数索引的神经元
        layer.alive_mask = torch.zeros(20, dtype=torch.bool)
        alive_indices = torch.arange(0, 20, 2)
        layer.alive_mask[alive_indices] = True
        
        # 当前API无参数，自动获取alive_mask
        new_layer, kept_indices = layer.compact_out()
        
        # 验证保留的权重正确
        assert torch.allclose(new_layer.weight, original_weights[alive_indices])
    
    def test_compact_out_updates_buffers(self, life_config):
        """测试压缩更新所有缓冲区"""
        layer = LifeLinear(10, 20, **life_config)
        
        # 设置一些初始值
        layer.life = torch.arange(20, dtype=torch.float32)
        layer.ema_importance = torch.arange(20, dtype=torch.float32) * 0.1
        
        # 设置alive_mask，保留前10个
        layer.alive_mask[:10] = True
        layer.alive_mask[10:] = False
        
        # 当前API无参数，自动获取alive_mask
        new_layer, kept_indices = layer.compact_out()
        
        # 验证所有缓冲区正确更新
        assert torch.allclose(new_layer.life, torch.arange(10, dtype=torch.float32))
        assert torch.allclose(new_layer.ema_importance, torch.arange(10, dtype=torch.float32) * 0.1)


class TestNeuronRegeneration:
    """测试神经元再生功能"""
    
    def test_grow_out_basic(self, life_config):
        """测试基础再生功能"""
        layer = LifeLinear(10, 20, **life_config)
        
        original_out = layer.out_features
        
        # 再生5个新神经元（当前API返回新层，不是in-place修改）
        new_layer = layer.grow_out(num_new=5, init_mode="targeted", input_bias_gamma=1.0, init_scale=1.0)
        
        assert new_layer.out_features == original_out + 5
        assert new_layer.weight.shape == (25, 10)
        assert new_layer.life.shape == (25,)
    
    def test_grow_out_initializes_life(self, life_config):
        """测试再生神经元的生命值初始化"""
        layer = LifeLinear(10, 20, **life_config)
        
        # 当前API返回新层，不是in-place修改
        new_layer = layer.grow_out(num_new=5, init_mode="targeted", input_bias_gamma=1.0, init_scale=1.0)
        
        # 新神经元应该有初始生命值
        assert torch.allclose(new_layer.life[20:], torch.ones(5) * life_config["life_init"])
    
    def test_grow_out_preserves_old_neurons(self, life_config):
        """测试再生不影响原有神经元"""
        layer = LifeLinear(10, 20, **life_config)
        
        # 设置原有神经元的生命值
        layer.life = torch.arange(20, dtype=torch.float32)
        original_life = layer.life.clone()
        original_weight = layer.weight.data.clone()
        
        # 当前API返回新层，不是in-place修改
        new_layer = layer.grow_out(num_new=5, init_mode="targeted", input_bias_gamma=1.0, init_scale=1.0)
        
        # 原有神经元的数据应该被复制到新层
        assert torch.allclose(new_layer.life[:20], original_life)
        assert torch.allclose(new_layer.weight[:20], original_weight)


class TestInputDimensionAdjustment:
    """测试输入维度调整功能"""
    
    def test_shrink_input_inplace(self, life_config):
        """测试输入维度收缩"""
        layer = LifeLinear(20, 10, **life_config)
        
        # 保留前10个输入特征
        alive_in_indices = torch.arange(10)
        layer.shrink_input_inplace(alive_in_indices)
        
        assert layer.in_features == 10
        assert layer.weight.shape == (10, 10)
        assert layer.ema_input_magnitude.shape == (10,)
    
    def test_expand_input_inplace(self, life_config):
        """测试输入维度扩展"""
        layer = LifeLinear(10, 10, **life_config)
        
        # 扩展5个输入特征
        layer.expand_input_inplace(5)
        
        assert layer.in_features == 15
        assert layer.weight.shape == (10, 15)
        assert layer.ema_input_magnitude.shape == (15,)
    
    def test_shrink_preserves_statistics(self, life_config):
        """测试收缩保留正确的统计量"""
        layer = LifeLinear(20, 10, **life_config)
        
        # 设置输入统计量
        layer.ema_input_magnitude = torch.arange(20, dtype=torch.float32)
        original_ema = layer.ema_input_magnitude.clone()
        
        # 保留偶数索引
        alive_in_indices = torch.arange(0, 20, 2)
        layer.shrink_input_inplace(alive_in_indices)
        
        # 验证保留的统计量正确
        assert torch.allclose(layer.ema_input_magnitude, original_ema[alive_in_indices])


class TestGetLNNStats:
    """测试统计信息获取"""
    
    @pytest.mark.skip(reason="get_lnn_stats()已迁移至LifeSequential，LifeLinear不再提供此方法")
    def test_get_lnn_stats_structure(self, life_config):
        """测试统计信息数据结构"""
        layer = LifeLinear(10, 20, **life_config)
        
        stats = layer.get_lnn_stats()
        
        # 验证必需字段存在
        assert "total_neurons" in stats
        assert "alive_neurons" in stats
        assert "dead_neurons" in stats
        assert "life_mean" in stats
        assert "life_std" in stats
        assert "life_min" in stats
        assert "life_max" in stats
    
    @pytest.mark.skip(reason="get_lnn_stats()已迁移至LifeSequential，LifeLinear不再提供此方法")
    def test_get_lnn_stats_values(self, life_config):
        """测试统计信息数值正确性"""
        layer = LifeLinear(10, 20, **life_config)
        
        # 设置一些神经元死亡
        layer.alive_mask[10:] = False
        layer.life[:10] = 2.0
        layer.life[10:] = 0.05  # 低于death_threshold
        
        stats = layer.get_lnn_stats()
        
        assert stats["total_neurons"] == 20
        assert stats["alive_neurons"] == 10
        assert stats["dead_neurons"] == 10
        assert stats["life_mean"] > 0
        assert stats["life_min"] >= 0


@pytest.mark.parametrize("in_dim,out_dim", [
    (10, 20),
    (50, 100),
    (100, 50),
    (128, 256),
])
def test_various_dimensions(in_dim, out_dim, life_config):
    """测试不同维度配置"""
    layer = LifeLinear(in_dim, out_dim, **life_config)
    
    batch_size = 4
    x = torch.randn(batch_size, in_dim)
    y = layer(x)
    
    assert y.shape == (batch_size, out_dim)
    assert layer.weight.shape == (out_dim, in_dim)


@pytest.mark.slow
def test_full_lifecycle_simulation(life_config):
    """测试完整生命周期模拟（慢速测试）"""
    layer = LifeLinear(100, 200, **life_config)
    
    # 模拟训练过程
    for step in range(100):
        # 前向传播
        x = torch.randn(8, 100)
        y = layer(x)
        
        # 模拟反向传播（设置重要性）
        layer.ema_importance = torch.rand(layer.out_features) * 0.5
        
        # 更新生命值（当前API无参数）
        alive_indices, dead_indices = layer.step_life()
        
        # 每10步执行一次手术
        if step % 10 == 0 and step > 0:
            # 检查是否有神经元死亡
            if dead_indices.numel() > 0:
                # 当前API的compact_out()无参数，返回新层和保留索引
                new_layer, kept_indices = layer.compact_out()
                # 用新层替换旧层（在实际应用中会更新模型引用）
                layer = new_layer
            
            # 随机再生一些神经元（grow_out返回新层）
            if layer.out_features < 180:
                layer = layer.grow_out(num_new=10, init_mode="targeted", input_bias_gamma=1.0, init_scale=1.0)
    
    # 验证网络仍然可用
    final_output = layer(torch.randn(4, layer.in_features))
    assert final_output.shape[0] == 4
    assert not torch.isnan(final_output).any()

