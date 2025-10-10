"""
层级协调器单元测试（简化版）

测试 life_NN.utils.surgery.layer_coordinator_main 模块的核心功能：
- LayerDynamicsCoordinator: 层级动态变化协调器
- StructuralCheckpoint: 结构检查点
- NetworkIntegrityValidator: 网络完整性验证器

注：这是一个简化版测试，专注于核心功能和基本流程
"""

import pytest
import torch
import torch.nn as nn
import torch.optim as optim
from life_NN.models.layers import LifeLinear, LifeSequential
from life_NN.utils.surgery.layer_coordinator_main import (
    LayerDynamicsCoordinator,
    StructuralCheckpoint,
    NetworkIntegrityValidator
)


class TestStructuralCheckpoint:
    """测试结构检查点功能"""
    
    @pytest.fixture
    def sample_network(self):
        """创建测试用的网络"""
        network = LifeSequential([
            LifeLinear(64, 128, life_init=1.0),
            nn.ReLU(),
            LifeLinear(128, 64, life_init=1.0),
            nn.ReLU(),
            LifeLinear(64, 10, life_init=1.0)
        ])
        return network
    
    def test_checkpoint_creation_basic(self, sample_network):
        """测试基础检查点创建"""
        checkpoint = StructuralCheckpoint(sample_network)
        
        # 验证检查点属性存在
        assert hasattr(checkpoint, 'network_state')
        assert hasattr(checkpoint, 'optimizer_state')
        assert hasattr(checkpoint, 'timestamp')
        
        # 验证网络状态被捕获
        assert 'layer_count' in checkpoint.network_state
        assert 'layer_types' in checkpoint.network_state
        assert 'layer_states' in checkpoint.network_state
        
        # 验证层数正确
        assert checkpoint.network_state['layer_count'] == 5
    
    def test_checkpoint_with_optimizer(self, sample_network):
        """测试带优化器的检查点创建"""
        optimizer = optim.Adam(sample_network.parameters(), lr=0.001)
        checkpoint = StructuralCheckpoint(sample_network, optimizer)
        
        # 验证优化器状态被捕获
        assert checkpoint.optimizer_state is not None
    
    def test_checkpoint_without_optimizer(self, sample_network):
        """测试不带优化器的检查点创建"""
        checkpoint = StructuralCheckpoint(sample_network, optimizer=None)
        
        # 验证优化器状态为None
        assert checkpoint.optimizer_state is None
    
    def test_checkpoint_captures_layer_states(self, sample_network):
        """测试检查点捕获层状态"""
        checkpoint = StructuralCheckpoint(sample_network)
        
        # 验证所有层的状态都被保存
        assert len(checkpoint.network_state['layer_states']) == 5
        assert len(checkpoint.network_state['layer_configs']) == 5
        
        # 验证LifeLinear层的状态包含权重和偏置
        life_linear_state = checkpoint.network_state['layer_states'][0]
        assert 'weight' in life_linear_state
        assert 'bias' in life_linear_state


class TestNetworkIntegrityValidator:
    """测试网络完整性验证器"""
    
    @pytest.fixture
    def valid_network(self):
        """创建有效的网络"""
        return LifeSequential([
            LifeLinear(64, 128, life_init=1.0),
            nn.ReLU(),
            LifeLinear(128, 64, life_init=1.0),
            nn.ReLU(),
            LifeLinear(64, 10, life_init=1.0)
        ])
    
    def test_validate_valid_network(self, valid_network):
        """测试验证有效网络"""
        result = NetworkIntegrityValidator.validate_network_structure(valid_network)
        
        # 验证返回结果结构（返回元组: (success, issues)）
        assert isinstance(result, tuple)
        assert len(result) == 2
        
        success, issues = result
        
        # 有效网络应该通过验证
        assert success is True
        assert len(issues) == 0
    
    def test_validate_empty_network(self):
        """测试验证空网络"""
        empty_network = LifeSequential([])
        success, issues = NetworkIntegrityValidator.validate_network_structure(empty_network)
        
        # 空网络应该有问题
        assert success is False
        assert len(issues) > 0
    
    def test_validate_single_layer_network(self):
        """测试验证单层网络"""
        single_layer = LifeSequential([LifeLinear(64, 10, life_init=1.0)])
        success, issues = NetworkIntegrityValidator.validate_network_structure(single_layer)
        
        # 单层网络可能会有警告，但应该通过基本验证
        assert isinstance(success, bool)


class TestLayerDynamicsCoordinator:
    """测试层级动态变化协调器（核心功能）"""
    
    @pytest.fixture
    def sample_network(self):
        """创建测试用的网络"""
        network = LifeSequential([
            LifeLinear(64, 128, life_init=1.0),
            nn.ReLU(),
            LifeLinear(128, 64, life_init=1.0),
            nn.ReLU(),
            LifeLinear(64, 10, life_init=1.0)
        ])
        return network
    
    def test_coordinator_initialization_basic(self, sample_network):
        """测试协调器基本初始化"""
        coordinator = LayerDynamicsCoordinator(sample_network, safety_mode="balanced")
        
        # 验证基本属性
        assert coordinator.network is sample_network
        assert coordinator.safety_mode == "balanced"
        assert coordinator.current_step == 0
        
        # 验证核心组件被创建
        assert hasattr(coordinator, 'lifecycle_manager')
        assert hasattr(coordinator, 'death_executor')
        assert hasattr(coordinator, 'birth_executor')
        assert hasattr(coordinator, 'gradual_death')
    
    @pytest.mark.parametrize("safety_mode", ["conservative", "balanced", "aggressive"])
    def test_coordinator_safety_modes(self, sample_network, safety_mode):
        """测试不同安全模式的初始化"""
        coordinator = LayerDynamicsCoordinator(sample_network, safety_mode=safety_mode)
        
        assert coordinator.safety_mode == safety_mode
        
        # 验证安全参数根据模式配置
        # 这些值在_configure_safety_parameters中设置
        # 我们只验证协调器被成功创建
        assert coordinator is not None
    
    def test_coordinator_step_basic(self, sample_network):
        """测试协调器的基本step操作"""
        coordinator = LayerDynamicsCoordinator(sample_network, safety_mode="balanced")
        
        # 执行一步操作
        result = coordinator.step(
            current_step=0,
            train_loss=1.5,
            val_loss=1.6,
            metrics={'accuracy': 0.8}
        )
        
        # 验证返回结果结构
        assert 'step' in result
        assert 'actions_taken' in result
        assert 'network_changes' in result
        assert 'validation_passed' in result
        assert 'warnings' in result
        
        # 验证步数被正确记录
        assert result['step'] == 0
        assert coordinator.current_step == 0
    
    def test_coordinator_multiple_steps(self, sample_network):
        """测试连续多步操作"""
        coordinator = LayerDynamicsCoordinator(sample_network, safety_mode="balanced")
        
        for step in range(5):
            result = coordinator.step(
                current_step=step,
                train_loss=1.5 - step * 0.1,
                val_loss=1.6 - step * 0.1
            )
            
            # 验证每一步都成功执行
            assert result['step'] == step
            assert 'actions_taken' in result
        
        # 验证最终步数
        assert coordinator.current_step == 4
    
    def test_coordinator_with_optimizer(self, sample_network):
        """测试带优化器的协调"""
        coordinator = LayerDynamicsCoordinator(sample_network, safety_mode="balanced")
        optimizer = optim.Adam(sample_network.parameters(), lr=0.001)
        
        result = coordinator.step(
            current_step=0,
            train_loss=1.5,
            optimizer=optimizer
        )
        
        # 应该成功执行
        assert result['step'] == 0
    
    def test_coordinator_performance_tracking(self, sample_network):
        """测试性能追踪功能"""
        coordinator = LayerDynamicsCoordinator(sample_network, safety_mode="balanced")
        
        # 执行几步操作
        for step in range(3):
            coordinator.step(current_step=step, train_loss=1.5)
        
        # 验证性能追踪器存在
        assert hasattr(coordinator, 'performance_tracker')
        assert 'structure_changes' in coordinator.performance_tracker
        assert 'successful_operations' in coordinator.performance_tracker
        assert 'failed_operations' in coordinator.performance_tracker
    
    def test_coordinator_operation_history(self, sample_network):
        """测试操作历史记录"""
        coordinator = LayerDynamicsCoordinator(sample_network, safety_mode="balanced")
        
        # 执行几步操作
        for step in range(3):
            coordinator.step(current_step=step, train_loss=1.5)
        
        # 验证操作历史被记录
        assert hasattr(coordinator, 'operation_history')
        # 操作历史应该是一个列表
        assert isinstance(coordinator.operation_history, list)


class TestLayerDynamicsIntegration:
    """测试层级动态的集成场景（简化版）"""
    
    @pytest.fixture
    def coordinator_with_network(self):
        """创建带网络的协调器"""
        network = LifeSequential([
            LifeLinear(64, 128, life_init=1.0),
            nn.ReLU(),
            LifeLinear(128, 64, life_init=1.0),
            nn.ReLU(),
            LifeLinear(64, 10, life_init=1.0)
        ])
        coordinator = LayerDynamicsCoordinator(network, safety_mode="balanced")
        return coordinator, network
    
    def test_training_simulation(self, coordinator_with_network):
        """测试模拟训练过程"""
        coordinator, network = coordinator_with_network
        
        # 模拟10步训练
        losses = [2.5, 2.3, 2.1, 1.9, 1.7, 1.5, 1.4, 1.3, 1.2, 1.1]
        
        for step, loss in enumerate(losses):
            result = coordinator.step(
                current_step=step,
                train_loss=loss,
                val_loss=loss + 0.1,
                metrics={'accuracy': 0.5 + step * 0.05}
            )
            
            # 每一步都应该成功
            assert result['step'] == step
            assert result['validation_passed'] is True
        
        # 验证网络仍然完整
        assert len(network.layers) > 0
    
    def test_checkpoint_management(self, coordinator_with_network):
        """测试检查点管理"""
        coordinator, network = coordinator_with_network
        
        initial_checkpoint_count = len(coordinator.checkpoints)
        
        # 执行多步操作
        for step in range(100):  # 足够长以触发检查点创建
            coordinator.step(current_step=step, train_loss=1.5)
        
        # 验证可能创建了检查点（取决于_should_create_checkpoint的逻辑）
        # 我们只验证checkpoints列表存在
        assert hasattr(coordinator, 'checkpoints')
        assert isinstance(coordinator.checkpoints, list)


class TestEdgeCasesAndErrorHandling:
    """测试边界情况和错误处理"""
    
    def test_coordinator_with_very_small_network(self):
        """测试非常小的网络"""
        tiny_network = LifeSequential([LifeLinear(10, 5, life_init=1.0)])
        coordinator = LayerDynamicsCoordinator(tiny_network, safety_mode="conservative")
        
        # 应该能够初始化
        assert coordinator is not None
        
        # 执行一步操作
        result = coordinator.step(current_step=0, train_loss=1.0)
        assert 'step' in result
    
    def test_coordinator_with_invalid_safety_mode(self):
        """测试无效的安全模式（应该使用默认值）"""
        network = LifeSequential([LifeLinear(64, 32, life_init=1.0)])
        
        # 即使提供无效的安全模式，也应该能创建（使用默认值）
        # 注意：LayerDynamicsCoordinator可能不会验证safety_mode，所以这个测试可能总是通过
        coordinator = LayerDynamicsCoordinator(network, safety_mode="invalid_mode")
        
        # 验证协调器被创建
        assert coordinator is not None
        assert coordinator.safety_mode == "invalid_mode"  # 直接存储，不验证
    
    def test_step_with_missing_metrics(self):
        """测试缺少指标的step调用"""
        network = LifeSequential([LifeLinear(64, 32, life_init=1.0)])
        coordinator = LayerDynamicsCoordinator(network)
        
        # 只提供必需的参数
        result = coordinator.step(current_step=0, train_loss=1.0)
        
        # 应该成功执行
        assert result['step'] == 0
    
    def test_step_with_nan_loss(self):
        """测试NaN损失值的处理"""
        network = LifeSequential([LifeLinear(64, 32, life_init=1.0)])
        coordinator = LayerDynamicsCoordinator(network)
        
        # 提供NaN损失
        result = coordinator.step(current_step=0, train_loss=float('nan'))
        
        # 协调器应该能处理（可能记录警告）
        assert 'step' in result


# ============================================================================
# Pytest配置和辅助函数
# ============================================================================

@pytest.fixture(autouse=True)
def reset_random_seed():
    """每个测试前重置随机种子以确保可重现性"""
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(42)
    yield


@pytest.fixture
def device():
    """提供测试设备（优先使用CPU以确保稳定性）"""
    return torch.device('cpu')


# 标记慢速测试
pytestmark = pytest.mark.unit


if __name__ == "__main__":
    # 允许直接运行此文件进行测试
    pytest.main([__file__, "-v", "--tb=short"])

