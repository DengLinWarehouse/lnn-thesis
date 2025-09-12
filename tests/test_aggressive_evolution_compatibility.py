# -*- coding: utf-8 -*-
"""
激进式进化策略兼容性测试
测试新增的激进式进化功能与现有项目功能的兼容性

作者：DengLinWarehouse
版本：v1.0
"""

import unittest
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import sys
import os
import warnings

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 导入现有的生命神经网络组件
try:
    from life_NN.models.layers.life_linear import LifeLinear
    from life_NN.models.layers.life_conv import LifeConv2d
    from life_NN.models.layers.life_sequential import LifeSequential
except ImportError as e:
    print(f"警告：无法导入现有组件: {e}")

# 导入新的激进式进化组件
try:
    from life_NN.utils.surgery.enhanced_depth_adjustment import (
        AggressiveInsertionStrategy,
        TaskAdaptiveInitializer,
        EvolutionCoordinator,
        create_aggressive_evolution_system,
        create_adaptive_network_from_data
    )
    NEW_COMPONENTS_AVAILABLE = True
except ImportError as e:
    print(f"警告：无法导入新组件: {e}")
    NEW_COMPONENTS_AVAILABLE = False


class TestAggressiveEvolutionCompatibility(unittest.TestCase):
    """激进式进化策略兼容性测试类"""
    
    def setUp(self):
        """测试前的设置"""
        torch.manual_seed(42)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # 创建测试数据
        self.batch_size = 16
        self.input_dim = 10
        self.num_classes = 3
        self.num_samples = 100
        
        # 创建简单的测试数据集
        X = torch.randn(self.num_samples, self.input_dim)
        y = torch.randint(0, self.num_classes, (self.num_samples,))
        dataset = TensorDataset(X, y)
        self.train_loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)
        self.val_loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False)
    
    @unittest.skipIf(not NEW_COMPONENTS_AVAILABLE, "新组件不可用")
    def test_aggressive_insertion_strategy_basic(self):
        """测试激进式插入策略的基本功能"""
        print("🧪 测试激进式插入策略基本功能...")
        
        try:
            # 创建激进式插入策略
            strategy = AggressiveInsertionStrategy()
            
            # 创建简单网络进行测试
            network = LifeSequential([
                LifeLinear(self.input_dim, 8),
                nn.ReLU(),
                LifeLinear(8, self.num_classes)
            ])
            
            # 模拟训练指标
            training_metrics = {
                'accuracy': 0.25,  # 低准确率，应该触发救援模式
                'loss': 2.5,
                'gradient_norm': 0.005
            }
            
            # 评估网络健康状况
            health_scores = strategy.evaluate_network_health(network, training_metrics)
            
            # 验证健康评估结果
            self.assertIsInstance(health_scores, dict)
            self.assertIn('overall_health', health_scores)
            self.assertIn('accuracy_health', health_scores)
            self.assertIn('loss_health', health_scores)
            
            # 检查是否应该激活救援模式
            should_rescue = strategy.should_activate_rescue_mode(health_scores, training_metrics)
            self.assertTrue(should_rescue, "低性能网络应该触发救援模式")
            
            print("✅ 激进式插入策略基本功能测试通过")
            
        except Exception as e:
            self.fail(f"激进式插入策略测试失败: {e}")
    
    @unittest.skipIf(not NEW_COMPONENTS_AVAILABLE, "新组件不可用")
    def test_task_adaptive_initializer_basic(self):
        """测试任务自适应初始化器的基本功能"""
        print("🧪 测试任务自适应初始化器基本功能...")
        
        try:
            # 创建任务自适应初始化器
            initializer = TaskAdaptiveInitializer()
            
            # 测试复杂度分析
            complexity_analyzer = initializer.complexity_analyzer
            complexity_scores = complexity_analyzer.analyze_task_complexity(
                self.train_loader, task_type="classification", sample_size=50
            )
            
            # 验证复杂度分析结果
            self.assertIsInstance(complexity_scores, dict)
            self.assertIn('overall_complexity', complexity_scores)
            self.assertIn('complexity_level', complexity_scores)
            self.assertIn(complexity_scores['complexity_level'], ['简单', '中等', '复杂'])
            
            # 测试自适应网络初始化
            init_config = initializer.adaptive_network_initialization(
                self.train_loader, task_type="classification"
            )
            
            # 验证初始化配置
            self.assertIsInstance(init_config, dict)
            self.assertIn('complexity_analysis', init_config)
            self.assertIn('architecture_config', init_config)
            self.assertIn('evolution_config', init_config)
            
            print("✅ 任务自适应初始化器基本功能测试通过")
            
        except Exception as e:
            self.fail(f"任务自适应初始化器测试失败: {e}")
    
    @unittest.skipIf(not NEW_COMPONENTS_AVAILABLE, "新组件不可用")
    def test_evolution_coordinator_basic(self):
        """测试进化协调器的基本功能"""
        print("🧪 测试进化协调器基本功能...")
        
        try:
            # 创建进化协调器
            coordinator = EvolutionCoordinator()
            
            # 测试自适应网络创建
            network, init_config = coordinator.initialize_adaptive_network(
                self.train_loader, task_type="classification"
            )
            
            # 验证网络创建结果
            self.assertIsInstance(network, nn.Module)
            self.assertIsInstance(init_config, dict)
            
            # 测试进化步骤协调
            training_metrics = {
                'accuracy': 0.6,
                'loss': 1.2,
                'gradient_norm': 0.5
            }
            
            evolution_result = coordinator.coordinate_evolution_step(
                network, training_metrics, current_epoch=1
            )
            
            # 验证进化结果
            self.assertIsInstance(evolution_result, dict)
            self.assertIn('strategy_changed', evolution_result)
            self.assertIn('insertions_made', evolution_result)
            self.assertIn('network_modified', evolution_result)
            self.assertIn('performance_summary', evolution_result)
            
            print("✅ 进化协调器基本功能测试通过")
            
        except Exception as e:
            self.fail(f"进化协调器测试失败: {e}")
    
    @unittest.skipIf(not NEW_COMPONENTS_AVAILABLE, "新组件不可用")
    def test_convenience_functions(self):
        """测试便捷函数"""
        print("🧪 测试便捷函数...")
        
        try:
            # 测试创建激进式进化系统
            coordinator = create_aggressive_evolution_system()
            self.assertIsInstance(coordinator, EvolutionCoordinator)
            
            # 测试从数据创建自适应网络
            network, init_config = create_adaptive_network_from_data(
                self.train_loader, task_type="classification"
            )
            self.assertIsInstance(network, nn.Module)
            self.assertIsInstance(init_config, dict)
            
            print("✅ 便捷函数测试通过")
            
        except Exception as e:
            self.fail(f"便捷函数测试失败: {e}")
    
    def test_existing_components_still_work(self):
        """测试现有组件是否仍然正常工作"""
        print("🧪 测试现有组件兼容性...")
        
        try:
            # 测试LifeLinear
            life_linear = LifeLinear(self.input_dim, 8)
            x = torch.randn(self.batch_size, self.input_dim)
            output = life_linear(x)
            self.assertEqual(output.shape, (self.batch_size, 8))
            
            # 测试LifeConv2d
            life_conv = LifeConv2d(3, 16, kernel_size=3, padding=1)
            x_conv = torch.randn(self.batch_size, 3, 32, 32)
            output_conv = life_conv(x_conv)
            self.assertEqual(output_conv.shape, (self.batch_size, 16, 32, 32))
            
            # 测试LifeSequential
            life_seq = LifeSequential([
                LifeLinear(self.input_dim, 8),
                nn.ReLU(),
                LifeLinear(8, self.num_classes)
            ])
            x = torch.randn(self.batch_size, self.input_dim)
            output = life_seq(x)
            self.assertEqual(output.shape, (self.batch_size, self.num_classes))
            
            print("✅ 现有组件兼容性测试通过")
            
        except Exception as e:
            self.fail(f"现有组件兼容性测试失败: {e}")
    
    @unittest.skipIf(not NEW_COMPONENTS_AVAILABLE, "新组件不可用")
    def test_integration_with_existing_training_loop(self):
        """测试与现有训练循环的集成"""
        print("🧪 测试与现有训练循环的集成...")
        
        try:
            # 创建传统的生命神经网络
            traditional_network = LifeSequential([
                LifeLinear(self.input_dim, 8),
                nn.ReLU(),
                LifeLinear(8, self.num_classes)
            ])
            
            # 创建优化器
            optimizer = optim.Adam(traditional_network.parameters(), lr=0.01)
            criterion = nn.CrossEntropyLoss()
            
            # 创建进化协调器
            coordinator = EvolutionCoordinator()
            
            # 模拟训练循环
            for epoch in range(3):  # 只测试3个epoch
                # 训练步骤
                traditional_network.train()
                total_loss = 0
                correct = 0
                total = 0
                
                for inputs, targets in self.train_loader:
                    optimizer.zero_grad()
                    outputs = traditional_network(inputs)
                    loss = criterion(outputs, targets)
                    loss.backward()
                    optimizer.step()
                    
                    total_loss += loss.item()
                    _, predicted = torch.max(outputs.data, 1)
                    total += targets.size(0)
                    correct += (predicted == targets).sum().item()
                
                # 计算训练指标
                train_accuracy = correct / total
                avg_loss = total_loss / len(self.train_loader)
                
                training_metrics = {
                    'accuracy': train_accuracy,
                    'loss': avg_loss,
                    'gradient_norm': 1.0  # 简化
                }
                
                # 进化协调步骤
                evolution_result = coordinator.coordinate_evolution_step(
                    traditional_network, training_metrics, epoch, optimizer
                )
                
                # 验证进化结果不会破坏训练
                self.assertIsInstance(evolution_result, dict)
                
                # 验证网络仍然可以正常前向传播
                test_input = torch.randn(1, self.input_dim)
                test_output = traditional_network(test_input)
                self.assertEqual(test_output.shape[1], self.num_classes)
            
            print("✅ 与现有训练循环的集成测试通过")
            
        except Exception as e:
            self.fail(f"训练循环集成测试失败: {e}")
    
    @unittest.skipIf(not NEW_COMPONENTS_AVAILABLE, "新组件不可用")
    def test_memory_and_performance_impact(self):
        """测试内存和性能影响"""
        print("🧪 测试内存和性能影响...")
        
        try:
            import time
            import psutil
            import os
            
            # 获取初始内存使用
            process = psutil.Process(os.getpid())
            initial_memory = process.memory_info().rss / 1024 / 1024  # MB
            
            # 创建较大的网络进行测试
            large_network = LifeSequential([
                LifeLinear(100, 256),
                nn.ReLU(),
                LifeLinear(256, 128),
                nn.ReLU(),
                LifeLinear(128, 64),
                nn.ReLU(),
                LifeLinear(64, 10)
            ])
            
            # 创建进化协调器
            coordinator = EvolutionCoordinator()
            
            # 模拟多次进化步骤
            start_time = time.time()
            
            for i in range(10):
                training_metrics = {
                    'accuracy': 0.3 + i * 0.05,  # 逐渐改善的准确率
                    'loss': 2.0 - i * 0.1,
                    'gradient_norm': 0.5
                }
                
                evolution_result = coordinator.coordinate_evolution_step(
                    large_network, training_metrics, i
                )
            
            end_time = time.time()
            
            # 获取最终内存使用
            final_memory = process.memory_info().rss / 1024 / 1024  # MB
            
            # 计算性能指标
            total_time = end_time - start_time
            memory_increase = final_memory - initial_memory
            
            print(f"   总耗时: {total_time:.3f}秒")
            print(f"   内存增加: {memory_increase:.1f}MB")
            
            # 验证性能在合理范围内
            self.assertLess(total_time, 10.0, "进化步骤耗时应该在10秒内")
            self.assertLess(memory_increase, 100.0, "内存增加应该在100MB内")
            
            print("✅ 内存和性能影响测试通过")
            
        except ImportError:
            print("⚠️ psutil未安装，跳过内存测试")
        except Exception as e:
            self.fail(f"内存和性能测试失败: {e}")
    
    def test_error_handling_and_robustness(self):
        """测试错误处理和鲁棒性"""
        print("🧪 测试错误处理和鲁棒性...")
        
        try:
            if not NEW_COMPONENTS_AVAILABLE:
                print("⚠️ 新组件不可用，跳过错误处理测试")
                return
            
            # 测试无效输入的处理
            coordinator = EvolutionCoordinator()
            
            # 测试空的训练指标
            empty_metrics = {}
            network = LifeSequential([LifeLinear(10, 5)])
            
            # 这应该不会崩溃，而是优雅地处理
            evolution_result = coordinator.coordinate_evolution_step(
                network, empty_metrics, 0
            )
            self.assertIsInstance(evolution_result, dict)
            
            # 测试异常的训练指标
            invalid_metrics = {
                'accuracy': -1.0,  # 无效的准确率
                'loss': float('inf'),  # 无限大的损失
                'gradient_norm': float('nan')  # NaN梯度
            }
            
            # 这也应该不会崩溃
            evolution_result = coordinator.coordinate_evolution_step(
                network, invalid_metrics, 0
            )
            self.assertIsInstance(evolution_result, dict)
            
            print("✅ 错误处理和鲁棒性测试通过")
            
        except Exception as e:
            self.fail(f"错误处理测试失败: {e}")


class TestBackwardCompatibility(unittest.TestCase):
    """向后兼容性测试"""
    
    def test_existing_apis_unchanged(self):
        """测试现有API是否保持不变"""
        print("🧪 测试现有API向后兼容性...")
        
        try:
            # 测试LifeLinear的API
            life_linear = LifeLinear(10, 5)
            
            # 检查关键属性和方法是否存在
            self.assertTrue(hasattr(life_linear, 'life'))
            self.assertTrue(hasattr(life_linear, 'alive_mask'))
            self.assertTrue(hasattr(life_linear, 'ema_importance'))
            self.assertTrue(hasattr(life_linear, 'step_life'))
            self.assertTrue(hasattr(life_linear, 'compact_out'))
            
            # 测试LifeConv2d的API
            life_conv = LifeConv2d(3, 16, kernel_size=3)
            
            # 检查关键属性和方法是否存在
            self.assertTrue(hasattr(life_conv, 'life'))
            self.assertTrue(hasattr(life_conv, 'alive_mask'))
            self.assertTrue(hasattr(life_conv, 'ema_importance'))
            
            print("✅ 现有API向后兼容性测试通过")
            
        except Exception as e:
            self.fail(f"向后兼容性测试失败: {e}")


def run_compatibility_tests():
    """运行所有兼容性测试"""
    print("🚀 开始运行激进式进化策略兼容性测试")
    print("=" * 60)
    
    # 创建测试套件
    test_suite = unittest.TestSuite()
    
    # 添加测试用例
    test_suite.addTest(unittest.makeSuite(TestAggressiveEvolutionCompatibility))
    test_suite.addTest(unittest.makeSuite(TestBackwardCompatibility))
    
    # 运行测试
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(test_suite)
    
    # 输出测试结果摘要
    print("\n" + "=" * 60)
    print("🏁 兼容性测试完成")
    print(f"总测试数: {result.testsRun}")
    print(f"成功: {result.testsRun - len(result.failures) - len(result.errors)}")
    print(f"失败: {len(result.failures)}")
    print(f"错误: {len(result.errors)}")
    
    if result.failures:
        print("\n❌ 失败的测试:")
        for test, traceback in result.failures:
            print(f"  - {test}: {traceback}")
    
    if result.errors:
        print("\n💥 错误的测试:")
        for test, traceback in result.errors:
            print(f"  - {test}: {traceback}")
    
    # 总体评估
    if len(result.failures) == 0 and len(result.errors) == 0:
        print("\n✅ 所有兼容性测试通过！新功能与现有项目完全兼容。")
        return True
    else:
        print("\n⚠️ 发现兼容性问题，需要进一步调试和修复。")
        return False


if __name__ == "__main__":
    # 忽略一些警告
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    
    # 运行兼容性测试
    success = run_compatibility_tests()
    
    if success:
        print("\n🎉 激进式进化策略已成功集成到生命神经网络项目中！")
    else:
        print("\n🔧 需要进一步的调试和修复工作。")
    
    exit(0 if success else 1)
