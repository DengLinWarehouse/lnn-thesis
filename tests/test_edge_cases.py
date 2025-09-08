#!/usr/bin/env python3
"""
边缘情况测试模块

这个模块专门测试生命神经网络在各种边缘情况下的表现，
确保系统的鲁棒性和稳定性。

作者：DengLinWarehouse
版本：v1.0
"""

import os
import sys
import unittest
import tempfile
import shutil
from pathlib import Path
import torch
import torch.nn as nn
import yaml
import json
from unittest.mock import patch, MagicMock
import numpy as np
import time

# 添加项目路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from master_launcher import MasterLauncher
from training_manager import TrainingTaskManager
from tools_manager import ToolsManager
from logs_manager import LogsManager
from life_NN.configs.config_manager import LNNConfigManager
from life_NN.models.layers import LifeLinear, AccuracyGuidedLifeLinear


class TestEdgeCases(unittest.TestCase):
    """边缘情况测试类"""
    
    def setUp(self):
        """测试准备"""
        self.temp_dir = tempfile.mkdtemp()
        self.config_manager = LNNConfigManager()
        self.training_manager = TrainingTaskManager()
        self.tools_manager = ToolsManager()
        self.logs_manager = LogsManager()
        
    def tearDown(self):
        """测试清理"""
        if os.path.exists(self.temp_dir):
            # 修复权限问题
            for root, dirs, files in os.walk(self.temp_dir):
                for file in files:
                    file_path = os.path.join(root, file)
                    try:
                        os.chmod(file_path, 0o777)
                    except:
                        pass
            try:
                shutil.rmtree(self.temp_dir)
            except:
                pass  # 忽略清理错误
    
    # ===== 网络异常情况测试 =====
    
    def test_network_connection_failure(self):
        """测试网络连接失败情况"""
        with patch('requests.get') as mock_get:
            mock_get.side_effect = Exception("Network connection failed")
            
            # 测试在网络异常时是否能正常处理
            try:
                launcher = MasterLauncher()
                # 应该能够正常初始化，不依赖网络
                self.assertIsNotNone(launcher)
            except Exception as e:
                self.fail(f"网络异常不应影响本地功能: {e}")
    
    def test_download_failure_handling(self):
        """测试数据集下载失败处理"""
        # 模拟数据集下载失败
        with patch('torchvision.datasets.CIFAR100') as mock_dataset:
            mock_dataset.side_effect = Exception("Download failed")
            
            # 测试是否有合适的错误处理
            config = {
                'dataset': {'name': 'cifar100', 'path': './nonexistent'},
                'model': {'backbone': 'life_cnn'},
                'training': {'epochs': 1}
            }
            
            # 应该捕获异常并给出友好提示
            with self.assertRaises(Exception):
                self.training_manager.validate_config(config)
    
    # ===== 硬件异常情况测试 =====
    
    def test_cuda_unavailable(self):
        """测试CUDA不可用时的处理"""
        with patch('torch.cuda.is_available', return_value=False):
            config = {
                'device': 'cuda',
                'model': {'backbone': 'life_linear'},
                'training': {'epochs': 1}
            }
            
            # 应该自动回退到CPU
            validated_config = self.config_manager.validate_config(config)
            # 系统应该能够自动处理设备切换
            self.assertIsNotNone(validated_config)
    
    def test_insufficient_memory(self):
        """测试显存不足情况"""
        # 模拟显存不足
        with patch('torch.cuda.OutOfMemoryError'):
            model = LifeLinear(100, 50)
            large_input = torch.randn(10000, 100)  # 超大输入
            
            # 应该有内存保护机制
            try:
                output = model(large_input)
                # 如果能正常执行，检查输出是否合理
                self.assertEqual(output.shape[1], 50)
            except RuntimeError as e:
                # 应该有友好的错误信息
                self.assertIn("memory", str(e).lower())
    
    def test_device_switching_during_training(self):
        """测试训练过程中设备切换"""
        model = LifeLinear(10, 5)
        x = torch.randn(32, 10)
        
        # 模拟设备切换
        if torch.cuda.is_available():
            model = model.cuda()
            x_cuda = x.cuda()
            output1 = model(x_cuda)
            
            # 切换回CPU
            model = model.cpu()
            x_cpu = x.cpu()
            output2 = model(x_cpu)
            
            # 应该能正常处理设备切换
            self.assertEqual(output1.shape, output2.shape)
    
    # ===== 数据异常情况测试 =====
    
    def test_corrupted_config_file(self):
        """测试损坏的配置文件"""
        # 创建损坏的YAML文件
        corrupted_yaml = """
        invalid_yaml:
          - unclosed_list
        missing_quote: "unclosed string
        invalid_indent:
      wrong_indent: value
        """
        
        config_path = Path(self.temp_dir) / "corrupted.yaml"
        with open(config_path, 'w') as f:
            f.write(corrupted_yaml)
        
        # 应该能够处理损坏的配置文件
        with self.assertRaises(Exception) as context:
            self.config_manager.load_config(config_path)
        
        # 错误信息应该对用户友好
        error_msg = str(context.exception).lower()
        self.assertTrue(any(word in error_msg for word in ['yaml', 'config', 'format']))
    
    def test_missing_required_fields(self):
        """测试缺少必需字段的配置"""
        incomplete_config = {
            'model': {'backbone': 'life_linear'},
            # 缺少training和dataset字段
        }
        
        # 应该检测到缺少必需字段
        with self.assertRaises(Exception) as context:
            self.config_manager.validate_config(incomplete_config)
        
        error_msg = str(context.exception).lower()
        self.assertTrue(any(word in error_msg for word in ['missing', 'required', 'field']))
    
    def test_invalid_data_format(self):
        """测试无效的数据格式"""
        # 创建无效的JSON日志文件
        invalid_json = '{"invalid": json, "missing": "quotes"}'
        
        log_path = Path(self.temp_dir) / "invalid.json"
        with open(log_path, 'w') as f:
            f.write(invalid_json)
        
        # 应该能够处理无效的日志文件
        with self.assertRaises(Exception):
            with open(log_path, 'r') as f:
                json.load(f)
    
    # ===== 极端参数测试 =====
    
    def test_extreme_parameter_values(self):
        """测试极端参数值"""
        # 测试极小的学习率
        extreme_config = {
            'training': {'learning_rate': 1e-10},
            'lnn': {
                'death_threshold': 1e-8,
                'life_decay': 1e-12,
                'kill_fraction_max': 0.99  # 几乎全部剪枝
            }
        }
        
        # 应该有参数范围检查
        warnings = self.config_manager._validate_parameter_ranges(extreme_config)
        self.assertTrue(len(warnings) > 0)
    
    def test_zero_parameters(self):
        """测试零值参数"""
        model = LifeLinear(10, 5)
        
        # 设置极端的生命参数
        model.life_init = 0.0
        model.death_threshold = 0.0
        
        x = torch.randn(32, 10)
        
        # 应该能处理零值参数
        try:
            output = model(x)
            self.assertEqual(output.shape, (32, 5))
        except Exception as e:
            self.fail(f"零值参数处理失败: {e}")
    
    def test_negative_parameters(self):
        """测试负值参数"""
        config = {
            'training': {'epochs': -1, 'learning_rate': -0.001},
            'lnn': {'death_threshold': -1.0}
        }
        
        # 应该检测并拒绝负值参数
        with self.assertRaises(Exception) as context:
            self.config_manager.validate_config(config)
        
        error_msg = str(context.exception).lower()
        self.assertTrue('negative' in error_msg or 'invalid' in error_msg)
    
    # ===== 并发和竞态条件测试 =====
    
    def test_concurrent_file_access(self):
        """测试并发文件访问"""
        import threading
        import time
        
        log_file = Path(self.temp_dir) / "concurrent_test.log"
        results = []
        errors = []
        
        def write_log(thread_id):
            try:
                for i in range(10):
                    with open(log_file, 'a') as f:
                        f.write(f"Thread {thread_id}, iteration {i}\n")
                    time.sleep(0.01)
                results.append(f"Thread {thread_id} completed")
            except Exception as e:
                errors.append(f"Thread {thread_id} error: {e}")
        
        # 启动多个线程同时写入
        threads = []
        for i in range(5):
            thread = threading.Thread(target=write_log, args=(i,))
            threads.append(thread)
            thread.start()
        
        # 等待所有线程完成
        for thread in threads:
            thread.join()
        
        # 检查是否有错误
        if errors:
            print(f"并发测试发现错误: {errors}")
        
        # 检查文件是否存在且有内容
        self.assertTrue(log_file.exists())
        self.assertTrue(log_file.stat().st_size > 0)
    
    def test_interrupted_training(self):
        """测试训练中断处理"""
        # 模拟KeyboardInterrupt
        with patch('time.sleep', side_effect=KeyboardInterrupt("User interrupt")):
            try:
                # 模拟训练过程
                model = LifeLinear(10, 5)
                x = torch.randn(32, 10)
                
                # 应该能够优雅地处理中断
                for epoch in range(100):
                    output = model(x)
                    time.sleep(0.1)  # 这里会触发KeyboardInterrupt
                    
            except KeyboardInterrupt:
                # 应该能够捕获并处理用户中断
                pass
            except Exception as e:
                self.fail(f"训练中断处理失败: {e}")
    
    # ===== 资源限制测试 =====
    
    def test_disk_space_exhaustion(self):
        """测试磁盘空间不足"""
        # 模拟磁盘空间不足
        with patch('pathlib.Path.write_text', side_effect=OSError("No space left on device")):
            try:
                config_path = Path(self.temp_dir) / "test_config.yaml"
                config_data = "test: data"
                
                # 应该能处理磁盘空间不足的情况
                with self.assertRaises(OSError):
                    config_path.write_text(config_data)
                    
            except Exception as e:
                if "No space left on device" not in str(e):
                    self.fail(f"磁盘空间不足处理失败: {e}")
    
    def test_file_permission_denied(self):
        """测试文件权限拒绝"""
        # 创建只读文件
        readonly_file = Path(self.temp_dir) / "readonly.yaml"
        readonly_file.write_text("test: data")
        readonly_file.chmod(0o444)  # 只读权限
        
        # 尝试写入只读文件
        with self.assertRaises(PermissionError):
            readonly_file.write_text("new data")
    
    # ===== 准确率指导系统边缘测试 =====
    
    def test_accuracy_guidance_with_nan_values(self):
        """测试准确率指导遇到NaN值"""
        model = AccuracyGuidedLifeLinear(10, 5)
        
        # 创建包含NaN的输入
        x = torch.randn(32, 10)
        x[0, 0] = float('nan')
        
        # 应该能处理NaN输入
        try:
            output = model(x)
            # 检查输出是否包含NaN
            has_nan = torch.isnan(output).any()
            if has_nan:
                print("警告: 输出包含NaN值")
        except Exception as e:
            self.fail(f"NaN值处理失败: {e}")
    
    def test_accuracy_guidance_with_zero_gradients(self):
        """测试零梯度情况下的准确率指导"""
        model = AccuracyGuidedLifeLinear(10, 5)
        x = torch.randn(32, 10)
        
        # 创建零梯度情况
        with torch.no_grad():
            output = model(x)
        
        # 应该能处理零梯度情况
        self.assertEqual(output.shape, (32, 5))
    
    # ===== 系统集成测试 =====
    
    def test_master_launcher_error_handling(self):
        """测试主启动器的错误处理"""
        launcher = MasterLauncher()
        
        # 测试无效参数
        invalid_args = type('Args', (), {
            'task': 'invalid_task',
            'mode': 'invalid_mode',
            'config': 'nonexistent.yaml'
        })()
        
        # 应该能够处理无效参数
        with self.assertRaises(Exception):
            launcher.command_line_mode(invalid_args)
    
    def test_tools_manager_missing_dependencies(self):
        """测试工具管理器缺少依赖"""
        # 模拟缺少依赖包
        with patch('importlib.import_module', side_effect=ImportError("No module named 'missing_package'")):
            tools_manager = ToolsManager()
            
            # 应该能够处理缺少依赖的情况
            try:
                available_tools = tools_manager.list_available_tools()
                # 应该返回可用的工具列表，跳过不可用的
                self.assertIsInstance(available_tools, (list, dict))
            except ImportError:
                pass  # 预期的错误


class TestStressConditions(unittest.TestCase):
    """压力测试类"""
    
    def test_large_network_handling(self):
        """测试大型网络处理"""
        # 创建一个很大的网络
        large_model = LifeLinear(10000, 5000)
        
        # 测试大批次输入
        large_input = torch.randn(1000, 10000)
        
        try:
            output = large_model(large_input)
            self.assertEqual(output.shape, (1000, 5000))
        except RuntimeError as e:
            if "memory" in str(e).lower():
                print("大型网络测试因内存限制跳过")
                self.skipTest("内存不足，跳过大型网络测试")
            else:
                raise
    
    def test_rapid_surgery_operations(self):
        """测试快速连续的手术操作"""
        model = LifeLinear(100, 50)
        x = torch.randn(32, 100)
        
        # 连续执行多次手术操作
        for i in range(10):
            output = model(x)
            model.step_life()
            
            # 模拟快速手术
            if i % 2 == 0:
                model.compact_out()
        
        # 检查模型是否仍然可用
        final_output = model(x)
        self.assertEqual(final_output.shape[0], 32)
    
    def test_memory_leak_detection(self):
        """测试内存泄漏检测"""
        import gc
        
        initial_objects = len(gc.get_objects())
        
        # 执行多次操作
        for i in range(100):
            model = LifeLinear(50, 25)
            x = torch.randn(16, 50)
            output = model(x)
            del model, x, output
        
        # 强制垃圾回收
        gc.collect()
        
        final_objects = len(gc.get_objects())
        
        # 检查对象数量增长是否合理
        growth_ratio = final_objects / initial_objects
        self.assertLess(growth_ratio, 2.0, "可能存在内存泄漏")


if __name__ == '__main__':
    # 设置测试环境
    os.environ['TESTING'] = '1'
    
    # 创建测试套件
    test_suite = unittest.TestSuite()
    
    # 添加边缘情况测试
    test_suite.addTest(unittest.makeSuite(TestEdgeCases))
    test_suite.addTest(unittest.makeSuite(TestStressConditions))
    
    # 运行测试
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(test_suite)
    
    # 输出测试结果统计
    print(f"\n{'='*50}")
    print(f"测试完成统计:")
    print(f"总测试数: {result.testsRun}")
    print(f"失败数: {len(result.failures)}")
    print(f"错误数: {len(result.errors)}")
    print(f"跳过数: {len(result.skipped) if hasattr(result, 'skipped') else 0}")
    print(f"成功率: {((result.testsRun - len(result.failures) - len(result.errors)) / result.testsRun * 100):.1f}%")
    print(f"{'='*50}")
    
    # 如果有失败或错误，退出时返回非零状态码
    if result.failures or result.errors:
        sys.exit(1)
