#!/usr/bin/env python3
"""
集成测试模块

测试各个组件之间的集成和交互，确保整个系统能够协调工作。

作者：DengLinWarehouse
版本：v1.0
"""

import os
import sys
import unittest
import tempfile
import shutil
import subprocess
from pathlib import Path
import torch
import yaml
import json
import time

# 添加项目路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from master_launcher import MasterLauncher
from training_manager import TrainingTaskManager
from tools_manager import ToolsManager
from logs_manager import LogsManager


class TestSystemIntegration(unittest.TestCase):
    """系统集成测试类"""
    
    def setUp(self):
        """测试准备"""
        self.temp_dir = tempfile.mkdtemp()
        self.test_config = {
            'experiment': {'name': 'test_integration'},
            'dataset': {'name': 'cifar100', 'path': './dataset/CIFAR-100'},
            'model': {'backbone': 'life_linear'},
            'training': {'epochs': 2, 'learning_rate': 0.001},
            'lnn': {'death_threshold': 2.0},
            'storage': {'save_dir': self.temp_dir}
        }
        
    def tearDown(self):
        """测试清理"""
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)
    
    def test_master_launcher_to_training_manager_integration(self):
        """测试主启动器到训练管理器的集成"""
        launcher = MasterLauncher()
        
        # 测试配置生成和验证流程
        try:
            # 模拟交互式配置选择
            task = "cifar100"
            mode = "beginner"
            
            # 生成配置
            config_path = launcher.config_manager.create_accuracy_guided_config(
                task=task, mode=mode, output_dir=self.temp_dir
            )
            
            # 验证配置
            training_manager = TrainingTaskManager()
            is_valid = training_manager.validate_config(str(config_path))
            
            self.assertTrue(is_valid)
            self.assertTrue(config_path.exists())
            
        except Exception as e:
            self.fail(f"主启动器到训练管理器集成失败: {e}")
    
    def test_training_to_logging_integration(self):
        """测试训练到日志记录的集成"""
        # 创建临时配置文件
        config_path = Path(self.temp_dir) / "test_config.yaml"
        with open(config_path, 'w') as f:
            yaml.dump(self.test_config, f)
        
        training_manager = TrainingTaskManager()
        logs_manager = LogsManager()
        
        try:
            # 验证配置
            is_valid = training_manager.validate_config(str(config_path))
            self.assertTrue(is_valid)
            
            # 模拟训练日志生成
            log_data = {
                'epoch': 1,
                'step': 100,
                'loss': 2.5,
                'accuracy': 0.3,
                'timestamp': time.time(),
                'lnn_stats': {'alive_neurons': 100, 'dead_neurons': 10}
            }
            
            # 测试日志管理
            log_file = Path(self.temp_dir) / "training_log.json"
            with open(log_file, 'w') as f:
                json.dump([log_data], f)
            
            # 验证日志格式
            is_valid_log = logs_manager.validate_training_log_entry(log_data)
            self.assertTrue(is_valid_log)
            
        except Exception as e:
            self.fail(f"训练到日志记录集成失败: {e}")
    
    def test_logging_to_analysis_integration(self):
        """测试日志到分析工具的集成"""
        logs_manager = LogsManager()
        tools_manager = ToolsManager()
        
        # 创建模拟日志文件
        log_data = [
            {
                'epoch': 1, 'step': 100, 'loss': 2.5, 'accuracy': 0.3,
                'timestamp': time.time(),
                'lnn_stats': {'alive_neurons': 100, 'total_neurons': 110}
            },
            {
                'epoch': 2, 'step': 200, 'loss': 2.0, 'accuracy': 0.4,
                'timestamp': time.time() + 60,
                'lnn_stats': {'alive_neurons': 95, 'total_neurons': 110}
            }
        ]
        
        log_file = Path(self.temp_dir) / "integration_log.json"
        with open(log_file, 'w') as f:
            json.dump(log_data, f)
        
        try:
            # 测试日志发现
            found_logs = logs_manager.find_training_logs(task_type="all")
            self.assertTrue(len(found_logs) > 0)
            
            # 测试分析工具能否处理日志
            analysis_result = logs_manager.validate_training_log_entry(log_data)
            self.assertTrue(analysis_result)
            
        except Exception as e:
            self.fail(f"日志到分析工具集成失败: {e}")
    
    def test_config_manager_integration(self):
        """测试配置管理器集成"""
        from life_NN.configs.config_manager import LNNConfigManager
        
        config_manager = LNNConfigManager()
        
        # 测试配置加载和验证链
        try:
            # 创建测试配置
            test_config = {
                'dataset': {'name': 'cifar100'},
                'model': {'backbone': 'life_linear'},
                'training': {'epochs': 5},
                'lnn': {'death_threshold': 1.0}
            }
            
            config_path = Path(self.temp_dir) / "integration_config.yaml"
            with open(config_path, 'w') as f:
                yaml.dump(test_config, f)
            
            # 测试加载
            loaded_config = config_manager.load_config(config_path)
            self.assertIsInstance(loaded_config, dict)
            self.assertEqual(loaded_config['training']['epochs'], 5)
            
            # 测试验证
            validated_config = config_manager.validate_config(loaded_config)
            self.assertIsInstance(validated_config, dict)
            
        except Exception as e:
            self.fail(f"配置管理器集成失败: {e}")
    
    def test_end_to_end_workflow(self):
        """测试端到端工作流程"""
        # 这是一个简化的端到端测试，不实际运行训练
        
        try:
            # 1. 初始化所有组件
            launcher = MasterLauncher()
            training_manager = TrainingTaskManager()
            tools_manager = ToolsManager()
            logs_manager = LogsManager()
            
            # 2. 生成配置
            config_path = launcher.config_manager.create_accuracy_guided_config(
                task="cifar100", mode="beginner", output_dir=self.temp_dir
            )
            
            # 3. 验证配置
            is_valid = training_manager.validate_config(str(config_path))
            self.assertTrue(is_valid)
            
            # 4. 模拟训练输出
            experiment_dir = Path(self.temp_dir) / "experiments"
            experiment_dir.mkdir(exist_ok=True)
            
            mock_log = {
                'epoch': 1, 'step': 10, 'loss': 3.0, 'accuracy': 0.2,
                'timestamp': time.time()
            }
            
            log_file = experiment_dir / "training_log.json"
            with open(log_file, 'w') as f:
                json.dump([mock_log], f)
            
            # 5. 测试日志管理
            found_logs = logs_manager.find_training_logs(task_type="all")
            self.assertTrue(len(found_logs) > 0)
            
            # 6. 测试分析工具
            analysis_result = tools_manager.validate_environment()
            self.assertTrue(analysis_result)
            
            print("端到端工作流程测试成功!")
            
        except Exception as e:
            self.fail(f"端到端工作流程测试失败: {e}")


class TestCommandLineIntegration(unittest.TestCase):
    """命令行集成测试类"""
    
    def test_master_launcher_help(self):
        """测试主启动器帮助命令"""
        try:
            result = subprocess.run([
                sys.executable, "master_launcher.py", "--help"
            ], capture_output=True, text=True, timeout=30)
            
            self.assertEqual(result.returncode, 0)
            self.assertIn("usage", result.stdout.lower())
            
        except subprocess.TimeoutExpired:
            self.fail("主启动器帮助命令超时")
        except Exception as e:
            self.fail(f"主启动器帮助命令失败: {e}")
    
    def test_training_manager_list(self):
        """测试训练管理器列表命令"""
        try:
            result = subprocess.run([
                sys.executable, "training_manager.py", "list"
            ], capture_output=True, text=True, timeout=30)
            
            # 应该能够列出可用配置
            self.assertEqual(result.returncode, 0)
            
        except subprocess.TimeoutExpired:
            self.fail("训练管理器列表命令超时")
        except Exception as e:
            self.fail(f"训练管理器列表命令失败: {e}")
    
    def test_tools_manager_help(self):
        """测试工具管理器帮助命令"""
        try:
            result = subprocess.run([
                sys.executable, "tools_manager.py", "--help"
            ], capture_output=True, text=True, timeout=30)
            
            self.assertEqual(result.returncode, 0)
            self.assertIn("usage", result.stdout.lower())
            
        except subprocess.TimeoutExpired:
            self.fail("工具管理器帮助命令超时")
        except Exception as e:
            self.fail(f"工具管理器帮助命令失败: {e}")


class TestErrorPropagation(unittest.TestCase):
    """错误传播测试类"""
    
    def test_config_error_propagation(self):
        """测试配置错误的传播"""
        from life_NN.configs.config_manager import LNNConfigManager
        
        config_manager = LNNConfigManager()
        
        # 创建有错误的配置
        invalid_config = {
            'training': {'epochs': 'invalid_number'},  # 错误：字符串而不是数字
            'lnn': {'death_threshold': -1.0}  # 错误：负数阈值
        }
        
        # 测试错误是否正确传播
        with self.assertRaises(Exception) as context:
            config_manager.validate_config(invalid_config)
        
        # 检查错误消息是否包含有用信息
        error_msg = str(context.exception).lower()
        self.assertTrue(any(word in error_msg for word in ['invalid', 'error', 'config']))
    
    def test_dependency_error_handling(self):
        """测试依赖错误处理"""
        # 测试缺少依赖时的处理
        try:
            # 尝试导入一个不存在的模块
            import nonexistent_module
        except ImportError as e:
            # 应该能够捕获并处理导入错误
            self.assertIn("nonexistent_module", str(e))
    
    def test_network_error_graceful_degradation(self):
        """测试网络错误的优雅降级"""
        # 模拟网络不可用的情况
        tools_manager = ToolsManager()
        
        # 即使在网络不可用的情况下，基本功能也应该能工作
        try:
            available_tools = tools_manager.list_available_tools()
            self.assertIsInstance(available_tools, (list, dict))
        except Exception as e:
            # 如果确实需要网络，应该有友好的错误消息
            error_msg = str(e).lower()
            self.assertTrue(any(word in error_msg for word in ['network', 'connection', 'internet']))


if __name__ == '__main__':
    # 设置测试环境
    os.environ['TESTING'] = '1'
    
    # 运行集成测试
    unittest.main(verbosity=2)
