# -*- coding: utf-8 -*-
"""
激进式进化策略配置文件测试
验证新的配置模板是否能正确加载和使用

作者：DengLinWarehouse
版本：v1.0
"""

import unittest
import yaml
import os
import sys

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class TestAggressiveEvolutionConfig(unittest.TestCase):
    """激进式进化策略配置文件测试类"""
    
    def setUp(self):
        """测试前的设置"""
        self.config_path = "config/templates/enhanced/aggressive_evolution_template.yaml"
        self.assertTrue(os.path.exists(self.config_path), f"配置文件不存在: {self.config_path}")
    
    def test_yaml_format_valid(self):
        """测试YAML格式是否有效"""
        try:
            with open(self.config_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
            self.assertIsInstance(config, dict, "配置文件应该是一个字典")
            print("✅ YAML格式验证通过")
        except yaml.YAMLError as e:
            self.fail(f"YAML格式错误: {e}")
        except Exception as e:
            self.fail(f"读取配置文件失败: {e}")
    
    def test_required_sections_exist(self):
        """测试必需的配置节是否存在"""
        with open(self.config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        
        required_sections = [
            'experiment',
            'dataset', 
            'data',
            'model',
            'train',
            'lnn',
            'aggressive_evolution',
            'logging'
        ]
        
        for section in required_sections:
            self.assertIn(section, config, f"缺少必需的配置节: {section}")
        
        print("✅ 必需配置节验证通过")
    
    def test_aggressive_evolution_config(self):
        """测试激进式进化配置的完整性"""
        with open(self.config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        
        aggressive_config = config.get('aggressive_evolution', {})
        self.assertTrue(aggressive_config.get('enabled', False), "激进式进化应该默认启用")
        
        # 检查救援模式配置
        rescue_mode = aggressive_config.get('rescue_mode', {})
        self.assertIn('activation_thresholds', rescue_mode, "缺少救援模式触发阈值配置")
        self.assertIn('rescue_parameters', rescue_mode, "缺少救援模式参数配置")
        
        # 检查策略切换配置
        strategy_switching = aggressive_config.get('strategy_switching', {})
        self.assertIn('conservative_to_balanced', strategy_switching, "缺少保守到平衡的切换配置")
        self.assertIn('balanced_to_aggressive', strategy_switching, "缺少平衡到激进的切换配置")
        
        # 检查进化策略配置
        evolution_strategies = aggressive_config.get('evolution_strategies', {})
        self.assertIn('conservative', evolution_strategies, "缺少保守策略配置")
        self.assertIn('balanced', evolution_strategies, "缺少平衡策略配置")
        self.assertIn('aggressive', evolution_strategies, "缺少激进策略配置")
        
        print("✅ 激进式进化配置验证通过")
    
    def test_insertion_templates_config(self):
        """测试插入模板配置"""
        with open(self.config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        
        aggressive_config = config.get('aggressive_evolution', {})
        insertion_templates = aggressive_config.get('insertion_templates', {})
        
        expected_templates = [
            'linear_to_linear_relaxed',
            'conv_to_conv_relaxed', 
            'conv_to_linear_aggressive',
            'rescue_attention_layer',
            'rescue_residual_bypass',
            'universal_rescue_layer'
        ]
        
        for template in expected_templates:
            self.assertIn(template, insertion_templates, f"缺少插入模板: {template}")
            template_config = insertion_templates[template]
            self.assertIn('compatibility_score', template_config, f"模板{template}缺少兼容性评分")
            self.assertIn('description', template_config, f"模板{template}缺少描述")
            self.assertIn('enabled', template_config, f"模板{template}缺少启用标志")
        
        print("✅ 插入模板配置验证通过")
    
    def test_task_complexity_config(self):
        """测试任务复杂度配置"""
        with open(self.config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        
        aggressive_config = config.get('aggressive_evolution', {})
        task_complexity = aggressive_config.get('task_complexity', {})
        
        # 检查评估权重
        evaluation_weights = task_complexity.get('evaluation_weights', {})
        expected_weights = ['data_complexity', 'label_complexity', 'learning_complexity', 'convergence_complexity']
        for weight in expected_weights:
            self.assertIn(weight, evaluation_weights, f"缺少复杂度权重: {weight}")
        
        # 检查初始化模板
        initialization_templates = task_complexity.get('initialization_templates', {})
        expected_levels = ['simple', 'medium', 'complex']
        for level in expected_levels:
            self.assertIn(level, initialization_templates, f"缺少初始化模板: {level}")
        
        print("✅ 任务复杂度配置验证通过")
    
    def test_safety_protection_config(self):
        """测试安全保护配置"""
        with open(self.config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        
        aggressive_config = config.get('aggressive_evolution', {})
        safety_protection = aggressive_config.get('safety_protection', {})
        
        # 检查回滚机制
        rollback = safety_protection.get('rollback', {})
        self.assertIn('max_rollback_states', rollback, "缺少最大回滚状态数配置")
        self.assertIn('auto_rollback_enabled', rollback, "缺少自动回滚启用配置")
        
        # 检查内存保护
        memory_protection = safety_protection.get('memory_protection', {})
        self.assertIn('max_memory_usage_mb', memory_protection, "缺少最大内存使用配置")
        
        # 检查稳定性保护
        stability_protection = safety_protection.get('stability_protection', {})
        self.assertIn('max_consecutive_failures', stability_protection, "缺少最大连续失败次数配置")
        
        print("✅ 安全保护配置验证通过")
    
    def test_config_values_reasonable(self):
        """测试配置值是否合理"""
        with open(self.config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        
        aggressive_config = config.get('aggressive_evolution', {})
        
        # 检查救援模式阈值
        rescue_thresholds = aggressive_config['rescue_mode']['activation_thresholds']
        self.assertGreater(rescue_thresholds['accuracy_threshold'], 0, "准确率阈值应该大于0")
        self.assertLess(rescue_thresholds['accuracy_threshold'], 1, "准确率阈值应该小于1")
        self.assertGreater(rescue_thresholds['loss_threshold'], 0, "损失阈值应该大于0")
        
        # 检查策略参数
        conservative_strategy = aggressive_config['evolution_strategies']['conservative']
        self.assertGreaterEqual(conservative_strategy['max_changes_per_epoch'], 1, "每epoch最大变化次数应该至少为1")
        self.assertGreater(conservative_strategy['insertion_probability'], 0, "插入概率应该大于0")
        self.assertLess(conservative_strategy['insertion_probability'], 1, "插入概率应该小于1")
        
        print("✅ 配置值合理性验证通过")
    
    def test_config_compatibility(self):
        """测试配置与现有系统的兼容性"""
        with open(self.config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        
        # 检查是否包含标准的训练配置
        self.assertIn('train', config, "缺少训练配置")
        self.assertIn('optimizer', config['train'], "缺少优化器配置")
        
        # 检查是否包含标准的LNN配置
        self.assertIn('lnn', config, "缺少LNN配置")
        lnn_config = config['lnn']
        self.assertIn('life_init', lnn_config, "缺少生命初始值配置")
        self.assertIn('life_decay', lnn_config, "缺少生命衰减配置")
        self.assertIn('death_threshold', lnn_config, "缺少死亡阈值配置")
        
        print("✅ 配置兼容性验证通过")


def run_config_tests():
    """运行所有配置测试"""
    print("🚀 开始运行激进式进化策略配置测试")
    print("=" * 50)
    
    # 创建测试套件
    test_suite = unittest.TestSuite()
    test_suite.addTest(unittest.makeSuite(TestAggressiveEvolutionConfig))
    
    # 运行测试
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(test_suite)
    
    # 输出测试结果摘要
    print("\n" + "=" * 50)
    print("🏁 配置测试完成")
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
        print("\n✅ 所有配置测试通过！激进式进化策略配置文件格式正确。")
        return True
    else:
        print("\n⚠️ 发现配置问题，需要进一步修复。")
        return False


if __name__ == "__main__":
    # 运行配置测试
    success = run_config_tests()
    
    if success:
        print("\n🎉 激进式进化策略配置文件已规范保存！")
    else:
        print("\n🔧 需要进一步的配置修复工作。")
    
    exit(0 if success else 1)
