#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
生命神经网络层级进化策略配置验证工具

功能：
1. 验证层级进化策略配置的完整性和正确性
2. 检查配置参数的合理性和一致性
3. 生成配置验证报告和建议
4. 支持批量验证多个配置文件

作者：DengLinWarehouse
创建时间：2025年9月30日
版本：v1.0
"""

import os
import sys
import yaml
import argparse
from pathlib import Path
from typing import Dict, Any, List, Tuple

# 添加项目根目录到Python路径
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from life_NN.configs.enhanced_config_manager import (
    load_config,
    validate_hierarchical_evolution_config,
    get_hierarchical_evolution_summary,
    EnhancedLNNConfigManager
)


class HierarchicalEvolutionValidator:
    """层级进化策略配置验证器"""
    
    def __init__(self):
        self.config_manager = EnhancedLNNConfigManager()
        self.validation_results = []
        
    def validate_single_config(self, config_path: str) -> Dict[str, Any]:
        """
        验证单个配置文件
        
        参数:
            config_path: 配置文件路径
        
        返回:
            Dict[str, Any]: 验证结果
        """
        result = {
            'config_path': config_path,
            'exists': False,
            'loadable': False,
            'valid': False,
            'errors': [],
            'warnings': [],
            'summary': '',
            'recommendations': []
        }
        
        try:
            # 检查文件存在性
            config_file = Path(config_path)
            if not config_file.exists():
                result['errors'].append(f"配置文件不存在: {config_path}")
                return result
            
            result['exists'] = True
            
            # 尝试加载配置
            config = load_config(config_path)
            result['loadable'] = True
            
            # 验证层级进化策略配置
            validation_errors = validate_hierarchical_evolution_config(config)
            result['errors'].extend(validation_errors)
            
            # 检查配置完整性
            completeness_warnings = self._check_config_completeness(config)
            result['warnings'].extend(completeness_warnings)
            
            # 检查配置合理性
            rationality_warnings = self._check_config_rationality(config)
            result['warnings'].extend(rationality_warnings)
            
            # 生成配置摘要
            result['summary'] = get_hierarchical_evolution_summary(config)
            
            # 生成优化建议
            result['recommendations'] = self._generate_recommendations(config)
            
            # 判断整体有效性
            result['valid'] = len(result['errors']) == 0
            
        except Exception as e:
            result['errors'].append(f"配置处理异常: {str(e)}")
        
        return result
    
    def _check_config_completeness(self, config: Dict[str, Any]) -> List[str]:
        """检查配置完整性"""
        warnings = []
        
        # 检查是否启用了层级进化策略但缺少相关配置
        lnn_features = config.get('lnn_features', {})
        if lnn_features.get('hierarchical_evolution_strategy', False):
            lnn = config.get('lnn', {})
            
            if 'hierarchical_evolution' not in lnn:
                warnings.append("启用了层级进化策略但缺少 hierarchical_evolution 配置节")
            
            if 'layer_dynamics' not in lnn:
                warnings.append("启用了层级进化策略但缺少 layer_dynamics 配置节")
        
        # 检查必要的功能依赖
        if lnn_features.get('hierarchical_evolution_strategy', False):
            if not lnn_features.get('enhanced_depth_adjustment', False):
                warnings.append("建议同时启用 enhanced_depth_adjustment 功能")
        
        return warnings
    
    def _check_config_rationality(self, config: Dict[str, Any]) -> List[str]:
        """检查配置合理性"""
        warnings = []
        
        lnn = config.get('lnn', {})
        hierarchical_evolution = lnn.get('hierarchical_evolution', {})
        
        # 检查深度限制的合理性
        max_depth = hierarchical_evolution.get('max_network_depth', 0)
        if max_depth > 30:
            warnings.append(f"最大网络深度设置过大({max_depth})，可能导致计算资源消耗过多")
        elif max_depth < 10:
            warnings.append(f"最大网络深度设置过小({max_depth})，可能限制网络表达能力")
        
        # 检查安全模式配置
        safe_mode = hierarchical_evolution.get('safe_mode', True)
        debug_mode = hierarchical_evolution.get('debug_mode', False)
        
        if not safe_mode and not debug_mode:
            warnings.append("生产环境不建议同时禁用安全模式和调试模式")
        
        if debug_mode:
            warnings.append("调试模式会影响性能，生产环境建议关闭")
        
        # 检查插入阈值设置
        insertion_finder = hierarchical_evolution.get('insertion_finder', {})
        min_score = insertion_finder.get('min_insertion_score', 0.45)
        
        if min_score > 0.7:
            warnings.append(f"插入分数阈值过高({min_score})，可能导致插入成功率低")
        elif min_score < 0.2:
            warnings.append(f"插入分数阈值过低({min_score})，可能导致插入质量差")
        
        return warnings
    
    def _generate_recommendations(self, config: Dict[str, Any]) -> List[str]:
        """生成优化建议"""
        recommendations = []
        
        lnn_features = config.get('lnn_features', {})
        lnn = config.get('lnn', {})
        
        # 根据任务类型生成建议
        dataset = config.get('dataset', {})
        dataset_name = dataset.get('name', '').lower()
        
        if 'cifar' in dataset_name or 'imagenet' in dataset_name:
            recommendations.append("图像分类任务建议设置max_network_depth=20，min_insertion_score=0.45")
            recommendations.append("建议启用extreme级别的日志优化以提高训练观察效率")
        
        elif 'ptb' in dataset_name or 'language' in dataset_name:
            recommendations.append("语言建模任务建议适当放宽深度限制到25-30层")
            recommendations.append("建议降低插入阈值到0.4以适应序列数据特点")
        
        elif 'credit' in dataset_name or 'fraud' in dataset_name:
            recommendations.append("表格数据任务建议保守设置：max_network_depth=15")
            recommendations.append("可以考虑禁用层级进化策略，使用标准的width调整")
        
        # 根据配置状态生成建议
        hierarchical_evolution = lnn.get('hierarchical_evolution', {})
        
        if hierarchical_evolution.get('debug_mode', False):
            recommendations.append("检测到调试模式开启，正式训练时建议关闭以提升性能")
        
        if not hierarchical_evolution.get('safe_mode', True):
            recommendations.append("建议开启安全模式以防止网络失控增长")
        
        # 功能组合建议
        if lnn_features.get('hierarchical_evolution_strategy', False):
            if not lnn_features.get('enhanced_depth_adjustment', False):
                recommendations.append("建议同时启用enhanced_depth_adjustment功能以获得更好效果")
        
        return recommendations
    
    def validate_batch_configs(self, config_patterns: List[str]) -> List[Dict[str, Any]]:
        """
        批量验证配置文件
        
        参数:
            config_patterns: 配置文件路径模式列表
        
        返回:
            List[Dict[str, Any]]: 所有验证结果
        """
        all_results = []
        
        for pattern in config_patterns:
            # 支持glob模式
            if '*' in pattern:
                from glob import glob
                matching_files = glob(pattern)
            else:
                matching_files = [pattern]
            
            for config_file in matching_files:
                result = self.validate_single_config(config_file)
                all_results.append(result)
        
        return all_results
    
    def generate_report(self, results: List[Dict[str, Any]]) -> str:
        """生成验证报告"""
        report_lines = []
        report_lines.append("=" * 80)
        report_lines.append("🧬 生命神经网络层级进化策略配置验证报告")
        report_lines.append("=" * 80)
        report_lines.append("")
        
        # 总体统计
        total_configs = len(results)
        valid_configs = sum(1 for r in results if r['valid'])
        invalid_configs = total_configs - valid_configs
        
        report_lines.append(f"📊 验证统计:")
        report_lines.append(f"   总计配置文件: {total_configs}")
        report_lines.append(f"   ✅ 有效配置: {valid_configs}")
        report_lines.append(f"   ❌ 无效配置: {invalid_configs}")
        report_lines.append("")
        
        # 详细结果
        for i, result in enumerate(results, 1):
            report_lines.append(f"📋 配置 {i}: {result['config_path']}")
            report_lines.append("-" * 60)
            
            # 基本状态
            status_icon = "✅" if result['valid'] else "❌"
            report_lines.append(f"   {status_icon} 验证状态: {'通过' if result['valid'] else '失败'}")
            report_lines.append(f"   📁 文件存在: {'是' if result['exists'] else '否'}")
            report_lines.append(f"   📖 可加载: {'是' if result['loadable'] else '否'}")
            
            # 错误信息
            if result['errors']:
                report_lines.append("   🚨 错误:")
                for error in result['errors']:
                    report_lines.append(f"      • {error}")
            
            # 警告信息
            if result['warnings']:
                report_lines.append("   ⚠️ 警告:")
                for warning in result['warnings']:
                    report_lines.append(f"      • {warning}")
            
            # 配置摘要
            if result['summary']:
                report_lines.append("   📊 配置摘要:")
                for line in result['summary'].split('\n'):
                    if line.strip():
                        report_lines.append(f"      {line}")
            
            # 优化建议
            if result['recommendations']:
                report_lines.append("   💡 优化建议:")
                for rec in result['recommendations']:
                    report_lines.append(f"      • {rec}")
            
            report_lines.append("")
        
        # 整体建议
        if invalid_configs > 0:
            report_lines.append("🎯 整体建议:")
            report_lines.append("   1. 优先修复所有配置错误")
            report_lines.append("   2. 关注警告信息并进行相应调整")
            report_lines.append("   3. 参考优化建议提升配置质量")
            report_lines.append("   4. 使用生产级配置模板避免常见问题")
        else:
            report_lines.append("🎉 所有配置验证通过！可以安全使用。")
        
        report_lines.append("")
        report_lines.append("=" * 80)
        
        return '\n'.join(report_lines)


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description="生命神经网络层级进化策略配置验证工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  # 验证单个配置文件
  python validate_hierarchical_evolution.py tasks/cifar100_depth_optimized.yaml
  
  # 批量验证所有任务配置
  python validate_hierarchical_evolution.py tasks/*.yaml
  
  # 验证并生成详细报告
  python validate_hierarchical_evolution.py tasks/*.yaml --report validation_report.txt
  
  # 只显示错误和警告
  python validate_hierarchical_evolution.py tasks/*.yaml --quiet
        """
    )
    
    parser.add_argument(
        'configs',
        nargs='+',
        help='配置文件路径（支持通配符）'
    )
    
    parser.add_argument(
        '--report', '-r',
        type=str,
        help='生成验证报告到指定文件'
    )
    
    parser.add_argument(
        '--quiet', '-q',
        action='store_true',
        help='静默模式，只显示错误和警告'
    )
    
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='详细模式，显示所有信息'
    )
    
    args = parser.parse_args()
    
    # 创建验证器
    validator = HierarchicalEvolutionValidator()
    
    try:
        # 批量验证配置
        print("🔍 开始验证层级进化策略配置...")
        results = validator.validate_batch_configs(args.configs)
        
        # 生成报告
        report = validator.generate_report(results)
        
        # 输出结果
        if args.quiet:
            # 静默模式：只显示错误和警告
            for result in results:
                if result['errors'] or result['warnings']:
                    print(f"\n📋 {result['config_path']}:")
                    for error in result['errors']:
                        print(f"  ❌ {error}")
                    for warning in result['warnings']:
                        print(f"  ⚠️ {warning}")
        else:
            # 正常模式：显示完整报告
            print(report)
        
        # 保存报告到文件
        if args.report:
            with open(args.report, 'w', encoding='utf-8') as f:
                f.write(report)
            print(f"\n📄 验证报告已保存到: {args.report}")
        
        # 返回适当的退出码
        invalid_count = sum(1 for r in results if not r['valid'])
        return 1 if invalid_count > 0 else 0
        
    except Exception as e:
        print(f"❌ 验证过程中发生错误: {e}")
        return 1


if __name__ == "__main__":
    exit(main())
