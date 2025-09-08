#!/usr/bin/env python3
"""
测试运行器

运行所有测试并生成详细的测试报告。

使用方法:
    python tests/run_all_tests.py
    python tests/run_all_tests.py --verbose
    python tests/run_all_tests.py --edge-cases-only
    python tests/run_all_tests.py --integration-only
"""

import os
import sys
import argparse
import unittest
import time
from pathlib import Path
import json
from datetime import datetime

# 添加项目路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# 导入测试模块
from tests.test_edge_cases import TestEdgeCases, TestStressConditions
from tests.test_integration import TestSystemIntegration, TestCommandLineIntegration, TestErrorPropagation


class TestRunner:
    """测试运行器类"""
    
    def __init__(self, verbose=False):
        self.verbose = verbose
        self.results = {}
        self.start_time = None
        self.end_time = None
    
    def run_edge_cases_tests(self):
        """运行边缘情况测试"""
        print("🧪 运行边缘情况测试...")
        
        suite = unittest.TestSuite()
        suite.addTest(unittest.makeSuite(TestEdgeCases))
        suite.addTest(unittest.makeSuite(TestStressConditions))
        
        runner = unittest.TextTestRunner(verbosity=2 if self.verbose else 1)
        result = runner.run(suite)
        
        self.results['edge_cases'] = {
            'tests_run': result.testsRun,
            'failures': len(result.failures),
            'errors': len(result.errors),
            'skipped': len(result.skipped) if hasattr(result, 'skipped') else 0,
            'success_rate': ((result.testsRun - len(result.failures) - len(result.errors)) / result.testsRun * 100) if result.testsRun > 0 else 0
        }
        
        return result
    
    def run_integration_tests(self):
        """运行集成测试"""
        print("🔗 运行集成测试...")
        
        suite = unittest.TestSuite()
        suite.addTest(unittest.makeSuite(TestSystemIntegration))
        suite.addTest(unittest.makeSuite(TestCommandLineIntegration))
        suite.addTest(unittest.makeSuite(TestErrorPropagation))
        
        runner = unittest.TextTestRunner(verbosity=2 if self.verbose else 1)
        result = runner.run(suite)
        
        self.results['integration'] = {
            'tests_run': result.testsRun,
            'failures': len(result.failures),
            'errors': len(result.errors),
            'skipped': len(result.skipped) if hasattr(result, 'skipped') else 0,
            'success_rate': ((result.testsRun - len(result.failures) - len(result.errors)) / result.testsRun * 100) if result.testsRun > 0 else 0
        }
        
        return result
    
    def run_system_health_check(self):
        """运行系统健康检查"""
        print("🏥 运行系统健康检查...")
        
        health_results = []
        
        # 检查Python版本
        import sys
        python_version = sys.version_info
        health_results.append({
            'check': 'Python版本',
            'status': 'PASS' if python_version >= (3, 8) else 'FAIL',
            'details': f"{python_version.major}.{python_version.minor}.{python_version.micro}",
            'requirement': '3.8+'
        })
        
        # 检查PyTorch
        try:
            import torch
            torch_version = torch.__version__
            health_results.append({
                'check': 'PyTorch',
                'status': 'PASS',
                'details': torch_version,
                'requirement': '1.9+'
            })
        except ImportError:
            health_results.append({
                'check': 'PyTorch',
                'status': 'FAIL',
                'details': '未安装',
                'requirement': '1.9+'
            })
        
        # 检查CUDA
        try:
            import torch
            cuda_available = torch.cuda.is_available()
            health_results.append({
                'check': 'CUDA',
                'status': 'PASS' if cuda_available else 'WARN',
                'details': f"可用: {cuda_available}",
                'requirement': '可选'
            })
        except:
            health_results.append({
                'check': 'CUDA',
                'status': 'WARN',
                'details': '无法检测',
                'requirement': '可选'
            })
        
        # 检查核心模块
        core_modules = [
            'master_launcher',
            'training_manager', 
            'tools_manager',
            'logs_manager'
        ]
        
        for module_name in core_modules:
            try:
                __import__(module_name)
                health_results.append({
                    'check': f'模块: {module_name}',
                    'status': 'PASS',
                    'details': '导入成功',
                    'requirement': '必需'
                })
            except Exception as e:
                health_results.append({
                    'check': f'模块: {module_name}',
                    'status': 'FAIL',
                    'details': str(e),
                    'requirement': '必需'
                })
        
        # 检查配置文件
        config_files = [
            'config/master_config.yaml',
            'config/templates/beginner/cifar100_beginner.yaml',
            'config/templates/balanced/cifar100_balanced.yaml',
            'config/templates/advanced/cifar100_advanced.yaml'
        ]
        
        for config_file in config_files:
            config_path = project_root / config_file
            health_results.append({
                'check': f'配置: {config_file}',
                'status': 'PASS' if config_path.exists() else 'FAIL',
                'details': '存在' if config_path.exists() else '缺失',
                'requirement': '必需'
            })
        
        self.results['health_check'] = health_results
        return health_results
    
    def generate_report(self):
        """生成测试报告"""
        print("\n" + "="*80)
        print("📊 测试报告")
        print("="*80)
        
        # 总体统计
        total_tests = 0
        total_failures = 0
        total_errors = 0
        total_skipped = 0
        
        for test_type, results in self.results.items():
            if test_type != 'health_check':
                total_tests += results['tests_run']
                total_failures += results['failures']
                total_errors += results['errors']
                total_skipped += results['skipped']
        
        overall_success_rate = ((total_tests - total_failures - total_errors) / total_tests * 100) if total_tests > 0 else 0
        
        print(f"⏱️  测试时间: {self.end_time - self.start_time:.2f}秒")
        print(f"📊 总体统计:")
        print(f"   总测试数: {total_tests}")
        print(f"   成功数: {total_tests - total_failures - total_errors}")
        print(f"   失败数: {total_failures}")
        print(f"   错误数: {total_errors}")
        print(f"   跳过数: {total_skipped}")
        print(f"   成功率: {overall_success_rate:.1f}%")
        
        # 分类统计
        print(f"\n📋 分类统计:")
        for test_type, results in self.results.items():
            if test_type != 'health_check':
                print(f"   {test_type}: {results['tests_run']}个测试, {results['success_rate']:.1f}%成功率")
        
        # 健康检查报告
        if 'health_check' in self.results:
            print(f"\n🏥 系统健康检查:")
            for check in self.results['health_check']:
                status_icon = "✅" if check['status'] == 'PASS' else "⚠️" if check['status'] == 'WARN' else "❌"
                print(f"   {status_icon} {check['check']}: {check['details']}")
        
        # 评估等级
        if overall_success_rate >= 95:
            grade = "A+ (优秀)"
            color = "🟢"
        elif overall_success_rate >= 90:
            grade = "A (良好)"
            color = "🔵"
        elif overall_success_rate >= 80:
            grade = "B (及格)"
            color = "🟡"
        else:
            grade = "C (需要改进)"
            color = "🔴"
        
        print(f"\n{color} 总体评估: {grade}")
        
        # 保存报告
        self.save_report()
        
        return overall_success_rate >= 80  # 80%以上认为通过
    
    def save_report(self):
        """保存详细报告到文件"""
        report_data = {
            'timestamp': datetime.now().isoformat(),
            'duration': self.end_time - self.start_time,
            'results': self.results,
            'summary': {
                'total_tests': sum(r.get('tests_run', 0) for r in self.results.values() if 'tests_run' in r),
                'total_failures': sum(r.get('failures', 0) for r in self.results.values() if 'failures' in r),
                'total_errors': sum(r.get('errors', 0) for r in self.results.values() if 'errors' in r),
            }
        }
        
        # 创建报告目录
        reports_dir = project_root / "test_reports"
        reports_dir.mkdir(exist_ok=True)
        
        # 保存JSON报告
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_file = reports_dir / f"test_report_{timestamp}.json"
        
        with open(report_file, 'w', encoding='utf-8') as f:
            json.dump(report_data, f, ensure_ascii=False, indent=2)
        
        print(f"\n📄 详细报告已保存: {report_file}")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="生命神经网络测试运行器")
    parser.add_argument('--verbose', '-v', action='store_true', help='详细输出')
    parser.add_argument('--edge-cases-only', action='store_true', help='仅运行边缘情况测试')
    parser.add_argument('--integration-only', action='store_true', help='仅运行集成测试')
    parser.add_argument('--health-check-only', action='store_true', help='仅运行健康检查')
    parser.add_argument('--no-health-check', action='store_true', help='跳过健康检查')
    
    args = parser.parse_args()
    
    # 设置测试环境
    os.environ['TESTING'] = '1'
    
    # 创建测试运行器
    runner = TestRunner(verbose=args.verbose)
    runner.start_time = time.time()
    
    print("🧪 生命神经网络测试套件")
    print("="*50)
    
    success = True
    
    try:
        # 运行健康检查
        if not args.no_health_check and not args.edge_cases_only and not args.integration_only:
            runner.run_system_health_check()
        elif args.health_check_only:
            runner.run_system_health_check()
            runner.end_time = time.time()
            runner.generate_report()
            return
        
        # 运行边缘情况测试
        if not args.integration_only and not args.health_check_only:
            edge_result = runner.run_edge_cases_tests()
            if edge_result.failures or edge_result.errors:
                success = False
        
        # 运行集成测试
        if not args.edge_cases_only and not args.health_check_only:
            integration_result = runner.run_integration_tests()
            if integration_result.failures or integration_result.errors:
                success = False
        
    except KeyboardInterrupt:
        print("\n⚠️ 测试被用户中断")
        success = False
    except Exception as e:
        print(f"\n❌ 测试运行器出错: {e}")
        success = False
    finally:
        runner.end_time = time.time()
        
        # 生成报告
        report_success = runner.generate_report()
        success = success and report_success
        
        # 退出码
        if not success:
            print("\n❌ 测试未全部通过，请检查失败的测试用例")
            sys.exit(1)
        else:
            print("\n✅ 所有测试通过!")
            sys.exit(0)


if __name__ == '__main__':
    main()
