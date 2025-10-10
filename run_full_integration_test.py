#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
生命神经网络全功能集成测试脚本
测试所有LNN技术特性的协同工作

功能覆盖：
- 神经元级：生命值、死亡、再生、多维度重要性
- 层级级：动态插入、删除、深度调整
- 分支级：生长、竞争、死亡、融合、主网接管
- 辅助功能：准确率指导、平衡增长、救援模式等
"""

import os
import sys
import time
import json
import subprocess
from pathlib import Path
from typing import Dict, List, Any
from datetime import datetime

# Windows环境UTF-8输出修复
if sys.platform == 'win32':
    import codecs
    sys.stdout = codecs.getwriter('utf-8')(sys.stdout.buffer, 'strict')
    sys.stderr = codecs.getwriter('utf-8')(sys.stderr.buffer, 'strict')

class LNNIntegrationTester:
    """生命神经网络集成测试器"""
    
    def __init__(self):
        self.project_root = Path(__file__).parent
        self.config_file = "life_NN/configs/tasks/cifar100_full_integration_test.yaml"
        self.output_dir = "life_NN/experiments/cifar100_full_integration_test"
        self.test_start_time = None
        self.test_results = {
            "test_started": None,
            "test_completed": None,
            "duration_seconds": 0,
            "features_tested": {},
            "errors": [],
            "warnings": [],
            "performance_metrics": {},
        }
    
    def print_banner(self):
        """打印测试横幅"""
        banner = """
╔══════════════════════════════════════════════════════════════════╗
║                                                                  ║
║     🧬 生命神经网络全功能集成测试                              ║
║     Life Neural Network Full Integration Test                   ║
║                                                                  ║
║  测试范围：                                                      ║
║  ├─ ✅ 神经元级进化（生命值/死亡/再生/重要性）                 ║
║  ├─ ✅ 层级级进化（插入/删除/深度调整）                        ║
║  ├─ ✅ 分支级进化（生长/竞争/死亡/融合）                       ║
║  └─ ✅ 辅助功能（准确率指导/平衡增长/救援模式）               ║
║                                                                  ║
╚══════════════════════════════════════════════════════════════════╝
"""
        print(banner)
    
    def check_environment(self) -> bool:
        """检查运行环境"""
        print("\n📋 [1/6] 检查运行环境...")
        
        checks = {
            "Python版本": sys.version_info >= (3, 8),
            "配置文件": (self.project_root / self.config_file).exists(),
            "数据集路径": (self.project_root / "dataset" / "CIFAR-100").exists(),
            "训练脚本": (self.project_root / "life_NN" / "run_unified_experiment.py").exists(),
        }
        
        all_passed = True
        for check_name, passed in checks.items():
            status = "✅" if passed else "❌"
            print(f"  {status} {check_name}: {'通过' if passed else '失败'}")
            if not passed:
                all_passed = False
                self.test_results["errors"].append(f"环境检查失败: {check_name}")
        
        if not all_passed:
            print("\n❌ 环境检查失败，请解决上述问题后重试。")
            return False
        
        print("\n✅ 环境检查通过！")
        return True
    
    def verify_config(self) -> bool:
        """验证配置文件"""
        print("\n📋 [2/6] 验证配置文件...")
        
        config_path = self.project_root / self.config_file
        
        try:
            import yaml
            with open(config_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
            
            # 验证关键配置项
            required_features = {
                "神经元进化": config.get("lnn", {}).get("surgery_interval_steps", 0) < 999999,
                "层级进化": config.get("lnn", {}).get("hierarchical_evolution", {}).get("enabled", False),
                "层级动态": config.get("lnn", {}).get("layer_dynamics", {}).get("enabled", False),
                "分支进化": config.get("branch_evolution", {}).get("enabled", False),
                "多维度重要性": config.get("lnn_features", {}).get("multi_dimensional_importance", False),
                "准确率指导": config.get("lnn_features", {}).get("accuracy_guidance", False),
                "平衡增长": config.get("lnn_features", {}).get("balanced_growth", False),
                "增强深度调整": config.get("lnn_features", {}).get("enhanced_depth_adjustment", False),
                "激进式进化": config.get("lnn_features", {}).get("aggressive_evolution", False),
                "增强再生": config.get("lnn_features", {}).get("enhanced_regeneration", False),
            }
            
            features_enabled = 0
            for feature_name, enabled in required_features.items():
                status = "✅" if enabled else "⚠️"
                print(f"  {status} {feature_name}: {'启用' if enabled else '未启用'}")
                self.test_results["features_tested"][feature_name] = enabled
                if enabled:
                    features_enabled += 1
            
            print(f"\n✅ 配置验证完成：{features_enabled}/{len(required_features)} 个功能已启用")
            
            if features_enabled < len(required_features):
                self.test_results["warnings"].append(
                    f"部分功能未启用：{len(required_features) - features_enabled} 个功能被禁用"
                )
            
            return True
            
        except Exception as e:
            print(f"\n❌ 配置文件验证失败: {e}")
            self.test_results["errors"].append(f"配置验证错误: {str(e)}")
            return False
    
    def prepare_test_environment(self):
        """准备测试环境"""
        print("\n📋 [3/6] 准备测试环境...")
        
        # 创建输出目录
        output_path = self.project_root / self.output_dir
        if output_path.exists():
            print(f"  ℹ️  输出目录已存在: {self.output_dir}")
            print(f"  ⚠️  之前的实验结果将被覆盖")
        else:
            output_path.mkdir(parents=True, exist_ok=True)
            print(f"  ✅ 创建输出目录: {self.output_dir}")
        
        # 检查GPU可用性
        try:
            import torch
            if torch.cuda.is_available():
                gpu_name = torch.cuda.get_device_name(0)
                gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
                print(f"  ✅ GPU可用: {gpu_name} ({gpu_memory:.1f} GB)")
            else:
                print(f"  ⚠️  GPU不可用，将使用CPU训练（速度较慢）")
                self.test_results["warnings"].append("GPU不可用，使用CPU训练")
        except ImportError:
            print(f"  ⚠️  PyTorch未安装或导入失败")
            self.test_results["errors"].append("PyTorch导入失败")
        
        print("\n✅ 测试环境准备完成！")
    
    def run_training(self) -> bool:
        """运行训练"""
        print("\n📋 [4/6] 开始集成测试训练...")
        print("  ℹ️  训练配置: 20轮 x 3随机种子")
        print("  ℹ️  预计用时: ~40-60分钟（GPU）/ ~3-4小时（CPU）")
        print("  ℹ️  可随时按Ctrl+C中断训练\n")
        
        self.test_start_time = time.time()
        self.test_results["test_started"] = datetime.now().isoformat()
        
        # 构建训练命令
        train_script = self.project_root / "life_NN" / "run_unified_experiment.py"
        cmd = [
            sys.executable,
            str(train_script),
            "--config", str(self.config_file),
        ]
        
        try:
            # 运行训练
            print("─" * 70)
            print("🚀 训练开始...\n")
            
            process = subprocess.Popen(
                cmd,
                cwd=str(self.project_root),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                universal_newlines=True,
                bufsize=1
            )
            
            # 实时输出训练日志
            for line in process.stdout:
                print(line, end='')
                sys.stdout.flush()
            
            # 等待进程结束
            return_code = process.wait()
            
            print("\n─" * 70)
            
            if return_code == 0:
                print("\n✅ 训练完成！")
                return True
            else:
                print(f"\n❌ 训练失败，退出码: {return_code}")
                self.test_results["errors"].append(f"训练进程退出码: {return_code}")
                return False
                
        except KeyboardInterrupt:
            print("\n\n⚠️  训练被用户中断")
            self.test_results["warnings"].append("训练被用户中断")
            return False
        except Exception as e:
            print(f"\n❌ 训练过程出错: {e}")
            self.test_results["errors"].append(f"训练异常: {str(e)}")
            return False
    
    def analyze_results(self) -> bool:
        """分析测试结果"""
        print("\n📋 [5/6] 分析测试结果...")
        
        # 计算测试用时
        if self.test_start_time:
            duration = time.time() - self.test_start_time
            self.test_results["duration_seconds"] = duration
            hours = int(duration // 3600)
            minutes = int((duration % 3600) // 60)
            seconds = int(duration % 60)
            print(f"  ⏱️  总用时: {hours}小时 {minutes}分钟 {seconds}秒")
        
        # 检查输出目录
        output_path = self.project_root / self.output_dir
        if not output_path.exists():
            print("  ❌ 输出目录不存在，训练可能未正常完成")
            return False
        
        # 查找最佳模型
        checkpoint_dir = output_path / "checkpoints"
        if checkpoint_dir.exists():
            checkpoints = list(checkpoint_dir.glob("*.pth"))
            print(f"  ✅ 找到 {len(checkpoints)} 个模型检查点")
            self.test_results["performance_metrics"]["checkpoint_count"] = len(checkpoints)
        else:
            print("  ⚠️  未找到模型检查点")
            self.test_results["warnings"].append("未找到模型检查点")
        
        # 查找TensorBoard日志
        runs_dir = output_path / "runs"
        if runs_dir.exists() and any(runs_dir.iterdir()):
            print(f"  ✅ TensorBoard日志已生成")
            print(f"     运行 'tensorboard --logdir={runs_dir}' 查看详细结果")
        else:
            print("  ⚠️  未找到TensorBoard日志")
        
        # 查找实验日志
        log_files = list(output_path.glob("*.log"))
        if log_files:
            print(f"  ✅ 找到 {len(log_files)} 个实验日志文件")
            
            # 简单分析日志
            for log_file in log_files:
                self._analyze_log_file(log_file)
        else:
            print("  ⚠️  未找到实验日志文件")
        
        return True
    
    def _analyze_log_file(self, log_path: Path):
        """分析单个日志文件"""
        try:
            with open(log_path, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()
            
            # 统计关键事件
            events = {
                "神经元死亡事件": content.count("neuron death") + content.count("神经元死亡"),
                "神经元再生事件": content.count("neuron birth") + content.count("神经元再生"),
                "层级插入事件": content.count("layer insert") + content.count("层级插入"),
                "层级删除事件": content.count("layer delet") + content.count("层级删除"),
                "分支生长事件": content.count("branch birth") + content.count("分支生长"),
                "分支死亡事件": content.count("branch death") + content.count("分支死亡"),
            }
            
            has_events = False
            for event_name, count in events.items():
                if count > 0:
                    print(f"     📊 {event_name}: {count} 次")
                    self.test_results["performance_metrics"][event_name] = count
                    has_events = True
            
            if not has_events:
                print("     ℹ️  日志中未发现明显的进化事件标记")
                
        except Exception as e:
            print(f"     ⚠️  日志分析失败: {e}")
    
    def generate_report(self):
        """生成测试报告"""
        print("\n📋 [6/6] 生成测试报告...")
        
        self.test_results["test_completed"] = datetime.now().isoformat()
        
        # 生成JSON报告
        report_path = self.project_root / self.output_dir / "integration_test_report.json"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(self.test_results, f, indent=2, ensure_ascii=False)
        
        print(f"  ✅ JSON报告已保存: {report_path}")
        
        # 生成可读报告
        markdown_report = self._generate_markdown_report()
        report_md_path = self.project_root / self.output_dir / "integration_test_report.md"
        
        with open(report_md_path, 'w', encoding='utf-8') as f:
            f.write(markdown_report)
        
        print(f"  ✅ Markdown报告已保存: {report_md_path}")
        
        # 打印总结
        self._print_summary()
    
    def _generate_markdown_report(self) -> str:
        """生成Markdown格式报告"""
        report = f"""# 生命神经网络全功能集成测试报告

## 测试概览

**测试时间**: {self.test_results.get('test_started', 'N/A')}  
**完成时间**: {self.test_results.get('test_completed', 'N/A')}  
**总用时**: {self.test_results.get('duration_seconds', 0) / 60:.1f} 分钟

## 功能测试矩阵

| 功能模块 | 测试状态 |
|---------|---------|
"""
        for feature, enabled in self.test_results.get("features_tested", {}).items():
            status = "✅ 启用" if enabled else "⚠️ 未启用"
            report += f"| {feature} | {status} |\n"
        
        report += "\n## 性能指标\n\n"
        for metric, value in self.test_results.get("performance_metrics", {}).items():
            report += f"- **{metric}**: {value}\n"
        
        if self.test_results.get("errors"):
            report += "\n## ❌ 错误列表\n\n"
            for error in self.test_results["errors"]:
                report += f"- {error}\n"
        
        if self.test_results.get("warnings"):
            report += "\n## ⚠️ 警告列表\n\n"
            for warning in self.test_results["warnings"]:
                report += f"- {warning}\n"
        
        report += "\n## 下一步建议\n\n"
        report += "1. 查看TensorBoard日志，分析详细的训练曲线\n"
        report += "2. 检查生成的可视化图表，观察网络拓扑演化\n"
        report += "3. 对比不同随机种子的结果，评估稳定性\n"
        report += "4. 如有问题，查看详细日志文件进行排查\n"
        
        return report
    
    def _print_summary(self):
        """打印测试总结"""
        print("\n" + "=" * 70)
        print("📊 测试总结")
        print("=" * 70)
        
        features_tested = self.test_results.get("features_tested", {})
        features_enabled = sum(1 for enabled in features_tested.values() if enabled)
        features_total = len(features_tested)
        
        print(f"\n✅ 功能覆盖: {features_enabled}/{features_total} 个功能已测试")
        
        if self.test_results.get("errors"):
            print(f"❌ 错误数量: {len(self.test_results['errors'])}")
        
        if self.test_results.get("warnings"):
            print(f"⚠️  警告数量: {len(self.test_results['warnings'])}")
        
        if self.test_results.get("duration_seconds"):
            duration_min = self.test_results["duration_seconds"] / 60
            print(f"⏱️  总用时: {duration_min:.1f} 分钟")
        
        print("\n" + "=" * 70)
        print("🎉 集成测试完成！")
        print("=" * 70)
        
        # 提供下一步指引
        print("\n📚 查看结果:")
        print(f"  - 实验输出: {self.output_dir}")
        print(f"  - TensorBoard: tensorboard --logdir={self.output_dir}/runs")
        print(f"  - 测试报告: {self.output_dir}/integration_test_report.md")
    
    def run(self) -> bool:
        """运行完整测试流程"""
        self.print_banner()
        
        # Step 1: 检查环境
        if not self.check_environment():
            return False
        
        # Step 2: 验证配置
        if not self.verify_config():
            return False
        
        # Step 3: 准备环境
        self.prepare_test_environment()
        
        # Step 4: 运行训练
        training_success = self.run_training()
        
        # Step 5: 分析结果
        self.analyze_results()
        
        # Step 6: 生成报告
        self.generate_report()
        
        return training_success


def main():
    """主函数"""
    tester = LNNIntegrationTester()
    
    try:
        success = tester.run()
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"\n💥 测试过程发生未预期的错误: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

