#!/usr/bin/env python3
"""
生命神经网络项目自动清理脚本 v1.0

这个脚本实现了项目臃肿分析报告中建议的清理操作，包括：
1. 安全的文件备份和删除
2. 分阶段的清理执行
3. 完整的操作日志记录
4. 自动的功能验证

使用方法:
    python cleanup_project.py --stage 1    # 执行第一阶段清理
    python cleanup_project.py --all        # 执行全部清理
    python cleanup_project.py --dry-run    # 预览清理操作
    python cleanup_project.py --backup     # 仅创建备份

作者: Aether Code
版本: v1.0
日期: 2025年9月11日
"""

import os
import sys
import shutil
import argparse
import json
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime
import subprocess

class ProjectCleaner:
    """生命神经网络项目清理器"""
    
    def __init__(self, project_root: str = None, dry_run: bool = False):
        """
        初始化项目清理器
        
        Args:
            project_root: 项目根目录，默认为当前目录
            dry_run: 是否为预览模式，不实际执行删除操作
        """
        self.project_root = Path(project_root) if project_root else Path.cwd()
        self.dry_run = dry_run
        self.backup_dir = self.project_root / f"backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        # 清理统计
        self.stats = {
            'files_deleted': 0,
            'dirs_deleted': 0,
            'space_saved': 0,
            'operations': []
        }
        
        print(f"🧹 项目清理器初始化")
        print(f"📁 项目根目录: {self.project_root}")
        print(f"🔍 预览模式: {'是' if dry_run else '否'}")
        print("=" * 60)
    
    def create_backup(self) -> bool:
        """
        创建项目完整备份
        
        Returns:
            备份是否成功
        """
        try:
            print("📦 创建项目备份...")
            
            if self.dry_run:
                print(f"[预览] 将创建备份到: {self.backup_dir}")
                return True
            
            # 创建备份目录
            self.backup_dir.mkdir(parents=True, exist_ok=True)
            
            # 需要备份的关键目录和文件
            backup_targets = [
                'life_NN/configs/',
                'config/',
                'legacy/',
                'master_launcher.py',
                'life_NN/run_experiment.py',
                'life_NN/trainers/',
                'docs/'
            ]
            
            for target in backup_targets:
                source = self.project_root / target
                if source.exists():
                    dest = self.backup_dir / target
                    if source.is_file():
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(source, dest)
                        print(f"  ✅ 备份文件: {target}")
                    else:
                        shutil.copytree(source, dest, dirs_exist_ok=True)
                        print(f"  ✅ 备份目录: {target}")
            
            print(f"✅ 备份完成: {self.backup_dir}")
            return True
            
        except Exception as e:
            print(f"❌ 备份失败: {e}")
            return False
    
    def clean_python_cache(self) -> None:
        """清理Python缓存文件"""
        print("🐍 清理Python缓存...")
        
        cache_patterns = ['__pycache__', '*.pyc', '*.pyo']
        
        for pattern in cache_patterns:
            if pattern == '__pycache__':
                # 查找所有__pycache__目录
                for cache_dir in self.project_root.rglob('__pycache__'):
                    self._safe_remove(cache_dir, is_dir=True)
            else:
                # 查找编译文件
                for cache_file in self.project_root.rglob(pattern):
                    self._safe_remove(cache_file)
    
    def clean_config_redundancy(self) -> None:
        """清理配置文件冗余"""
        print("⚙️ 清理配置文件冗余...")
        
        # 删除备份配置目录
        backup_config_dir = self.project_root / 'life_NN/configs/backup_original'
        if backup_config_dir.exists():
            self._safe_remove(backup_config_dir, is_dir=True)
        
        # 删除重复的配置管理器
        old_config_manager = self.project_root / 'life_NN/configs/config_manager.py'
        if old_config_manager.exists():
            self._safe_remove(old_config_manager)
        
        # 删除重复的配置模板目录
        template_dir = self.project_root / 'config/templates'
        if template_dir.exists():
            self._safe_remove(template_dir, is_dir=True)
    
    def clean_launcher_redundancy(self) -> None:
        """清理启动器冗余"""
        print("🚀 清理启动器冗余...")
        
        # 删除旧的master_launcher
        master_launcher = self.project_root / 'master_launcher.py'
        if master_launcher.exists():
            self._safe_remove(master_launcher)
        
        # 删除旧的run_experiment
        old_run_experiment = self.project_root / 'life_NN/run_experiment.py'
        if old_run_experiment.exists():
            self._safe_remove(old_run_experiment)
    
    def clean_legacy_systems(self) -> None:
        """清理遗留系统"""
        print("🗂️ 清理遗留系统...")
        
        # 删除legacy目录
        legacy_dir = self.project_root / 'legacy'
        if legacy_dir.exists():
            self._safe_remove(legacy_dir, is_dir=True)
    
    def clean_documentation_redundancy(self) -> None:
        """清理文档冗余"""
        print("📚 清理文档冗余...")
        
        # 删除重复的README文件
        redundant_readmes = [
            'config/templates/README.md',
            'config/templates/advanced/README.md',
            'config/templates/balanced/README.md',
            'config/templates/beginner/README.md',
            'config/templates/enhanced/README.md',
            'life_NN/configs/backup_original/BACKUP_README.md'
        ]
        
        for readme in redundant_readmes:
            readme_path = self.project_root / readme
            if readme_path.exists():
                self._safe_remove(readme_path)
    
    def clean_experiment_residuals(self) -> None:
        """清理实验残留文件"""
        print("🧪 清理实验残留...")
        
        # 清理实验检查点 (保留最新的)
        experiment_dir = self.project_root / 'life_NN/experiments/cifar100/checkpoints'
        if experiment_dir.exists():
            checkpoints = list(experiment_dir.glob('*.pth'))
            if len(checkpoints) > 2:  # 保留best_model.pth和latest.pth
                for checkpoint in checkpoints:
                    if checkpoint.name not in ['best_model.pth', 'latest.pth']:
                        self._safe_remove(checkpoint)
    
    def _safe_remove(self, path: Path, is_dir: bool = False) -> None:
        """
        安全删除文件或目录
        
        Args:
            path: 要删除的路径
            is_dir: 是否为目录
        """
        try:
            if self.dry_run:
                action = "删除目录" if is_dir else "删除文件"
                print(f"  [预览] {action}: {path.relative_to(self.project_root)}")
                return
            
            if path.exists():
                if is_dir:
                    shutil.rmtree(path)
                    self.stats['dirs_deleted'] += 1
                    print(f"  ✅ 删除目录: {path.relative_to(self.project_root)}")
                else:
                    file_size = path.stat().st_size
                    path.unlink()
                    self.stats['files_deleted'] += 1
                    self.stats['space_saved'] += file_size
                    print(f"  ✅ 删除文件: {path.relative_to(self.project_root)}")
                
                self.stats['operations'].append({
                    'action': 'delete',
                    'path': str(path.relative_to(self.project_root)),
                    'type': 'directory' if is_dir else 'file',
                    'timestamp': datetime.now().isoformat()
                })
        
        except Exception as e:
            print(f"  ❌ 删除失败 {path}: {e}")
    
    def execute_stage(self, stage: int) -> bool:
        """
        执行指定阶段的清理
        
        Args:
            stage: 清理阶段 (1-4)
            
        Returns:
            执行是否成功
        """
        print(f"🎯 执行第 {stage} 阶段清理")
        print("-" * 40)
        
        try:
            if stage == 1:
                # 第一阶段: 安全清理
                self.clean_python_cache()
                self.clean_config_redundancy()
                
            elif stage == 2:
                # 第二阶段: 结构优化
                self.clean_launcher_redundancy()
                self.clean_legacy_systems()
                
            elif stage == 3:
                # 第三阶段: 文档整理
                self.clean_documentation_redundancy()
                
            elif stage == 4:
                # 第四阶段: 实验清理
                self.clean_experiment_residuals()
                
            else:
                print(f"❌ 无效的阶段号: {stage}")
                return False
            
            print(f"✅ 第 {stage} 阶段清理完成")
            return True
            
        except Exception as e:
            print(f"❌ 第 {stage} 阶段清理失败: {e}")
            return False
    
    def execute_all_stages(self) -> bool:
        """执行所有阶段的清理"""
        print("🎯 执行全部清理阶段")
        print("=" * 60)
        
        success = True
        for stage in range(1, 5):
            if not self.execute_stage(stage):
                success = False
                break
            print()
        
        return success
    
    def generate_report(self) -> None:
        """生成清理报告"""
        print("📊 生成清理报告")
        print("=" * 60)
        
        if self.dry_run:
            print("🔍 这是预览模式，未实际执行删除操作")
        else:
            print(f"✅ 删除文件数: {self.stats['files_deleted']}")
            print(f"✅ 删除目录数: {self.stats['dirs_deleted']}")
            print(f"✅ 节省空间: {self.stats['space_saved'] / 1024 / 1024:.2f} MB")
        
        print(f"📝 操作记录数: {len(self.stats['operations'])}")
        
        # 保存详细报告
        if not self.dry_run:
            report_file = self.project_root / f"cleanup_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            with open(report_file, 'w', encoding='utf-8') as f:
                json.dump(self.stats, f, indent=2, ensure_ascii=False)
            print(f"📄 详细报告已保存: {report_file}")
    
    def verify_functionality(self) -> bool:
        """验证核心功能完整性"""
        print("🔍 验证核心功能...")
        
        # 检查关键文件是否存在
        critical_files = [
            'life_NN/__init__.py',
            'life_NN/run_unified_experiment.py',
            'life_NN/configs/enhanced_config_manager.py',
            'super_launcher.py'
        ]
        
        missing_files = []
        for file_path in critical_files:
            if not (self.project_root / file_path).exists():
                missing_files.append(file_path)
        
        if missing_files:
            print(f"❌ 关键文件缺失: {missing_files}")
            return False
        
        print("✅ 核心功能验证通过")
        return True

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="生命神经网络项目清理工具")
    parser.add_argument('--stage', type=int, choices=[1, 2, 3, 4], 
                       help='执行指定阶段的清理 (1-4)')
    parser.add_argument('--all', action='store_true', 
                       help='执行所有阶段的清理')
    parser.add_argument('--dry-run', action='store_true', 
                       help='预览模式，不实际执行删除操作')
    parser.add_argument('--backup', action='store_true', 
                       help='仅创建备份，不执行清理')
    parser.add_argument('--project-root', type=str, 
                       help='项目根目录路径')
    
    args = parser.parse_args()
    
    # 创建清理器
    cleaner = ProjectCleaner(args.project_root, args.dry_run)
    
    try:
        # 创建备份
        if not args.dry_run:
            if not cleaner.create_backup():
                print("❌ 备份失败，终止清理操作")
                return 1
        
        if args.backup:
            print("✅ 仅备份模式，清理完成")
            return 0
        
        # 执行清理
        success = False
        if args.stage:
            success = cleaner.execute_stage(args.stage)
        elif args.all:
            success = cleaner.execute_all_stages()
        else:
            print("❌ 请指定 --stage N 或 --all 参数")
            return 1
        
        # 生成报告
        cleaner.generate_report()
        
        # 验证功能
        if not args.dry_run and success:
            if not cleaner.verify_functionality():
                print("⚠️ 功能验证失败，请检查清理结果")
                return 1
        
        if success:
            print("🎉 项目清理成功完成！")
            return 0
        else:
            print("❌ 项目清理执行失败")
            return 1
            
    except KeyboardInterrupt:
        print("\n⚠️ 用户中断清理操作")
        return 1
    except Exception as e:
        print(f"❌ 清理过程发生错误: {e}")
        return 1

if __name__ == "__main__":
    sys.exit(main())
