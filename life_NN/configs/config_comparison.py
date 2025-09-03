"""
配置对比验证工具

确保生命神经网络(LNN)与经典神经网络(Classic NN)的实验配置完全一致，
保证对比实验的科学性和公平性。

主要功能：
1. 加载并对比LNN和Classic NN的配置文件
2. 验证关键参数的一致性（数据集、训练参数、模型结构等）
3. 生成配置差异报告
4. 提供配置同步建议

使用示例：
    python life_NN/configs/config_comparison.py --task cifar100
    python life_NN/configs/config_comparison.py --task ptb --fix-differences
"""
import argparse
import yaml
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional
import json
from datetime import datetime


class ConfigComparator:
    """配置对比器 - 确保LNN与Classic NN配置的一致性"""
    
    def __init__(self):
        self.project_root = Path(__file__).parent.parent.parent
        self.lnn_config_dir = self.project_root / "life_NN" / "configs"
        self.classic_config_dir = self.project_root / "classic_NN" / "configs"
        
        # 需要严格一致的配置键
        self.critical_consistency_keys = [
            'dataset.name',
            'dataset.num_classes', 
            'dataset.input_size',
            'dataset.normalization',
            'dataset.augmentation',
            'train.epochs',
            'train.batch_size',
            'train.optimizer.name',
            'train.optimizer.lr',
            'train.optimizer.weight_decay',
            'train.scheduler',
            'model.backbone',
            'model.head.layers',  # 初始结构必须相同
            'seed_list'
        ]
        
        # 允许不同的配置键（LNN特有）
        self.lnn_specific_keys = [
            'lnn',
            'model.head.type',  # LifeMLP vs MLP
            'model.head.life_config'
        ]
    
    def load_config(self, config_path: Path) -> Dict[str, Any]:
        """加载配置文件"""
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                return yaml.safe_load(f)
        except Exception as e:
            raise ValueError(f"无法加载配置文件 {config_path}: {e}")
    
    def get_nested_value(self, config: Dict[str, Any], key_path: str) -> Any:
        """获取嵌套字典中的值"""
        keys = key_path.split('.')
        value = config
        try:
            for key in keys:
                value = value[key]
            return value
        except (KeyError, TypeError):
            return None
    
    def compare_configs(self, task: str) -> Dict[str, Any]:
        """对比指定任务的LNN和Classic NN配置"""
        # 构建配置文件路径
        if task == 'cifar100':
            lnn_config_path = self.lnn_config_dir / "tasks" / "cifar100.yaml"
            classic_config_path = self.classic_config_dir / "cifar100.yaml"
        elif task == 'ptb':
            lnn_config_path = self.lnn_config_dir / "tasks" / "ptb.yaml"
            classic_config_path = self.classic_config_dir / "ptb.yaml"
        elif task in ['creditcard', 'creditcardfraud']:
            lnn_config_path = self.lnn_config_dir / "tasks" / "creditcardfraud.yaml"
            classic_config_path = self.classic_config_dir / "creditcardfraud.yaml"
        else:
            raise ValueError(f"不支持的任务: {task}")
        
        # 检查文件是否存在
        if not lnn_config_path.exists():
            raise FileNotFoundError(f"LNN配置文件不存在: {lnn_config_path}")
        if not classic_config_path.exists():
            raise FileNotFoundError(f"Classic NN配置文件不存在: {classic_config_path}")
        
        # 加载配置
        lnn_config = self.load_config(lnn_config_path)
        classic_config = self.load_config(classic_config_path)
        
        # 执行对比
        comparison_result = {
            'task': task,
            'timestamp': datetime.now().isoformat(),
            'lnn_config_path': str(lnn_config_path),
            'classic_config_path': str(classic_config_path),
            'differences': [],
            'missing_in_classic': [],
            'consistency_violations': [],
            'warnings': [],
            'is_consistent': True
        }
        
        # 检查关键一致性参数
        for key_path in self.critical_consistency_keys:
            lnn_value = self.get_nested_value(lnn_config, key_path)
            classic_value = self.get_nested_value(classic_config, key_path)
            
            if lnn_value is None and classic_value is None:
                continue
            
            if lnn_value is None:
                comparison_result['missing_in_classic'].append({
                    'key': key_path,
                    'classic_value': classic_value,
                    'severity': 'warning'
                })
                comparison_result['warnings'].append(f"LNN配置中缺少关键参数: {key_path}")
                
            elif classic_value is None:
                comparison_result['missing_in_classic'].append({
                    'key': key_path,
                    'lnn_value': lnn_value,
                    'severity': 'error'
                })
                comparison_result['consistency_violations'].append(f"Classic NN配置中缺少关键参数: {key_path}")
                comparison_result['is_consistent'] = False
                
            elif lnn_value != classic_value:
                comparison_result['differences'].append({
                    'key': key_path,
                    'lnn_value': lnn_value,
                    'classic_value': classic_value,
                    'severity': 'error'
                })
                comparison_result['consistency_violations'].append(
                    f"参数不一致 {key_path}: LNN={lnn_value}, Classic={classic_value}"
                )
                comparison_result['is_consistent'] = False
        
        # 特殊检查：模型头部类型
        lnn_head_type = self.get_nested_value(lnn_config, 'model.head.type')
        classic_head_type = self.get_nested_value(classic_config, 'model.head.type')
        
        if lnn_head_type and classic_head_type:
            if not ((lnn_head_type in ['LifeMLP', 'LifeSequential'] and classic_head_type == 'MLP') or
                    (lnn_head_type == 'LifeLSTM' and classic_head_type == 'LSTM')):
                comparison_result['warnings'].append(
                    f"模型头部类型可能不匹配: LNN={lnn_head_type}, Classic={classic_head_type}"
                )
        
        return comparison_result
    
    def generate_report(self, comparison_result: Dict[str, Any]) -> str:
        """生成配置对比报告"""
        report = []
        report.append("=" * 80)
        report.append(f"配置对比报告 - {comparison_result['task'].upper()}")
        report.append("=" * 80)
        report.append(f"生成时间: {comparison_result['timestamp']}")
        report.append(f"LNN配置: {comparison_result['lnn_config_path']}")
        report.append(f"Classic NN配置: {comparison_result['classic_config_path']}")
        report.append("")
        
        # 总体状态
        if comparison_result['is_consistent']:
            report.append("✅ 配置一致性检查: 通过")
        else:
            report.append("❌ 配置一致性检查: 失败")
        
        report.append("")
        
        # 严重错误
        if comparison_result['consistency_violations']:
            report.append("🚨 严重错误 (必须修复):")
            for violation in comparison_result['consistency_violations']:
                report.append(f"  - {violation}")
            report.append("")
        
        # 参数差异
        if comparison_result['differences']:
            report.append("📊 参数差异详情:")
            for diff in comparison_result['differences']:
                report.append(f"  参数: {diff['key']}")
                report.append(f"    LNN值: {diff['lnn_value']}")
                report.append(f"    Classic值: {diff['classic_value']}")
                report.append(f"    严重性: {diff['severity']}")
                report.append("")
        
        # 缺失参数
        if comparison_result['missing_in_classic']:
            report.append("⚠️  缺失参数:")
            for missing in comparison_result['missing_in_classic']:
                report.append(f"  - {missing['key']} (严重性: {missing['severity']})")
        
        # 警告
        if comparison_result['warnings']:
            report.append("⚠️  警告:")
            for warning in comparison_result['warnings']:
                report.append(f"  - {warning}")
            report.append("")
        
        # 修复建议
        if not comparison_result['is_consistent']:
            report.append("🔧 修复建议:")
            report.append("  1. 确保两个配置文件中的关键参数完全一致")
            report.append("  2. 特别注意数据集配置、训练参数和模型初始结构")
            report.append("  3. 使用 --fix-differences 选项自动修复部分差异")
            report.append("")
        
        report.append("=" * 80)
        
        return "\n".join(report)
    
    def save_report(self, comparison_result: Dict[str, Any], output_dir: Optional[Path] = None) -> Path:
        """保存对比报告"""
        if output_dir is None:
            output_dir = self.project_root / "historical_data_analysis" / "config_reports"
        
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # 生成文件名
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_file = output_dir / f"config_comparison_{comparison_result['task']}_{timestamp}.txt"
        json_file = output_dir / f"config_comparison_{comparison_result['task']}_{timestamp}.json"
        
        # 保存文本报告
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write(self.generate_report(comparison_result))
        
        # 保存JSON数据
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump(comparison_result, f, indent=2, ensure_ascii=False)
        
        return report_file
    
    def fix_differences(self, task: str, comparison_result: Dict[str, Any]) -> bool:
        """尝试自动修复配置差异（仅修复Classic NN配置）"""
        if comparison_result['is_consistent']:
            print("配置已经一致，无需修复")
            return True
        
        print("⚠️  自动修复功能尚未实现")
        print("请手动检查并修复以下配置差异:")
        
        for diff in comparison_result['differences']:
            print(f"  - {diff['key']}: 将Classic NN的 {diff['classic_value']} 改为 {diff['lnn_value']}")
        
        return False


def main():
    parser = argparse.ArgumentParser(description="配置对比验证工具")
    parser.add_argument('--task', required=True, choices=['cifar100', 'ptb', 'creditcard', 'creditcardfraud'],
                       help='要对比的任务')
    parser.add_argument('--output-dir', type=Path, help='报告输出目录')
    parser.add_argument('--fix-differences', action='store_true', help='尝试自动修复差异')
    parser.add_argument('--quiet', action='store_true', help='静默模式，只输出结果')
    
    args = parser.parse_args()
    
    comparator = ConfigComparator()
    
    try:
        # 执行配置对比
        if not args.quiet:
            print(f"正在对比 {args.task} 任务的配置...")
        
        comparison_result = comparator.compare_configs(args.task)
        
        # 生成并显示报告
        if not args.quiet:
            print(comparator.generate_report(comparison_result))
        
        # 保存报告
        report_file = comparator.save_report(comparison_result, args.output_dir)
        if not args.quiet:
            print(f"报告已保存到: {report_file}")
        
        # 尝试修复差异
        if args.fix_differences:
            comparator.fix_differences(args.task, comparison_result)
        
        # 返回状态码
        exit_code = 0 if comparison_result['is_consistent'] else 1
        if args.quiet:
            print("CONSISTENT" if comparison_result['is_consistent'] else "INCONSISTENT")
        
        exit(exit_code)
        
    except Exception as e:
        print(f"错误: {e}")
        exit(2)


if __name__ == "__main__":
    main()
