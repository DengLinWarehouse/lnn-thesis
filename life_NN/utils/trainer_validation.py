"""
训练器验证工具

用于验证PTB和CreditCardFraud训练器是否具备与CIFAR100相同的功能

作者：DengLinWarehouse
"""
import sys
from pathlib import Path
import importlib.util


def check_trainer_features(trainer_path: str, trainer_name: str) -> dict:
    """检查训练器的功能特性"""
    print(f"\n🔍 检查 {trainer_name} 训练器...")
    
    features = {
        'neuron_activity_tracker': False,
        'layer_dynamics_coordinator': False,
        'input_shape_debugging': False,
        'checkpoint_system': False,
        'enhanced_observability': False,
        'safety_mechanisms': False
    }
    
    try:
        with open(trainer_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # 检查神经元活动跟踪器
        if 'NeuronActivityTracker' in content and 'initialize_tracking' in content:
            features['neuron_activity_tracker'] = True
            print("  ✅ 神经元活动跟踪器")
        else:
            print("  ❌ 神经元活动跟踪器")
        
        # 检查层级动态协调器
        if 'create_layer_dynamics_system' in content and '_layer_coordinator' in content:
            features['layer_dynamics_coordinator'] = True
            print("  ✅ 层级动态协调器")
        else:
            print("  ❌ 层级动态协调器")
        
        # 检查输入形状调试
        if 'Input' in content and 'shape before model' in content:
            features['input_shape_debugging'] = True
            print("  ✅ 输入形状调试")
        else:
            print("  ❌ 输入形状调试")
        
        # 检查检查点系统
        if 'checkpoint_dir' in content and 'latest.pth' in content:
            features['checkpoint_system'] = True
            print("  ✅ 检查点系统")
        else:
            print("  ❌ 检查点系统")
        
        # 检查增强观测性
        if ('网络结构发生变化' in content or '层级结构发生变化' in content) and 'network_summary' in content:
            features['enhanced_observability'] = True
            print("  ✅ 增强观测性")
        else:
            print("  ❌ 增强观测性")
        
        # 检查安全机制
        if '_safety_manager' in content and 'safety_mode' in content:
            features['safety_mechanisms'] = True
            print("  ✅ 安全机制")
        else:
            print("  ❌ 安全机制")
        
        # 统计完成度
        completed = sum(features.values())
        total = len(features)
        completion_rate = completed / total * 100
        
        print(f"  📊 功能完成度: {completed}/{total} ({completion_rate:.1f}%)")
        
        if completion_rate == 100:
            print(f"  🎉 {trainer_name} 训练器功能完整！")
        elif completion_rate >= 80:
            print(f"  🟡 {trainer_name} 训练器基本完整，有少量功能缺失")
        else:
            print(f"  🔴 {trainer_name} 训练器需要重要功能补充")
        
        return features
    
    except Exception as e:
        print(f"  ❌ 检查失败: {e}")
        return features


def compare_with_cifar100(ptb_features: dict, credit_features: dict) -> None:
    """与CIFAR100训练器对比"""
    print(f"\n📊 与CIFAR100训练器功能对比:")
    print("=" * 60)
    
    # CIFAR100作为基准（假设功能完整）
    cifar100_features = {key: True for key in ptb_features.keys()}
    
    feature_names = {
        'neuron_activity_tracker': '神经元活动跟踪器',
        'layer_dynamics_coordinator': '层级动态协调器',
        'input_shape_debugging': '输入形状调试',
        'checkpoint_system': '检查点系统',
        'enhanced_observability': '增强观测性',
        'safety_mechanisms': '安全机制'
    }
    
    print(f"{'功能':<20} {'CIFAR100':<10} {'PTB':<10} {'Credit':<10}")
    print("-" * 60)
    
    for feature, name in feature_names.items():
        cifar_status = "✅" if cifar100_features[feature] else "❌"
        ptb_status = "✅" if ptb_features[feature] else "❌"
        credit_status = "✅" if credit_features[feature] else "❌"
        
        print(f"{name:<20} {cifar_status:<10} {ptb_status:<10} {credit_status:<10}")
    
    print("-" * 60)
    
    # 统计
    ptb_completion = sum(ptb_features.values()) / len(ptb_features) * 100
    credit_completion = sum(credit_features.values()) / len(credit_features) * 100
    
    print(f"{'完成度':<20} {'100.0%':<10} {f'{ptb_completion:.1f}%':<10} {f'{credit_completion:.1f}%':<10}")


def generate_improvement_suggestions(features: dict, trainer_name: str) -> None:
    """生成改进建议"""
    missing_features = [name for name, status in features.items() if not status]
    
    if not missing_features:
        print(f"\n🎉 {trainer_name} 训练器功能完整，无需改进！")
        return
    
    print(f"\n🔧 {trainer_name} 训练器改进建议:")
    
    suggestions = {
        'neuron_activity_tracker': [
            "添加 NeuronActivityTracker 导入",
            "在训练循环中初始化跟踪器",
            "调用 update_and_check_report() 方法"
        ],
        'layer_dynamics_coordinator': [
            "添加 create_layer_dynamics_system 导入",
            "初始化 _layer_coordinator 和 _safety_manager",
            "在训练循环中调用 coordinator.step()"
        ],
        'input_shape_debugging': [
            "添加 _prev_shape 变量跟踪",
            "在训练循环中检查形状变化",
            "输出调试信息"
        ],
        'checkpoint_system': [
            "创建 checkpoint_dir",
            "实现检查点保存逻辑",
            "实现检查点恢复逻辑"
        ],
        'enhanced_observability': [
            "添加网络变化观测输出",
            "调用 get_network_summary()",
            "显示任务特定指标"
        ],
        'safety_mechanisms': [
            "初始化安全管理器",
            "处理安全警告",
            "实现回滚机制"
        ]
    }
    
    for feature in missing_features:
        if feature in suggestions:
            print(f"\n  🔨 {feature}:")
            for suggestion in suggestions[feature]:
                print(f"    - {suggestion}")


def main():
    """主函数"""
    print("🔍 生命神经网络训练器功能验证工具")
    print("=" * 60)
    
    # 训练器路径
    base_path = Path(__file__).parent.parent / "trainers"
    ptb_path = base_path / "ptb.py"
    credit_path = base_path / "credit.py"
    
    # 检查训练器
    ptb_features = check_trainer_features(str(ptb_path), "PTB")
    credit_features = check_trainer_features(str(credit_path), "CreditCardFraud")
    
    # 对比分析
    compare_with_cifar100(ptb_features, credit_features)
    
    # 改进建议
    generate_improvement_suggestions(ptb_features, "PTB")
    generate_improvement_suggestions(credit_features, "CreditCardFraud")
    
    print(f"\n✨ 验证完成！")


if __name__ == "__main__":
    main()
