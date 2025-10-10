"""
测试真实活力计算器

验证新的活力计算方法是否正常工作
"""

import sys
import os

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.nn as nn

# 测试导入
try:
    from life_NN.utils.true_vitality_calculator import (
        compute_true_vitality,
        format_vitality_report,
        print_vitality_report
    )
    print("[OK] 成功导入真实活力计算器")
except ImportError as e:
    print(f"[FAILED] 导入失败: {e}")
    sys.exit(1)

# 创建一个简单的测试网络
class TestLifeNetwork(nn.Module):
    """测试用的生命神经网络"""
    
    def __init__(self):
        super().__init__()
        
        # 创建一个带有生命机制的线性层
        self.layer1 = nn.Linear(10, 20)
        self.layer1.life_values = torch.tensor([3.0] * 10 + [6.0] * 10)  # 前10个低生命值，后10个高生命值
        self.layer1.death_threshold = 2.0
        self.layer1.life_max = 10.0
        self.layer1.out_features = 20
        
        self.layer2 = nn.Linear(20, 15)
        self.layer2.life_values = torch.tensor([2.1] * 15)  # 所有神经元都接近死亡阈值
        self.layer2.death_threshold = 2.0
        self.layer2.life_max = 10.0
        self.layer2.out_features = 15

def test_basic_vitality():
    """测试基本活力计算"""
    print("\n" + "="*60)
    print("测试1: 基本活力计算")
    print("="*60)
    
    net = TestLifeNetwork()
    
    # 计算活力
    metrics = compute_true_vitality(net)
    
    print(f"\n[结果]")
    print(f"  存活神经元: {metrics['alive_neurons']}/{metrics['total_params']}")
    print(f"  存活率: {metrics['survival_rate']:.1%}")
    print(f"  真实活力: {metrics['true_vitality']:.1%}")
    print(f"  平均生命值: {metrics['avg_life_value']:.3f}")
    print(f"  健康评分: {metrics['health_score']:.1f}/100")
    print(f"  健康神经元: {metrics['healthy_neurons']}")
    print(f"  濒死神经元: {metrics['dying_neurons']}")
    
    # 验证逻辑
    assert metrics['total_params'] == 35, "参数总数应为35"
    assert metrics['alive_neurons'] == 35, "所有神经元应存活"
    assert metrics['survival_rate'] == 1.0, "存活率应为100%"
    
    print("\n[OK] 基本活力计算测试通过")

def test_formatted_report():
    """测试格式化报告"""
    print("\n" + "="*60)
    print("测试2: 格式化报告")
    print("="*60)
    
    net = TestLifeNetwork()
    metrics = compute_true_vitality(net)
    report = format_vitality_report(metrics, death_count=5, birth_count=10)
    
    print("\n[报告输出]")
    print(report)
    
    print("\n[OK] 格式化报告测试通过")

def test_print_vitality():
    """测试直接打印功能"""
    print("\n" + "="*60)
    print("测试3: 直接打印活力报告")
    print("="*60)
    
    net = TestLifeNetwork()
    
    print("\n[标准报告]")
    print_vitality_report(net, death_count=3, birth_count=8)
    
    print("\n[详细报告（包含分层）]")
    print_vitality_report(net, death_count=3, birth_count=8, show_layer_details=True)
    
    print("\n[OK] 直接打印测试通过")

def test_extreme_cases():
    """测试极端情况"""
    print("\n" + "="*60)
    print("测试4: 极端情况")
    print("="*60)
    
    # 情况1：所有神经元濒死
    net1 = TestLifeNetwork()
    net1.layer1.life_values = torch.tensor([2.05] * 20)  # 刚超过阈值
    net1.layer2.life_values = torch.tensor([2.05] * 15)
    
    metrics1 = compute_true_vitality(net1)
    print(f"\n[情况1: 所有神经元濒死]")
    print(f"  存活率: {metrics1['survival_rate']:.1%}")
    print(f"  真实活力: {metrics1['true_vitality']:.1%}")
    print(f"  濒死神经元: {metrics1['dying_neurons']}")
    assert metrics1['survival_rate'] == 1.0, "存活率应为100%"
    assert metrics1['true_vitality'] < 0.3, "真实活力应很低"
    
    # 情况2：所有神经元健康
    net2 = TestLifeNetwork()
    net2.layer1.life_values = torch.tensor([9.0] * 20)  # 高生命值
    net2.layer2.life_values = torch.tensor([9.0] * 15)
    
    metrics2 = compute_true_vitality(net2)
    print(f"\n[情况2: 所有神经元健康]")
    print(f"  存活率: {metrics2['survival_rate']:.1%}")
    print(f"  真实活力: {metrics2['true_vitality']:.1%}")
    print(f"  健康神经元: {metrics2['healthy_neurons']}")
    assert metrics2['survival_rate'] == 1.0, "存活率应为100%"
    assert metrics2['true_vitality'] > 0.8, "真实活力应很高"
    
    # 情况3：部分神经元死亡
    net3 = TestLifeNetwork()
    net3.layer1.life_values = torch.tensor([1.0] * 10 + [8.0] * 10)  # 前10个死亡
    net3.layer2.life_values = torch.tensor([8.0] * 15)
    
    metrics3 = compute_true_vitality(net3)
    print(f"\n[情况3: 部分神经元死亡]")
    print(f"  存活率: {metrics3['survival_rate']:.1%}")
    print(f"  真实活力: {metrics3['true_vitality']:.1%}")
    print(f"  存活神经元: {metrics3['alive_neurons']}/{metrics3['total_params']}")
    assert metrics3['alive_neurons'] == 25, "应有25个存活神经元"
    assert 0.5 < metrics3['survival_rate'] < 0.8, "存活率应在50-80%之间"
    
    print("\n[OK] 极端情况测试通过")

def test_comparison():
    """对比传统计算和真实活力计算的差异"""
    print("\n" + "="*60)
    print("测试5: 传统 vs 真实活力对比")
    print("="*60)
    
    # 场景1：高存活率但低生命值
    net1 = TestLifeNetwork()
    net1.layer1.life_values = torch.tensor([2.1] * 20)  # 都刚超过阈值
    net1.layer2.life_values = torch.tensor([2.1] * 15)
    
    metrics1 = compute_true_vitality(net1)
    print(f"\n[场景1: 高存活率 + 低生命值]")
    print(f"  传统方法（存活率）: {metrics1['survival_rate']:.1%} - 看起来很好")
    print(f"  真实活力: {metrics1['true_vitality']:.1%} - 实际很危险!")
    print(f"  差异: {(metrics1['survival_rate'] - metrics1['true_vitality']) * 100:.1f}个百分点")
    
    # 场景2：中等存活率但高生命值
    net2 = TestLifeNetwork()
    net2.layer1.life_values = torch.tensor([1.0] * 10 + [9.0] * 10)  # 50%存活但都很健康
    net2.layer2.life_values = torch.tensor([9.0] * 15)
    
    metrics2 = compute_true_vitality(net2)
    print(f"\n[场景2: 中等存活率 + 高生命值]")
    print(f"  传统方法（存活率）: {metrics2['survival_rate']:.1%} - 看起来一般")
    print(f"  真实活力: {metrics2['true_vitality']:.1%} - 实际很健康!")
    print(f"  差异: {(metrics2['true_vitality'] - metrics2['survival_rate']) * 100:.1f}个百分点")
    
    print("\n[OK] 对比测试通过")
    print("\n[洞察] 真实活力能更准确地反映网络的实际健康状况!")

if __name__ == "__main__":
    print("="*60)
    print("真实活力计算器测试套件")
    print("="*60)
    
    try:
        test_basic_vitality()
        test_formatted_report()
        test_print_vitality()
        test_extreme_cases()
        test_comparison()
        
        print("\n" + "="*60)
        print("[SUCCESS] 所有测试通过!")
        print("="*60)
        print("\n真实活力计算器已准备就绪，可以投入使用。")
        
    except Exception as e:
        print(f"\n[ERROR] 测试失败: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

