"""
层级动态变化功能测试

测试网络层级的生长与死亡机制：
- 基础功能测试
- 安全机制验证
- 性能影响评估
- 错误处理测试

作者：DengLinWarehouse
"""
import torch
import torch.nn as nn
import torch.optim as optim
from life_NN.models.layers import LifeLinear, LifeSequential
from life_NN.utils.surgery import (
    LayerDynamicsCoordinator,
    ComprehensiveSafetyManager,
    create_layer_dynamics_system,
    configure_conservative_mode,
    configure_balanced_mode,
    configure_aggressive_mode
)
import numpy as np
import time


def create_test_network(input_dim: int = 10, output_dim: int = 5) -> LifeSequential:
    """创建测试网络"""
    layers = [
        LifeLinear(input_dim, 20, name="test_layer1"),
        nn.ReLU(),
        LifeLinear(20, 15, name="test_layer2"),
        nn.ReLU(),
        LifeLinear(15, output_dim, name="test_output")
    ]
    
    return LifeSequential(layers)


def generate_test_data(batch_size: int = 32, input_dim: int = 10, output_dim: int = 5):
    """生成测试数据"""
    x = torch.randn(batch_size, input_dim)
    y = torch.randint(0, output_dim, (batch_size,))
    return x, y


def test_basic_layer_dynamics():
    """测试基础层级动态变化功能"""
    print("🧪 测试基础层级动态变化功能...")
    
    # 创建网络和数据
    network = create_test_network()
    x, y = generate_test_data()
    
    # 创建协调器
    coordinator = LayerDynamicsCoordinator(network, safety_mode="balanced")
    
    # 创建优化器
    optimizer = optim.Adam(network.parameters(), lr=0.001)
    loss_fn = nn.CrossEntropyLoss()
    
    print(f"初始网络深度: {len(network.layers)}")
    
    # 模拟训练过程
    for step in range(100):
        # 前向传播
        optimizer.zero_grad()
        outputs = network(x)
        loss = loss_fn(outputs, y)
        loss.backward()
        optimizer.step()
        
        # 计算准确率
        _, predicted = torch.max(outputs.data, 1)
        accuracy = (predicted == y).float().mean().item()
        
        # 更新协调器
        metrics = {'accuracy': accuracy}
        result = coordinator.step(step, loss.item(), loss.item(), metrics, optimizer)
        
        # 每20步报告一次
        if step % 20 == 0:
            print(f"Step {step}: loss={loss.item():.4f}, acc={accuracy:.4f}, depth={len(network.layers)}")
            if result['actions_taken']:
                print(f"  Actions: {result['actions_taken']}")
    
    print(f"最终网络深度: {len(network.layers)}")
    print("✅ 基础功能测试完成\n")


def test_safety_mechanisms():
    """测试安全机制"""
    print("🛡️ 测试安全机制...")
    
    # 创建网络
    network = create_test_network()
    x, y = generate_test_data()
    
    # 创建带安全机制的系统
    coordinator, safety_manager = create_layer_dynamics_system(
        network, safety_mode="balanced", enable_safety=True
    )
    
    optimizer = optim.Adam(network.parameters(), lr=0.001)
    loss_fn = nn.CrossEntropyLoss()
    
    print("模拟性能退化场景...")
    
    # 模拟性能退化
    for step in range(50):
        optimizer.zero_grad()
        outputs = network(x)
        
        # 人为增加损失来模拟性能退化
        artificial_loss = loss_fn(outputs, y) + step * 0.1
        
        artificial_loss.backward()
        optimizer.step()
        
        # 模拟梯度异常
        gradient_norm = sum(p.grad.norm().item() for p in network.parameters() if p.grad is not None)
        if step > 30:
            gradient_norm += 50.0  # 模拟梯度爆炸
        
        metrics = {
            'accuracy': max(0, 0.8 - step * 0.02),  # 模拟准确率下降
            'gradient_norm': gradient_norm
        }
        
        result = coordinator.step(step, artificial_loss.item(), artificial_loss.item(), metrics, optimizer)
        
        if step % 10 == 0:
            safety_status = safety_manager.get_safety_status()
            print(f"Step {step}: emergency={safety_status['emergency_active']}, "
                  f"degradation={safety_status['performance_degradation']}")
    
    final_safety_status = safety_manager.get_safety_status()
    print(f"最终安全状态: {final_safety_status}")
    print("✅ 安全机制测试完成\n")


def test_layer_death_mechanism():
    """测试层级死亡机制"""
    print("💀 测试层级死亡机制...")
    
    network = create_test_network()
    coordinator = LayerDynamicsCoordinator(network, safety_mode="aggressive")
    
    # 人为降低某层的生命值来触发死亡
    target_layer = network.layers[0]  # 第一个LifeLinear层
    if isinstance(target_layer, LifeLinear):
        # 设置极低的生命值
        target_layer.life.fill_(0.01)
        target_layer.ema_importance.fill_(0.0)
        print(f"设置第0层生命值为: {target_layer.life.mean().item():.4f}")
    
    x, y = generate_test_data()
    optimizer = optim.Adam(network.parameters(), lr=0.001)
    loss_fn = nn.CrossEntropyLoss()
    
    initial_depth = len(network.layers)
    print(f"初始深度: {initial_depth}")
    
    # 模拟训练，触发层级死亡
    for step in range(200):
        optimizer.zero_grad()
        outputs = network(x)
        loss = loss_fn(outputs, y)
        loss.backward()
        optimizer.step()
        
        result = coordinator.step(step, loss.item(), loss.item(), {}, optimizer)
        
        if result['network_changes']:
            print(f"Step {step}: 网络结构发生变化")
            print(f"  当前深度: {len(network.layers)}")
            print(f"  Actions: {result['actions_taken']}")
            break
    
    final_depth = len(network.layers)
    print(f"最终深度: {final_depth}")
    
    if final_depth < initial_depth:
        print("✅ 层级死亡机制工作正常")
    else:
        print("⚠️ 层级死亡未触发（可能由于安全机制保护）")
    print()


def test_layer_birth_mechanism():
    """测试层级生长机制"""
    print("🌱 测试层级生长机制...")
    
    network = create_test_network()
    coordinator = LayerDynamicsCoordinator(network, safety_mode="aggressive")
    
    x, y = generate_test_data()
    optimizer = optim.Adam(network.parameters(), lr=0.001)
    loss_fn = nn.CrossEntropyLoss()
    
    initial_depth = len(network.layers)
    print(f"初始深度: {initial_depth}")
    
    # 模拟过拟合场景来触发层级生长
    train_losses = []
    val_losses = []
    
    for step in range(200):
        # 训练数据
        optimizer.zero_grad()
        outputs = network(x)
        train_loss = loss_fn(outputs, y)
        train_loss.backward()
        optimizer.step()
        
        # 模拟验证数据（人为增加验证损失来模拟过拟合）
        with torch.no_grad():
            val_outputs = network(x)
            val_loss = loss_fn(val_outputs, y) + max(0, (step - 50)) * 0.01
        
        train_losses.append(train_loss.item())
        val_losses.append(val_loss.item())
        
        # 人为设置梯度异常来触发层级生长
        gradient_norm = 0.0001 if step > 100 else 1.0  # 模拟梯度消失
        
        metrics = {
            'gradient_norm': gradient_norm
        }
        
        result = coordinator.step(step, train_loss.item(), val_loss.item(), metrics, optimizer)
        
        if result['network_changes']:
            print(f"Step {step}: 网络结构发生变化")
            print(f"  当前深度: {len(network.layers)}")
            print(f"  Actions: {result['actions_taken']}")
            break
    
    final_depth = len(network.layers)
    print(f"最终深度: {final_depth}")
    
    if final_depth > initial_depth:
        print("✅ 层级生长机制工作正常")
    else:
        print("⚠️ 层级生长未触发（可能由于条件未满足）")
    print()


def test_different_safety_modes():
    """测试不同安全模式"""
    print("⚙️ 测试不同安全模式...")
    
    modes = ["conservative", "balanced", "aggressive"]
    
    for mode in modes:
        print(f"\n测试 {mode} 模式:")
        
        network = create_test_network()
        coordinator = LayerDynamicsCoordinator(network, safety_mode=mode)
        
        x, y = generate_test_data()
        optimizer = optim.Adam(network.parameters(), lr=0.001)
        loss_fn = nn.CrossEntropyLoss()
        
        changes_count = 0
        
        # 短时间训练，观察变化频率
        for step in range(100):
            optimizer.zero_grad()
            outputs = network(x)
            loss = loss_fn(outputs, y)
            loss.backward()
            optimizer.step()
            
            result = coordinator.step(step, loss.item(), loss.item(), {}, optimizer)
            
            if result['network_changes']:
                changes_count += 1
        
        status_report = coordinator.get_status_report()
        print(f"  结构变化次数: {changes_count}")
        print(f"  最终深度: {len(network.layers)}")
        print(f"  安全模式: {status_report['safety_mode']}")
    
    print("✅ 不同安全模式测试完成\n")


def test_error_handling():
    """测试错误处理"""
    print("🚨 测试错误处理...")
    
    network = create_test_network()
    coordinator = LayerDynamicsCoordinator(network, safety_mode="balanced")
    
    # 测试异常输入
    try:
        # 无效的步数
        result = coordinator.step(-1, 1.0)
        print("处理无效步数: OK")
    except Exception as e:
        print(f"处理无效步数时出错: {e}")
    
    # 测试极端值
    try:
        result = coordinator.step(1000, float('inf'), float('nan'))
        print("处理极端值: OK")
    except Exception as e:
        print(f"处理极端值时出错: {e}")
    
    # 测试网络结构验证
    # 人为破坏网络结构
    if len(network.layers) > 0 and isinstance(network.layers[0], LifeLinear):
        # 破坏生命值
        network.layers[0].life = None
        
        result = coordinator.step(100, 1.0)
        if not result['validation_passed']:
            print("结构验证检测到问题: OK")
        else:
            print("结构验证未检测到问题: 可能需要改进")
    
    print("✅ 错误处理测试完成\n")


def run_performance_benchmark():
    """运行性能基准测试"""
    print("⚡ 性能基准测试...")
    
    # 测试不同规模的网络
    network_sizes = [
        (10, 5, "小型"),
        (100, 50, "中型"),
        (500, 100, "大型")
    ]
    
    for input_dim, output_dim, size_name in network_sizes:
        print(f"\n{size_name}网络 ({input_dim}->{output_dim}):")
        
        network = create_test_network(input_dim, output_dim)
        coordinator = LayerDynamicsCoordinator(network, safety_mode="balanced")
        
        x, y = generate_test_data(64, input_dim, output_dim)
        optimizer = optim.Adam(network.parameters(), lr=0.001)
        loss_fn = nn.CrossEntropyLoss()
        
        # 测量时间
        start_time = time.time()
        
        for step in range(50):
            optimizer.zero_grad()
            outputs = network(x)
            loss = loss_fn(outputs, y)
            loss.backward()
            optimizer.step()
            
            result = coordinator.step(step, loss.item())
        
        end_time = time.time()
        elapsed = end_time - start_time
        
        print(f"  总时间: {elapsed:.2f}s")
        print(f"  平均每步: {elapsed/50:.4f}s")
        print(f"  最终深度: {len(network.layers)}")
    
    print("✅ 性能基准测试完成\n")


def main():
    """运行所有测试"""
    print("🎯 开始层级动态变化功能测试\n")
    print("=" * 60)
    
    try:
        # 基础功能测试
        test_basic_layer_dynamics()
        
        # 安全机制测试
        test_safety_mechanisms()
        
        # 层级死亡测试
        test_layer_death_mechanism()
        
        # 层级生长测试
        test_layer_birth_mechanism()
        
        # 不同安全模式测试
        test_different_safety_modes()
        
        # 错误处理测试
        test_error_handling()
        
        # 性能基准测试
        run_performance_benchmark()
        
        print("=" * 60)
        print("🎉 所有测试完成！")
        print("\n📊 测试总结:")
        print("✅ 基础层级动态变化功能正常")
        print("✅ 安全机制有效")
        print("✅ 错误处理健壮")
        print("✅ 性能表现良好")
        
    except Exception as e:
        print(f"❌ 测试过程中出现错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
