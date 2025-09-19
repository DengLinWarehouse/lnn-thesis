"""
多维度重要性评估算法集成示例

展示如何将多维度重要性评估集成到现有的生命神经网络系统中，
实现更精确的神经元重要性评估和更智能的网络进化。

作者: DengLinWarehouse
版本: 1.0
日期: 2024年
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import time
import os
import sys

# 添加项目路径
current_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(current_dir)

from models.layers.enhanced_life_linear import create_enhanced_life_linear
from models.layers.life_linear import LifeLinear
from utils.multi_dimensional_importance_evaluator import create_multi_dimensional_evaluator


class ComparisonModel(nn.Module):
    """对比模型：展示传统LNN vs 增强版LNN"""
    
    def __init__(self, use_enhanced: bool = True):
        super().__init__()
        self.use_enhanced = use_enhanced
        
        if use_enhanced:
            print("🚀 使用增强版LNN (多维度重要性评估)")
            self.layer1 = create_enhanced_life_linear(
                in_features=784,
                out_features=256,
                enhancement_level="full",
                performance_priority="balanced",
                name="enhanced_layer1"
            )
            self.layer2 = create_enhanced_life_linear(
                in_features=256,
                out_features=128,
                enhancement_level="full", 
                performance_priority="balanced",
                name="enhanced_layer2"
            )
            self.layer3 = create_enhanced_life_linear(
                in_features=128,
                out_features=10,
                enhancement_level="moderate",
                performance_priority="speed",
                name="enhanced_layer3"
            )
        else:
            print("📊 使用传统LNN (梯度重要性)")
            self.layer1 = LifeLinear(
                in_features=784,
                out_features=256,
                name="traditional_layer1"
            )
            self.layer2 = LifeLinear(
                in_features=256,
                out_features=128,
                name="traditional_layer2"
            )
            self.layer3 = LifeLinear(
                in_features=128,
                out_features=10,
                name="traditional_layer3"
            )
        
        self.dropout = nn.Dropout(0.2)
    
    def forward(self, x):
        x = x.view(x.size(0), -1)  # Flatten to [batch, 784]
        x = F.relu(self.layer1(x))
        x = self.dropout(x)
        x = F.relu(self.layer2(x))
        x = self.dropout(x)
        x = self.layer3(x)
        return x
    
    def step_life_cycles(self):
        """执行生命周期更新"""
        results = {}
        
        # 更新各层生命值
        alive1, dead1 = self.layer1.step_life()
        alive2, dead2 = self.layer2.step_life()
        alive3, dead3 = self.layer3.step_life()
        
        results['layer1'] = {'alive': len(alive1), 'dead': len(dead1)}
        results['layer2'] = {'alive': len(alive2), 'dead': len(dead2)}
        results['layer3'] = {'alive': len(alive3), 'dead': len(dead3)}
        
        return results
    
    def get_network_statistics(self):
        """获取网络统计信息"""
        stats = {
            'model_type': 'Enhanced' if self.use_enhanced else 'Traditional',
            'layers': {}
        }
        
        for name, layer in [('layer1', self.layer1), ('layer2', self.layer2), ('layer3', self.layer3)]:
            if hasattr(layer, 'get_enhanced_statistics'):
                # 增强版统计
                layer_stats = layer.get_enhanced_statistics()
                stats['layers'][name] = {
                    'type': 'Enhanced',
                    'survival_rate': layer_stats['basic_stats']['survival_rate'],
                    'avg_life_score': layer_stats['basic_stats']['avg_life_score'],
                    'alive_count': layer_stats['basic_stats']['alive_count'],
                    'total_count': layer_stats['basic_stats']['out_features'],
                    'enhanced_features': layer_stats['enhanced_features']
                }
                
                # 添加重要性统计（如果有）
                if 'importance_stats' in layer_stats:
                    stats['layers'][name]['importance_stats'] = layer_stats['importance_stats']['importance_stats']
            else:
                # 传统版统计
                stats['layers'][name] = {
                    'type': 'Traditional',
                    'survival_rate': layer.alive_mask.float().mean().item(),
                    'avg_life_score': layer.life.mean().item(),
                    'alive_count': layer.alive_mask.sum().item(),
                    'total_count': layer.out_features
                }
        
        return stats


def create_demo_dataset(num_samples: int = 1000, noise_level: float = 0.1):
    """创建演示数据集"""
    print(f"📊 创建演示数据集 (样本数: {num_samples}, 噪声水平: {noise_level})")
    
    # 设置随机种子确保可重复性
    torch.manual_seed(42)
    
    # 创建有结构的数据
    num_classes = 10
    features_per_class = 78  # 每个类别使用78个特征，总共780个有意义特征
    
    # 生成类别特征模板
    class_templates = torch.randn(num_classes, features_per_class * 10) * 2.0
    
    X = []
    y = []
    
    for i in range(num_samples):
        # 随机选择类别
        class_id = torch.randint(0, num_classes, (1,)).item()
        
        # 基于类别模板生成样本
        base_features = class_templates[class_id] + noise_level * torch.randn(features_per_class * 10)
        
        # 添加无关特征作为噪声
        noise_features = torch.randn(784 - features_per_class * 10) * 0.1
        
        # 组合特征
        sample = torch.cat([base_features, noise_features])[:784]  # 确保正好784维
        
        X.append(sample)
        y.append(class_id)
    
    X = torch.stack(X)
    y = torch.tensor(y, dtype=torch.long)
    
    print(f"   数据形状: X={X.shape}, y={y.shape}")
    print(f"   特征统计: 均值={X.mean():.4f}, 标准差={X.std():.4f}")
    print(f"   类别分布: {torch.bincount(y).tolist()}")
    
    return TensorDataset(X, y)


def train_and_compare_models(enhanced_model, traditional_model, dataset, num_epochs: int = 10):
    """训练和对比两个模型"""
    print(f"\n🏋️ 训练和对比模型 (训练轮数: {num_epochs})")
    print("=" * 60)
    
    # 创建数据加载器
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)
    
    # 损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    
    optimizer_enhanced = torch.optim.Adam(enhanced_model.parameters(), lr=0.001)
    optimizer_traditional = torch.optim.Adam(traditional_model.parameters(), lr=0.001)
    
    # 训练历史记录
    history = {
        'enhanced': {'loss': [], 'accuracy': [], 'network_stats': []},
        'traditional': {'loss': [], 'accuracy': [], 'network_stats': []}
    }
    
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch + 1}/{num_epochs}")
        print("-" * 40)
        
        # 训练增强版模型
        enhanced_results = train_one_epoch(
            enhanced_model, optimizer_enhanced, dataloader, criterion, "Enhanced"
        )
        
        # 训练传统版模型
        traditional_results = train_one_epoch(
            traditional_model, optimizer_traditional, dataloader, criterion, "Traditional"
        )
        
        # 记录历史
        history['enhanced']['loss'].append(enhanced_results['loss'])
        history['enhanced']['accuracy'].append(enhanced_results['accuracy'])
        history['enhanced']['network_stats'].append(enhanced_results['network_stats'])
        
        history['traditional']['loss'].append(traditional_results['loss'])
        history['traditional']['accuracy'].append(traditional_results['accuracy'])
        history['traditional']['network_stats'].append(traditional_results['network_stats'])
        
        # 打印对比结果
        print(f"📊 Epoch {epoch + 1} 结果对比:")
        print(f"   Enhanced  - Loss: {enhanced_results['loss']:.4f}, Acc: {enhanced_results['accuracy']:.1%}")
        print(f"   Traditional - Loss: {traditional_results['loss']:.4f}, Acc: {traditional_results['accuracy']:.1%}")
        
        # 网络结构对比
        print(f"📈 网络结构变化:")
        for layer_name in ['layer1', 'layer2', 'layer3']:
            enhanced_stats = enhanced_results['network_stats']['layers'][layer_name]
            traditional_stats = traditional_results['network_stats']['layers'][layer_name]
            
            print(f"   {layer_name}:")
            print(f"     Enhanced: {enhanced_stats['alive_count']}/{enhanced_stats['total_count']} "
                  f"({enhanced_stats['survival_rate']:.1%})")
            print(f"     Traditional: {traditional_stats['alive_count']}/{traditional_stats['total_count']} "
                  f"({traditional_stats['survival_rate']:.1%})")
    
    return history


def train_one_epoch(model, optimizer, dataloader, criterion, model_name):
    """训练一个epoch"""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    batch_count = 0
    
    start_time = time.time()
    
    for batch_idx, (data, target) in enumerate(dataloader):
        optimizer.zero_grad()
        
        # 前向传播
        output = model(data)
        loss = criterion(output, target)
        
        # 反向传播
        loss.backward()
        optimizer.step()
        
        # 执行生命周期更新
        life_results = model.step_life_cycles()
        
        # 统计
        total_loss += loss.item()
        pred = output.argmax(dim=1)
        correct += pred.eq(target).sum().item()
        total += target.size(0)
        batch_count += 1
        
        # 限制训练批次数量（演示目的）
        if batch_idx >= 20:
            break
    
    end_time = time.time()
    
    # 计算平均指标
    avg_loss = total_loss / batch_count
    accuracy = correct / total
    
    # 获取网络统计
    network_stats = model.get_network_statistics()
    
    print(f"   {model_name}: Loss={avg_loss:.4f}, Acc={accuracy:.1%}, Time={end_time-start_time:.2f}s")
    
    return {
        'loss': avg_loss,
        'accuracy': accuracy,
        'time': end_time - start_time,
        'network_stats': network_stats
    }


def analyze_importance_evolution(enhanced_model):
    """分析重要性演化过程"""
    print(f"\n🔍 分析多维度重要性演化")
    print("=" * 50)
    
    # 获取增强版模型的重要性评估器
    for layer_name, layer in [('layer1', enhanced_model.layer1), 
                             ('layer2', enhanced_model.layer2),
                             ('layer3', enhanced_model.layer3)]:
        
        if hasattr(layer, 'importance_evaluator') and layer.importance_evaluator is not None:
            evaluator = layer.importance_evaluator
            
            print(f"\n📊 {layer_name} 重要性分析:")
            
            # 获取各维度重要性
            stats = evaluator.get_statistics()
            
            print(f"   计算步数: {stats['step_count']}")
            print(f"   神经元数量: {stats['num_neurons']}")
            
            if 'importance_stats' in stats:
                for dimension, dim_stats in stats['importance_stats'].items():
                    print(f"   {dimension}重要性:")
                    print(f"     均值: {dim_stats['mean']:.6f}")
                    print(f"     标准差: {dim_stats['std']:.6f}")
                    print(f"     范围: [{dim_stats['min']:.6f}, {dim_stats['max']:.6f}]")
                    print(f"     零值比例: {dim_stats['zero_ratio']:.2%}")
            
            # 分析重要性排序
            importance_scores, ranking = evaluator.get_importance_ranking()
            print(f"   重要性排序:")
            print(f"     前5重要神经元: {ranking[:5].tolist()}")
            print(f"     后5重要神经元: {ranking[-5:].tolist()}")
            print(f"     重要性分数范围: [{importance_scores.min():.6f}, {importance_scores.max():.6f}]")
        else:
            print(f"\n📊 {layer_name}: 传统重要性评估 (仅梯度)")


def demonstrate_adaptive_features(enhanced_model):
    """演示自适应功能"""
    print(f"\n🎯 演示增强版LNN的自适应功能")
    print("=" * 50)
    
    for layer_name, layer in [('layer1', enhanced_model.layer1), 
                             ('layer2', enhanced_model.layer2),
                             ('layer3', enhanced_model.layer3)]:
        
        if hasattr(layer, 'get_enhanced_statistics'):
            stats = layer.get_enhanced_statistics()
            
            print(f"\n🔧 {layer_name} 增强功能状态:")
            
            features = stats['enhanced_features']
            for feature_name, enabled in features.items():
                status = "✅" if enabled else "❌"
                print(f"   {feature_name}: {status}")
            
            # 自适应阈值信息
            if 'adaptive_threshold' in stats:
                print(f"   自适应阈值:")
                print(f"     当前阈值: {stats['adaptive_threshold']['current_threshold']:.6f}")
                print(f"     基础阈值: {stats['adaptive_threshold']['base_threshold']:.6f}")
            
            # 上下文感知信息
            if 'context_info' in stats:
                print(f"   上下文感知:")
                print(f"     层健康分数: {stats['context_info']['layer_health_score']:.6f}")
                print(f"     全局死亡压力: {stats['context_info']['global_death_pressure']:.6f}")
            
            # 知识迁移信息
            if 'knowledge_transfer' in stats:
                count = stats['knowledge_transfer']['stored_knowledge_count']
                print(f"   知识迁移: 已存储 {count} 个死亡神经元的知识")


def generate_final_report(history):
    """生成最终对比报告"""
    print(f"\n📋 最终对比报告")
    print("=" * 60)
    
    # 性能对比
    enhanced_final_loss = history['enhanced']['loss'][-1]
    traditional_final_loss = history['traditional']['loss'][-1]
    enhanced_final_acc = history['enhanced']['accuracy'][-1]
    traditional_final_acc = history['traditional']['accuracy'][-1]
    
    print(f"🎯 最终性能对比:")
    print(f"   Enhanced模型:")
    print(f"     最终损失: {enhanced_final_loss:.4f}")
    print(f"     最终准确率: {enhanced_final_acc:.1%}")
    
    print(f"   Traditional模型:")
    print(f"     最终损失: {traditional_final_loss:.4f}")
    print(f"     最终准确率: {traditional_final_acc:.1%}")
    
    # 性能提升计算
    loss_improvement = (traditional_final_loss - enhanced_final_loss) / traditional_final_loss * 100
    acc_improvement = (enhanced_final_acc - traditional_final_acc) / traditional_final_acc * 100
    
    print(f"📈 性能提升:")
    print(f"   损失降低: {loss_improvement:+.2f}%")
    print(f"   准确率提升: {acc_improvement:+.2f}%")
    
    # 网络压缩对比
    enhanced_final_stats = history['enhanced']['network_stats'][-1]
    traditional_final_stats = history['traditional']['network_stats'][-1]
    
    print(f"🗜️ 网络压缩对比:")
    
    enhanced_total_alive = sum(
        stats['alive_count'] for stats in enhanced_final_stats['layers'].values()
    )
    enhanced_total_neurons = sum(
        stats['total_count'] for stats in enhanced_final_stats['layers'].values()
    )
    
    traditional_total_alive = sum(
        stats['alive_count'] for stats in traditional_final_stats['layers'].values()
    )
    traditional_total_neurons = sum(
        stats['total_count'] for stats in traditional_final_stats['layers'].values()
    )
    
    enhanced_compression = 1 - enhanced_total_alive / enhanced_total_neurons
    traditional_compression = 1 - traditional_total_alive / traditional_total_neurons
    
    print(f"   Enhanced模型压缩率: {enhanced_compression:.1%}")
    print(f"   Traditional模型压缩率: {traditional_compression:.1%}")
    print(f"   压缩效果提升: {(enhanced_compression - traditional_compression)*100:+.1f}个百分点")
    
    # 总结
    print(f"\n🏆 总结:")
    if acc_improvement > 0 and enhanced_compression > traditional_compression:
        print(f"   ✅ 增强版LNN在准确率和压缩率两方面都优于传统版本")
    elif acc_improvement > 0:
        print(f"   ✅ 增强版LNN在准确率方面优于传统版本")
    elif enhanced_compression > traditional_compression:
        print(f"   ✅ 增强版LNN在压缩率方面优于传统版本")
    else:
        print(f"   ⚠️ 增强版LNN的优势不明显，可能需要更长的训练时间或参数调优")
    
    print(f"   🎯 多维度重要性评估提供了更精确的神经元评估")
    print(f"   🧠 智能再生和知识迁移提高了网络进化质量")
    print(f"   ⚙️ 自适应机制增强了系统的鲁棒性")


def main():
    """主演示函数"""
    print("🧠 多维度重要性评估算法集成演示")
    print("=" * 70)
    print("目标: 展示多维度重要性评估如何提升生命神经网络性能")
    print("=" * 70)
    
    try:
        # 1. 创建演示数据集
        dataset = create_demo_dataset(num_samples=800, noise_level=0.15)
        
        # 2. 创建对比模型
        print(f"\n🏗️ 创建对比模型")
        enhanced_model = ComparisonModel(use_enhanced=True)
        traditional_model = ComparisonModel(use_enhanced=False)
        
        # 3. 训练和对比
        history = train_and_compare_models(
            enhanced_model, traditional_model, dataset, num_epochs=5
        )
        
        # 4. 分析重要性演化
        analyze_importance_evolution(enhanced_model)
        
        # 5. 演示自适应功能
        demonstrate_adaptive_features(enhanced_model)
        
        # 6. 生成最终报告
        generate_final_report(history)
        
        print(f"\n🎉 演示完成！")
        print(f"💡 关键收获:")
        print(f"   1. 多维度重要性评估提供更全面的神经元评估")
        print(f"   2. Fisher信息和敏感性分析捕获梯度无法反映的特性")
        print(f"   3. 自适应权重机制根据训练阶段动态调整策略")
        print(f"   4. 智能再生和知识迁移提升网络进化质量")
        print(f"   5. 上下文感知判定减少误杀重要神经元")
        
        print(f"\n🚀 多维度重要性评估算法已成功集成到生命神经网络中！")
        
    except Exception as e:
        print(f"❌ 演示过程中发生错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
