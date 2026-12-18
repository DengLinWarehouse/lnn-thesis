# -*- coding: utf-8 -*-
"""
肺炎CT影像识别 - 统一入口
=========================

支持三种 LNN 进化策略的训练和推理：
1. 神经元级进化 (life): Filter级别的剪枝/生长
2. 连接级进化 (sparse): 连接级别的稀疏化
3. 统一融合进化 (unified): 双粒度同时进化

用法:
    # 训练
    python main.py train --mode base      # 训练基础ResNet (对照组)
    python main.py train --mode life      # 训练神经元级进化 ResNet
    python main.py train --mode sparse    # 训练连接级进化 ResNet
    python main.py train --mode unified   # 训练统一融合进化 ResNet
    python main.py train --mode all       # 完整对比实验 (所有模式)
    
    # 预测
    python main.py predict --image path   # 预测单张图片
    python main.py predict --batch path   # 批量预测
    
    # 报告
    python main.py compare --experiments <目录列表>  # 生成对比报告
    python main.py visualize --experiments <目录列表>  # 生成可视化图表

创建日期: 2025-12-26
"""

import os
import sys
import argparse
import torch
from datetime import datetime

# 添加src到路径
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)


def setup_device():
    """设置计算设备"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    return device


def train_base(args):
    """训练基础ResNet (对照组)"""
    from configs import base_config
    from data import get_loaders
    from models import ResNet
    from training import BaseTrainer
    
    device = setup_device()
    
    print("\n" + "=" * 60)
    print("基础 ResNet-50 训练 (对照组)")
    print("=" * 60)
    
    # 数据
    train_loader, test_loader = get_loaders(mode='base')
    if train_loader is None:
        return None
    
    # 模型
    model = ResNet(n_classes=base_config.CLASS_DIM, depth=50)
    print(f"模型参数: {model.count_parameters():,}")
    
    # 实验目录
    experiment_name = args.name if hasattr(args, 'name') and args.name else "Base_ResNet"
    
    # 训练
    trainer = BaseTrainer(
        model, train_loader, test_loader, device,
        experiment_name=experiment_name,
        save_dir=os.path.join(base_config.CHECKPOINT_DIR, 'experiments'),
        early_stopping_patience=getattr(args, 'patience', 0)
    )
    trainer.setup_optimizer(lr=base_config.INIT_LR)
    trainer.setup_scheduler('exp', gamma=base_config.LR_DECAY)
    
    history = trainer.train(base_config.EPOCHS, base_config.LOG_GAP)
    
    # 保存模型
    os.makedirs(base_config.CHECKPOINT_DIR, exist_ok=True)
    trainer.save(base_config.MODEL_PATH)
    print(f"\n模型已保存: {base_config.MODEL_PATH}")
    
    # 返回实验报告路径
    report_path = os.path.join(trainer.get_experiment_dir(), 'final_report.json')
    print(f"\n实验报告: {report_path}")
    return report_path


def train_lnn(args, strategy: str = 'unified'):
    """
    训练 LNN 模型
    
    Args:
        args: 命令行参数
        strategy: 进化策略 ('life', 'sparse', 'unified')
    """
    from configs import lnn_config
    from data import get_loaders
    from models.lnn import (
        LifeResNet50, 
        SparseLifeResNet50, 
        UnifiedLifeResNet50,
        AdaptiveEvolutionScheduler,
        EvolutionDataCollector,
        LNNTrainer,
    )
    import torch.nn as nn
    from torch.optim import Adam
    from torch.optim.lr_scheduler import CosineAnnealingLR
    
    device = setup_device()
    
    strategy_names = {
        'life': '神经元级进化',
        'sparse': '连接级进化',
        'unified': '统一融合进化',
    }
    
    strategy_models = {
        'life': LifeResNet50,
        'sparse': SparseLifeResNet50,
        'unified': UnifiedLifeResNet50,
    }
    
    print("\n" + "=" * 60)
    print(f"{strategy_names[strategy]} ResNet-50 训练")
    print("=" * 60)
    
    # 数据
    train_loader, test_loader = get_loaders(mode='lnn')
    if train_loader is None:
        return None
    
    # 模型
    ModelClass = strategy_models[strategy]
    model = ModelClass(num_classes=lnn_config.NUM_CLASSES)
    model = model.to(device)
    
    initial_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"初始参数量: {initial_params:,}")
    
    # 实验名称
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    experiment_name = args.name if hasattr(args, 'name') and args.name else f"{strategy.capitalize()}ResNet_{timestamp}"
    
    # 优化器
    optimizer = Adam(model.parameters(), lr=lnn_config.TRAINING_CONFIG.get('learning_rate', 0.001))
    criterion = nn.CrossEntropyLoss()
    
    # 调度器
    epochs = lnn_config.EPOCHS
    lr_scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=0.00001)
    
    evolution_scheduler = AdaptiveEvolutionScheduler(
        total_epochs=epochs,
        exploration_ratio=0.3,
        convergence_ratio=0.5,
        exploration_prune_ratio=0.15,
        exploration_grow_ratio=0.08,
    )
    
    # 训练器
    save_dir = os.path.join(lnn_config.OUTPUT_CONFIG['model_dir'], 'experiments', strategy)
    
    trainer = LNNTrainer(
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        train_loader=train_loader,
        val_loader=test_loader,
        evolution_scheduler=evolution_scheduler,
        lr_scheduler=lr_scheduler,
        model_type=strategy,
        device=str(device),
        save_dir=save_dir,
        experiment_name=experiment_name,
        early_stopping_patience=getattr(args, 'patience', 10),
    )
    
    # 训练
    results = trainer.train(epochs)
    
    print("\n" + "=" * 60)
    print(f"{strategy_names[strategy]} 训练完成!")
    print("=" * 60)
    print(f"最佳验证准确率: {results['best_val_acc']:.4f}")
    print(f"实验目录: {results['experiment_dir']}")
    
    return results['experiment_dir']


def train_all(args):
    """训练所有模式并生成对比报告"""
    print("\n" + "=" * 60)
    print("完整对比实验: Base vs Life vs Sparse vs Unified")
    print("=" * 60)
    
    results = {}
    
    # 训练基础模型
    print("\n[1/4] 训练基础 ResNet-50...")
    args.name = "Base_Comparison"
    results['base'] = train_base(args)
    
    # 训练神经元级进化
    print("\n[2/4] 训练神经元级进化 ResNet-50...")
    args.name = "Life_Comparison"
    results['life'] = train_lnn(args, 'life')
    
    # 训练连接级进化
    print("\n[3/4] 训练连接级进化 ResNet-50...")
    args.name = "Sparse_Comparison"
    results['sparse'] = train_lnn(args, 'sparse')
    
    # 训练统一融合进化
    print("\n[4/4] 训练统一融合进化 ResNet-50...")
    args.name = "Unified_Comparison"
    results['unified'] = train_lnn(args, 'unified')
    
    print("\n" + "=" * 60)
    print("🎉 所有实验完成!")
    print("=" * 60)
    for name, path in results.items():
        print(f"  {name}: {path}")
    
    return results


def predict(args):
    """预测"""
    from configs import lnn_config, base_config
    from inference import Predictor
    
    device = setup_device()
    
    # 确定模型类型和路径
    if args.model:
        model_path = args.model
    else:
        model_path = os.path.join(lnn_config.OUTPUT_CONFIG['model_dir'],
                                 lnn_config.OUTPUT_CONFIG['best_model_name'])
    
    if not os.path.exists(model_path):
        print(f"错误: 模型不存在: {model_path}")
        return
    
    # 加载模型
    checkpoint = torch.load(model_path, map_location=device)
    model_type = checkpoint.get('model_type', 'unified')
    
    from models.lnn import LifeResNet50, SparseLifeResNet50, UnifiedLifeResNet50
    
    model_classes = {
        'life': LifeResNet50,
        'sparse': SparseLifeResNet50,
        'unified': UnifiedLifeResNet50,
    }
    
    ModelClass = model_classes.get(model_type, UnifiedLifeResNet50)
    model = ModelClass(num_classes=lnn_config.NUM_CLASSES)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    print(f"\n已加载模型: {model_path}")
    print(f"模型类型: {model_type}")
    
    # 执行预测
    if args.image:
        if not os.path.exists(args.image):
            print(f"错误: 图片不存在: {args.image}")
            return
        
        from PIL import Image
        from torchvision import transforms
        
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        image = Image.open(args.image).convert('RGB')
        input_tensor = transform(image).unsqueeze(0).to(device)
        
        with torch.no_grad():
            output = model(input_tensor)
            probs = torch.softmax(output, dim=1)
            pred_class = output.argmax(dim=1).item()
            confidence = probs[0][pred_class].item()
        
        label_dict = lnn_config.LAB_DICT
        pred_label = label_dict.get(str(pred_class), str(pred_class))
        
        print(f"\n预测结果: {pred_label}")
        print(f"置信度: {confidence:.2%}")
    
    elif args.batch:
        if not os.path.isdir(args.batch):
            print(f"错误: 文件夹不存在: {args.batch}")
            return
        
        from PIL import Image
        from torchvision import transforms
        import glob
        
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        image_files = glob.glob(os.path.join(args.batch, '*.png')) + \
                      glob.glob(os.path.join(args.batch, '*.jpg')) + \
                      glob.glob(os.path.join(args.batch, '*.jpeg'))
        
        if not image_files:
            print(f"未找到图片文件")
            return
        
        label_dict = lnn_config.LAB_DICT
        
        print(f"\n{'文件名':<40} {'预测结果':<15} {'置信度':<10}")
        print("-" * 65)
        
        for img_path in image_files:
            image = Image.open(img_path).convert('RGB')
            input_tensor = transform(image).unsqueeze(0).to(device)
            
            with torch.no_grad():
                output = model(input_tensor)
                probs = torch.softmax(output, dim=1)
                pred_class = output.argmax(dim=1).item()
                confidence = probs[0][pred_class].item()
            
            pred_label = label_dict.get(str(pred_class), str(pred_class))
            print(f"{os.path.basename(img_path):<40} {pred_label:<15} {confidence:.2%}")
    
    else:
        print("请使用 --image 或 --batch 参数指定预测目标")


def compare(args):
    """生成对比报告"""
    from utils import ComparisonReportGenerator
    
    print("\n" + "=" * 60)
    print("生成对比报告")
    print("=" * 60)
    
    if not args.experiments:
        print("错误: 请提供实验目录列表")
        print("用法: python main.py compare --experiments dir1 dir2 ...")
        return
    
    for exp_dir in args.experiments:
        if not os.path.isdir(exp_dir):
            print(f"警告: 目录不存在: {exp_dir}")
    
    output_dir = args.output if args.output else "./comparison_reports"
    generator = ComparisonReportGenerator(output_dir)
    
    report_path = generator.generate_multi_experiment_report(args.experiments)
    print(f"\n对比报告已生成: {report_path}")


def visualize(args):
    """生成可视化图表"""
    from models.lnn import LNNVisualizer
    
    print("\n" + "=" * 60)
    print("生成可视化图表")
    print("=" * 60)
    
    if not args.experiments:
        print("错误: 请提供实验目录列表")
        print("用法: python main.py visualize --experiments dir1 dir2 ...")
        return
    
    output_dir = args.output if args.output else "./visualizations"
    visualizer = LNNVisualizer(output_dir)
    
    results = visualizer.generate_comparison_charts(args.experiments)
    
    print("\n生成的图表:")
    for name, path in results.items():
        print(f"  • {name}: {path}")


def main():
    parser = argparse.ArgumentParser(
        description='肺炎CT影像识别 - LNN 三种进化策略',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 训练不同策略
  python main.py train --mode base      # 基础ResNet (对照组)
  python main.py train --mode life      # 神经元级进化
  python main.py train --mode sparse    # 连接级进化
  python main.py train --mode unified   # 统一融合进化 (推荐)
  python main.py train --mode all       # 所有模式对比实验
  
  # 预测
  python main.py predict --image test.png
  python main.py predict --batch ./test_images/
        """
    )
    subparsers = parser.add_subparsers(dest='command', help='子命令')
    
    # train命令
    train_parser = subparsers.add_parser('train', help='训练模型')
    train_parser.add_argument('--mode', choices=['base', 'life', 'sparse', 'unified', 'all'], 
                             default='unified', 
                             help='训练模式: base(基础), life(神经元级), sparse(连接级), unified(统一融合), all(全部)')
    train_parser.add_argument('--name', type=str, help='实验名称')
    train_parser.add_argument('--patience', type=int, default=10, help='早停耐心值')
    
    # predict命令
    pred_parser = subparsers.add_parser('predict', help='预测')
    pred_parser.add_argument('--model', type=str, help='模型路径')
    pred_parser.add_argument('--image', type=str, help='单张图片路径')
    pred_parser.add_argument('--batch', type=str, help='批量预测文件夹')
    
    # compare命令
    compare_parser = subparsers.add_parser('compare', help='生成对比报告')
    compare_parser.add_argument('--experiments', nargs='+', help='实验目录列表')
    compare_parser.add_argument('--output', type=str, help='输出目录')
    
    # visualize命令
    vis_parser = subparsers.add_parser('visualize', help='生成可视化图表')
    vis_parser.add_argument('--experiments', nargs='+', help='实验目录列表')
    vis_parser.add_argument('--output', type=str, default='./visualizations', help='输出目录')
    
    args = parser.parse_args()
    
    if args.command == 'train':
        if args.mode == 'base':
            train_base(args)
        elif args.mode == 'life':
            train_lnn(args, 'life')
        elif args.mode == 'sparse':
            train_lnn(args, 'sparse')
        elif args.mode == 'unified':
            train_lnn(args, 'unified')
        elif args.mode == 'all':
            train_all(args)
    elif args.command == 'predict':
        predict(args)
    elif args.command == 'compare':
        compare(args)
    elif args.command == 'visualize':
        visualize(args)
    else:
        parser.print_help()
        print("\n" + "=" * 60)
        print("LNN 三种进化策略说明")
        print("=" * 60)
        print("""
  1. 神经元级进化 (--mode life)
     - 粒度: Filter/Neuron 级别
     - 方法: 基于 Fisher 信息评估重要性
     - 效果: 高效压缩，一次删除大量参数
     
  2. 连接级进化 (--mode sparse)
     - 粒度: 单个权重/连接 级别
     - 方法: 基于 Taylor 一阶近似评估重要性
     - 效果: 精确剪枝，保留重要连接
     
  3. 统一融合进化 (--mode unified) ★ 推荐
     - 粒度: 同时支持神经元级 + 连接级
     - 方法: 双粒度同时进化
     - 效果: 结合两种策略的优势
        """)


if __name__ == '__main__':
    main()
