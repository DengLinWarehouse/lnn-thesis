"""
重构版CIFAR-100增强训练器

基于BaseEnhancedTrainer基类，专注于CIFAR-100任务特定的实现。
大幅减少重复代码，提升可维护性。

作者: DengLinWarehouse
版本: v2.0 - 重构版
日期: 2025年9月19日
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR, _LRScheduler
from torch.utils.data import DataLoader

from .base_enhanced_trainer import BaseEnhancedTrainer
from life_NN.utils.metrics_utils import classification_topk
from life_NN.data.cifar import make_cifar100_loaders
from life_NN.models.backbones import CnnSmall, LifeCnnBackbone
from life_NN.models.layers import LifeSequential, LifeLinear
from life_NN.models.layers.accuracy_guided_life_linear import AccuracyGuidedLifeLinear
from life_NN.utils.accuracy_sensitivity_analyzer import AccuracySensitivityAnalyzer


def _build_dynamic_head_from_cfg(cfg: Dict, in_features: int, num_classes: int) -> LifeSequential:
    """构建动态头部（CIFAR-100特定）"""
    head_cfg = cfg.get("model", {}).get("head", {})
    layers: List[int] = [int(x) for x in head_cfg.get("layers", [in_features, 512, 256, 128, num_classes])]
    if layers[-1] != int(num_classes):
        raise ValueError(f"Head output dim {layers[-1]} != num_classes {num_classes}")

    lnn_cfg = cfg.get("lnn", {})
    life_decay = float(lnn_cfg.get("life_decay", 1e-3))
    life_threshold = float(lnn_cfg.get("life_threshold", 0.1))
    kill_fraction_max = float(lnn_cfg.get("kill_fraction_max", 0.3))
    
    use_accuracy_guided = cfg.get("accuracy_guided", {}).get("enabled", False)
    
    life_layers = []
    for i in range(len(layers) - 1):
        if use_accuracy_guided and i == len(layers) - 2:  # 最后一层保护
            layer = AccuracyGuidedLifeLinear(
                layers[i], layers[i+1],
                life_init=1.0,
                life_decay=life_decay,
                death_threshold=life_threshold,
                kill_fraction_max=kill_fraction_max,
                name=f"head_guided_{i}"
            )
        else:
            layer = LifeLinear(
                layers[i], layers[i+1],
                life_init=1.0,
                life_decay=life_decay,
                death_threshold=life_threshold,
                kill_fraction_max=kill_fraction_max,
                name=f"head_{i}"
            )
        life_layers.append(layer)
        
        # 添加激活函数（除了最后一层）
        if i < len(layers) - 2:
            life_layers.append(nn.ReLU(inplace=True))
    
    return LifeSequential(*life_layers)


class EnhancedCIFAR100Trainer(BaseEnhancedTrainer):
    """重构版CIFAR-100增强训练器"""
    
    def __init__(self, cfg: Dict):
        super().__init__(cfg, "cifar100")
        self.best_metric_name = "top1_accuracy"
        
        # CIFAR-100特定配置
        self.num_classes = 100
        self.input_size = (3, 32, 32)
        
        # 准确率指导相关
        self.use_accuracy_guided = cfg.get("accuracy_guided", {}).get("enabled", False)
        if self.use_accuracy_guided:
            print("🎯 启用准确率指导进化")
    
    def _prepare_data(self) -> Tuple[DataLoader, DataLoader]:
        """准备CIFAR-100数据"""
        print("📊 加载CIFAR-100数据集...")
        
        data_cfg = self.cfg.get("data", {})
        batch_size = data_cfg.get("batch_size", 128)
        num_workers = data_cfg.get("num_workers", 4)
        
        train_loader, val_loader = make_cifar100_loaders(
            batch_size=batch_size,
            num_workers=num_workers,
            data_dir="dataset/CIFAR-100"
        )
        
        print(f"  ✅ 训练集: {len(train_loader.dataset)} 样本")
        print(f"  ✅ 验证集: {len(val_loader.dataset)} 样本")
        
        return train_loader, val_loader
    
    def _build_model(self) -> nn.Module:
        """构建CIFAR-100模型"""
        model_cfg = self.cfg.get("model", {})
        backbone_type = model_cfg.get("backbone", "cnn_small")
        
        print(f"🏗️ 构建模型: {backbone_type}")
        
        # 构建主干网络
        if backbone_type == "cnn_small":
            backbone = CnnSmall()
            in_features = 512  # CnnSmall的输出特征数
        elif backbone_type == "life_cnn":
            backbone = LifeCnnBackbone(
                input_channels=3,
                life_config=self.cfg.get("lnn", {})
            )
            in_features = backbone.get_output_features()
        else:
            raise ValueError(f"Unknown backbone: {backbone_type}")
        
        # 构建动态头部
        dynamic_head = _build_dynamic_head_from_cfg(self.cfg, in_features, self.num_classes)
        
        # 组合模型
        model = nn.Sequential(backbone, dynamic_head)
        
        # 计算参数数量
        total_params = sum(p.numel() for p in model.parameters())
        print(f"📈 模型参数总量: {total_params:,}")
        
        return model
    
    def _build_optimizer(self, model: nn.Module) -> torch.optim.Optimizer:
        """构建优化器"""
        train_cfg = self.cfg.get("training", {})
        lr = train_cfg.get("learning_rate", 1e-3)
        weight_decay = train_cfg.get("weight_decay", 1e-4)
        
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        print(f"⚙️ 优化器: Adam (lr={lr}, weight_decay={weight_decay})")
        
        return optimizer
    
    def _build_scheduler(self, optimizer: torch.optim.Optimizer) -> Optional[_LRScheduler]:
        """构建学习率调度器"""
        train_cfg = self.cfg.get("training", {})
        use_scheduler = train_cfg.get("use_cosine_scheduler", True)
        
        if use_scheduler:
            T_max = train_cfg.get("epochs", 100)
            eta_min = train_cfg.get("learning_rate", 1e-3) * 0.01
            scheduler = CosineAnnealingLR(optimizer, T_max=T_max, eta_min=eta_min)
            print(f"📈 学习率调度: CosineAnnealing (T_max={T_max}, eta_min={eta_min})")
            return scheduler
        
        return None
    
    def _build_criterion(self) -> nn.Module:
        """构建损失函数"""
        criterion = nn.CrossEntropyLoss()
        print("🎯 损失函数: CrossEntropyLoss")
        return criterion
    
    def _compute_metrics(self, model: nn.Module, data_loader: DataLoader) -> Dict[str, float]:
        """计算CIFAR-100评估指标"""
        model.eval()
        correct_1 = 0
        correct_5 = 0
        total = 0
        
        with torch.no_grad():
            for data, target in data_loader:
                data, target = data.to(self.device), target.to(self.device)
                output = model(data)
                
                # 计算Top-1和Top-5准确率
                pred_1, pred_5 = classification_topk(output, target, topk=(1, 5))
                correct_1 += pred_1
                correct_5 += pred_5
                total += target.size(0)
        
        return {
            "top1_accuracy": correct_1 / total,
            "top5_accuracy": correct_5 / total
        }
    
    def _compute_metrics_from_tensors(self, outputs: torch.Tensor, 
                                    targets: torch.Tensor) -> Dict[str, float]:
        """从张量计算CIFAR-100指标"""
        pred_1, pred_5 = classification_topk(outputs, targets, topk=(1, 5))
        total = targets.size(0)
        
        return {
            "top1_accuracy": pred_1 / total,
            "top5_accuracy": pred_5 / total
        }
    
    def _format_epoch_log(self, epoch: int, train_metrics: Dict[str, float], 
                         val_metrics: Dict[str, float], epoch_time: float) -> str:
        """格式化CIFAR-100训练日志"""
        log_parts = [
            f"epoch={epoch}",
            f"val_top1={val_metrics.get('top1_accuracy', 0.0)*100:.2f}%",
            f"val_top5={val_metrics.get('top5_accuracy', 0.0)*100:.2f}%",
            f"train_loss={train_metrics.get('loss', 0.0):.4f}",
            f"train_acc={train_metrics.get('accuracy', 0.0)*100:.2f}%",
            f"time={epoch_time:.1f}s"
        ]
        return " ".join(log_parts)
    
    def _perform_surgery(self, model: nn.Module, optimizer: torch.optim.Optimizer) -> Dict[str, Any]:
        """执行网络手术（CIFAR-100特定）"""
        surgery_info = super()._perform_surgery(model, optimizer)
        
        # CIFAR-100特定的手术后处理
        if surgery_info:
            pre_stats = surgery_info.get("pre_surgery", {})
            post_stats = surgery_info.get("post_surgery", {})
            
            alive_change = post_stats.get("alive_neurons", 0) - pre_stats.get("alive_neurons", 0)
            if alive_change != 0:
                print(f"🔧 网络手术完成: 神经元变化 {alive_change:+d}")
        
        return surgery_info


def train(cfg: Dict) -> None:
    """CIFAR-100训练入口函数"""
    trainer = EnhancedCIFAR100Trainer(cfg)
    trainer.train()


if __name__ == "__main__":
    # 简单测试
    test_cfg = {
        "model": {"backbone": "cnn_small"},
        "training": {"epochs": 5, "learning_rate": 1e-3},
        "data": {"batch_size": 32},
        "lnn": {"surgery_interval": 100}
    }
    train(test_cfg)
