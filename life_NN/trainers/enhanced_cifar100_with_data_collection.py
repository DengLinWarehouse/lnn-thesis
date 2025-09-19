"""
增强版CIFAR-100训练器 - 集成数据收集器

基于原有cifar100.py训练器，集成数据分析系统的数据收集功能。
采用最小侵入原则，保持原有训练逻辑不变。
"""
from __future__ import annotations

from typing import Dict, List, Optional, Any
import time
import sys
import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR, _LRScheduler
import json

# 导入原有模块
from life_NN.utils.device_utils import get_device
from life_NN.utils.metrics_utils import classification_topk
from life_NN.utils.profiler_utils import step_timer

from life_NN.data.cifar import make_cifar100_loaders
from life_NN.models.backbones import CnnSmall, LifeCnnBackbone
from life_NN.models.layers import LifeSequential, LifeLinear
from life_NN.models.layers.accuracy_guided_life_linear import AccuracyGuidedLifeLinear
from life_NN.utils.accuracy_sensitivity_analyzer import AccuracySensitivityAnalyzer
from life_NN.utils.surgery import surgery_step

# 导入数据收集器
sys.path.append(str(Path(__file__).parent.parent.parent))
from data_analysis.tools.data_collector import TrainingDataCollector


def _build_dynamic_head_from_cfg(cfg: Dict, in_features: int, num_classes: int) -> LifeSequential:
    """构建动态头部（与原版相同）"""
    head_cfg = cfg.get("model", {}).get("head", {})
    layers: List[int] = [int(x) for x in head_cfg.get("layers", [in_features, 512, 256, 128, num_classes])]
    if layers[-1] != int(num_classes):
        raise ValueError(f"Head output dim {layers[-1]} != num_classes {num_classes}")

    lnn_cfg = cfg.get("lnn", {})
    life_decay = float(lnn_cfg.get("life_decay", 1e-3))
    life_threshold = float(lnn_cfg.get("life_threshold", 0.1))
    kill_fraction_max = float(lnn_cfg.get("kill_fraction_max", 0.3))
    
    use_accuracy_guided = cfg.get("accuracy_guided", {}).get("enabled", False)
    
    modules = []
    for i in range(len(layers) - 1):
        in_dim, out_dim = layers[i], layers[i + 1]
        
        if i == len(layers) - 2:  # 输出层
            if use_accuracy_guided:
                layer = AccuracyGuidedLifeLinear(
                    in_dim, out_dim,
                    life_decay=life_decay,
                    life_threshold=life_threshold,
                    kill_fraction_max=0.0  # 输出层保护
                )
            else:
                layer = LifeLinear(
                    in_dim, out_dim,
                    life_decay=life_decay,
                    life_threshold=life_threshold,
                    kill_fraction_max=0.0
                )
        else:  # 隐藏层
            if use_accuracy_guided:
                layer = AccuracyGuidedLifeLinear(
                    in_dim, out_dim,
                    life_decay=life_decay,
                    life_threshold=life_threshold,
                    kill_fraction_max=kill_fraction_max
                )
            else:
                layer = LifeLinear(
                    in_dim, out_dim,
                    life_decay=life_decay,
                    life_threshold=life_threshold,
                    kill_fraction_max=kill_fraction_max
                )
            
        modules.append(layer)
        if i < len(layers) - 2:
            modules.append(nn.ReLU(inplace=True))
    
    return LifeSequential(*modules)


class EnhancedCIFAR100TrainerWithDataCollection:
    """增强版CIFAR-100训练器 - 集成数据收集功能"""
    
    def __init__(self, cfg: Dict):
        self.cfg = cfg
        self.device = get_device()
        
        # 初始化数据收集器
        self.data_collector = TrainingDataCollector("cifar100")
        self._collect_initial_config()
        
        # 训练状态
        self.current_epoch = 0
        self.current_step = 0
        self.best_val_acc = 0.0
        
        # 性能统计
        self.epoch_times = []
        self.memory_usage = []
        
        print(f"✅ 初始化增强版CIFAR-100训练器（集成数据收集）")
        print(f"📊 数据收集器会话ID: {self.data_collector.session_id}")
    
    def _collect_initial_config(self):
        """收集初始配置信息"""
        config_data = {
            # 基础训练参数
            "learning_rate": self.cfg.get("training", {}).get("lr", 0.001),
            "batch_size": self.cfg.get("training", {}).get("batch_size", 64),
            "epochs": self.cfg.get("training", {}).get("epochs", 100),
            "optimizer": self.cfg.get("training", {}).get("optimizer", "Adam"),
            "scheduler": "CosineAnnealingLR",
            
            # LNN核心参数
            "life_threshold": self.cfg.get("lnn", {}).get("life_threshold", 0.1),
            "death_threshold": self.cfg.get("lnn", {}).get("life_threshold", 0.1),  # 使用life_threshold作为death_threshold
            "life_decay": self.cfg.get("lnn", {}).get("life_decay", 1e-3),
            "surgery_interval": self.cfg.get("lnn", {}).get("surgery_interval", 1000),
            "kill_fraction_max": self.cfg.get("lnn", {}).get("kill_fraction_max", 0.3),
            
            # 网络架构参数
            "initial_layers": self.cfg.get("model", {}).get("head", {}).get("layers", [512, 256, 128, 100]),
            "backbone_type": self.cfg.get("model", {}).get("backbone", {}).get("type", "life_cnn"),
            "activation_function": "ReLU",
            "dropout_rate": 0.0,  # CIFAR-100配置中通常不使用dropout
            
            # 准确率指导参数
            "accuracy_guided_enabled": self.cfg.get("accuracy_guided", {}).get("enabled", False),
            "sensitivity_interval": self.cfg.get("accuracy_guided", {}).get("sensitivity_interval", 100),
            
            # 任务特定参数
            "task_name": "cifar100",
            "num_classes": 100,
            "dataset_size": 50000,  # CIFAR-100训练集大小
        }
        
        self.data_collector.collect_hyperparameter_config(config_data)
    
    def _count_alive_neurons(self, model: nn.Module) -> int:
        """统计存活的神经元数量"""
        alive_count = 0
        for module in model.modules():
            if isinstance(module, (LifeLinear, AccuracyGuidedLifeLinear)):
                if hasattr(module, 'life_values'):
                    alive_mask = module.life_values > module.life_threshold
                    alive_count += alive_mask.sum().item()
        return alive_count
    
    def _get_network_depth(self, model: nn.Module) -> int:
        """获取网络深度"""
        depth = 0
        for module in model.modules():
            if isinstance(module, (nn.Linear, LifeLinear, AccuracyGuidedLifeLinear, nn.Conv2d)):
                depth += 1
        return depth
    
    def _get_gradient_norm(self, model: nn.Module) -> float:
        """计算梯度范数"""
        total_norm = 0.0
        param_count = 0
        for p in model.parameters():
            if p.grad is not None:
                param_norm = p.grad.data.norm(2)
                total_norm += param_norm.item() ** 2
                param_count += 1
        
        if param_count > 0:
            return (total_norm ** 0.5)
        return 0.0
    
    def _collect_epoch_data(self, epoch: int, train_metrics: Dict[str, float], 
                           val_metrics: Dict[str, float], model: nn.Module, 
                           optimizer, epoch_time: float):
        """收集每个epoch的训练数据"""
        
        # 计算内存使用
        if torch.cuda.is_available():
            memory_mb = torch.cuda.memory_allocated() / (1024 ** 2)
        else:
            memory_mb = 0.0
        
        # 收集基础指标
        metrics = {
            "train_accuracy": train_metrics.get("accuracy", 0.0),
            "train_loss": train_metrics.get("loss", 0.0),
            "val_accuracy": val_metrics.get("accuracy", 0.0),
            "val_loss": val_metrics.get("loss", 0.0),
            "gradient_norm": self._get_gradient_norm(model),
            "learning_rate": optimizer.param_groups[0]['lr'],
            "epoch_time": epoch_time,
            "memory_usage": memory_mb / 1024,  # 转换为GB
        }
        
        # 收集网络信息
        network_info = {
            "alive_neurons": self._count_alive_neurons(model),
            "network_depth": self._get_network_depth(model),
            "parameters_count": sum(p.numel() for p in model.parameters() if p.requires_grad)
        }
        
        self.data_collector.collect_epoch_data(epoch, metrics, network_info)
        
        # 更新统计
        self.epoch_times.append(epoch_time)
        self.memory_usage.append(memory_mb)
    
    def _collect_surgery_data(self, step: int, model: nn.Module, 
                             accuracy_before: float, accuracy_after: float):
        """收集手术操作数据"""
        
        # 统计手术效果
        dead_neurons = 0
        new_neurons = 0
        modified_layers = []
        
        for name, module in model.named_modules():
            if isinstance(module, (LifeLinear, AccuracyGuidedLifeLinear)):
                if hasattr(module, 'life_values'):
                    dead_mask = module.life_values <= module.life_threshold
                    dead_count = dead_mask.sum().item()
                    if dead_count > 0:
                        dead_neurons += dead_count
                        modified_layers.append(name)
                
                # 检查是否有新生成的神经元（这里简化处理）
                if hasattr(module, '_last_surgery_step') and module._last_surgery_step == step:
                    new_neurons += getattr(module, '_regenerated_count', 0)
        
        surgery_info = {
            "dead_neurons_removed": dead_neurons,
            "new_neurons_added": new_neurons,
            "optimizer_state_migrated": True,  # 假设总是迁移优化器状态
            "accuracy_before": accuracy_before,
            "accuracy_after": accuracy_after,
            "layers_modified": modified_layers
        }
        
        self.data_collector.collect_surgery_data(step, surgery_info)
        
        # 收集结构变化事件
        if dead_neurons > 0:
            self.data_collector.collect_structure_change_event(
                "neuron_death",
                {
                    "step": step,
                    "dead_count": dead_neurons,
                    "layers_affected": modified_layers,
                    "accuracy_impact": accuracy_after - accuracy_before
                }
            )
        
        if new_neurons > 0:
            self.data_collector.collect_structure_change_event(
                "neuron_regeneration",
                {
                    "step": step,
                    "new_count": new_neurons,
                    "layers_affected": modified_layers,
                    "accuracy_impact": accuracy_after - accuracy_before
                }
            )
    
    def _collect_neuron_life_data(self, model: nn.Module):
        """收集神经元生命数据"""
        for layer_idx, (name, module) in enumerate(model.named_modules()):
            if isinstance(module, (LifeLinear, AccuracyGuidedLifeLinear)):
                if hasattr(module, 'life_values'):
                    neuron_data = {
                        "life_values": module.life_values.detach().cpu().tolist(),
                        "importance_scores": getattr(module, 'importance_ema', torch.zeros_like(module.life_values)).detach().cpu().tolist(),
                        "layer_name": name,
                        "layer_size": module.life_values.size(0)
                    }
                    self.data_collector.collect_neuron_life_data(layer_idx, neuron_data)
    
    def train(self):
        """执行训练（集成数据收集）"""
        print("🚀 开始训练（集成数据收集）...")
        
        # 构建数据加载器
        dl_train, dl_val, _ = make_cifar100_loaders(
            path="dataset/CIFAR-100",
            batch_size=self.cfg["training"]["batch_size"],
            download=False
        )
        
        # 构建模型
        backbone_cfg = self.cfg["model"]["backbone"]
        if backbone_cfg["type"] == "life_cnn":
            backbone = LifeCnnBackbone(backbone_cfg)
        else:
            backbone = CnnSmall()
        
        head = _build_dynamic_head_from_cfg(self.cfg, backbone.out_features, 100)
        model = nn.Sequential(backbone, head).to(self.device)
        
        # 构建优化器和调度器
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=self.cfg["training"]["lr"],
            weight_decay=self.cfg["training"].get("weight_decay", 1e-4)
        )
        
        scheduler = CosineAnnealingLR(
            optimizer,
            T_max=self.cfg["training"]["epochs"],
            eta_min=self.cfg["training"].get("lr_min", 1e-6)
        )
        
        criterion = nn.CrossEntropyLoss()
        
        # 敏感性分析器
        sensitivity_analyzer = None
        if self.cfg.get("accuracy_guided", {}).get("enabled", False):
            sensitivity_analyzer = AccuracySensitivityAnalyzer(
                model=model,
                criterion=criterion,
                device=self.device,
                save_dir="accuracy_analysis_reports/cifar100"
            )
        
        # 训练循环
        for epoch in range(self.cfg["training"]["epochs"]):
            epoch_start_time = time.time()
            self.current_epoch = epoch
            
            # 训练阶段
            model.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0
            
            for batch_idx, (data, target) in enumerate(dl_train):
                data, target = data.to(self.device), target.to(self.device)
                
                optimizer.zero_grad()
                output = model(data)
                loss = criterion(output, target)
                loss.backward()
                
                # 执行生命步骤
                for module in model.modules():
                    if hasattr(module, 'step_life'):
                        module.step_life()
                
                optimizer.step()
                
                # 统计
                train_loss += loss.item()
                _, predicted = output.max(1)
                train_total += target.size(0)
                train_correct += predicted.eq(target).sum().item()
                
                self.current_step += 1
                
                # 定期手术
                surgery_interval = self.cfg.get("lnn", {}).get("surgery_interval", 1000)
                if self.current_step % surgery_interval == 0:
                    # 记录手术前准确率
                    model.eval()
                    with torch.no_grad():
                        val_acc_before = self._quick_validation(model, dl_val, criterion)
                    model.train()
                    
                    # 执行手术
                    surgery_step(model, optimizer)
                    
                    # 记录手术后准确率
                    model.eval()
                    with torch.no_grad():
                        val_acc_after = self._quick_validation(model, dl_val, criterion)
                    model.train()
                    
                    # 收集手术数据
                    self._collect_surgery_data(self.current_step, model, val_acc_before, val_acc_after)
                
                # 定期收集神经元生命数据
                if self.current_step % (surgery_interval // 2) == 0:
                    self._collect_neuron_life_data(model)
            
            # 验证阶段
            model.eval()
            val_loss = 0.0
            val_correct = 0
            val_total = 0
            
            with torch.no_grad():
                for data, target in dl_val:
                    data, target = data.to(self.device), target.to(self.device)
                    output = model(data)
                    loss = criterion(output, target)
                    
                    val_loss += loss.item()
                    _, predicted = output.max(1)
                    val_total += target.size(0)
                    val_correct += predicted.eq(target).sum().item()
            
            # 计算指标
            epoch_time = time.time() - epoch_start_time
            train_acc = 100.0 * train_correct / train_total
            val_acc = 100.0 * val_correct / val_total
            train_loss_avg = train_loss / len(dl_train)
            val_loss_avg = val_loss / len(dl_val)
            
            # 收集epoch数据
            train_metrics = {"accuracy": train_acc, "loss": train_loss_avg}
            val_metrics = {"accuracy": val_acc, "loss": val_loss_avg}
            self._collect_epoch_data(epoch, train_metrics, val_metrics, model, optimizer, epoch_time)
            
            # 更新学习率
            scheduler.step()
            
            # 打印进度
            print(f"Epoch {epoch+1}/{self.cfg['training']['epochs']}: "
                  f"Train Acc: {train_acc:.2f}%, Val Acc: {val_acc:.2f}%, "
                  f"Time: {epoch_time:.1f}s")
            
            # 敏感性分析
            if (sensitivity_analyzer and 
                epoch % self.cfg.get("accuracy_guided", {}).get("sensitivity_interval", 10) == 0):
                try:
                    sensitivity_analyzer.analyze_network_sensitivity(
                        step=self.current_step,
                        val_loader=dl_val
                    )
                    print(f"✅ 敏感性分析完成 - Step {self.current_step}")
                except Exception as e:
                    print(f"⚠️ 敏感性分析失败: {e}")
            
            # 更新最佳验证准确率
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
        
        # 训练完成，保存数据
        session_path = self.data_collector.save_training_session()
        print(f"✅ 训练完成！数据已保存到: {session_path}")
        print(f"📊 最佳验证准确率: {self.best_val_acc:.2f}%")
        
        return {
            "best_val_accuracy": self.best_val_acc,
            "session_path": session_path,
            "total_epochs": self.cfg["training"]["epochs"],
            "total_steps": self.current_step
        }
    
    def _quick_validation(self, model: nn.Module, val_loader, criterion) -> float:
        """快速验证（用于手术前后对比）"""
        model.eval()
        correct = 0
        total = 0
        
        # 只使用前几个batch进行快速评估
        max_batches = 10
        with torch.no_grad():
            for batch_idx, (data, target) in enumerate(val_loader):
                if batch_idx >= max_batches:
                    break
                
                data, target = data.to(self.device), target.to(self.device)
                output = model(data)
                _, predicted = output.max(1)
                total += target.size(0)
                correct += predicted.eq(target).sum().item()
        
        return 100.0 * correct / total if total > 0 else 0.0


def train_cifar100_with_data_collection(cfg: Dict) -> Dict[str, Any]:
    """训练CIFAR-100（集成数据收集）的入口函数"""
    trainer = EnhancedCIFAR100TrainerWithDataCollection(cfg)
    return trainer.train()


if __name__ == "__main__":
    # 测试配置
    test_cfg = {
        "training": {
            "lr": 0.001,
            "batch_size": 64,
            "epochs": 5,  # 测试用少量epoch
            "weight_decay": 1e-4,
            "lr_min": 1e-6
        },
        "model": {
            "backbone": {"type": "life_cnn"},
            "head": {"layers": [512, 256, 128, 100]}
        },
        "lnn": {
            "life_threshold": 0.1,
            "life_decay": 1e-3,
            "kill_fraction_max": 0.3,
            "surgery_interval": 500
        },
        "accuracy_guided": {
            "enabled": True,
            "sensitivity_interval": 2
        }
    }
    
    print("🧪 测试增强版CIFAR-100训练器...")
    result = train_cifar100_with_data_collection(test_cfg)
    print(f"🎉 测试完成: {result}")
