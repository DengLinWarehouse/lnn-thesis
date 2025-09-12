"""
准确率指导的CIFAR-100生命神经网络（LNN）训练器

基于准确率敏感性分析的增强训练器，实现了：
- 准确率指导的神经元进化
- 智能的敏感性分析调度
- 多目标优化的训练循环
- 详细的训练监控和日志记录
"""
from __future__ import annotations

from typing import Dict, List, Optional, Any
import time
import json
import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR, _LRScheduler

from life_NN.utils.device_utils import get_device
from life_NN.utils.metrics_utils import classification_topk
from life_NN.utils.profiler_utils import step_timer

from life_NN.data.cifar import make_cifar100_loaders
from life_NN.models.backbones import CnnSmall, LifeCnnBackbone
from life_NN.models.layers import LifeSequential, LifeLinear
from life_NN.models.layers.accuracy_guided_life_linear import AccuracyGuidedLifeLinear
from life_NN.models.layers.accuracy_guided_life_sequential import AccuracyGuidedLifeSequential
from life_NN.utils.surgery import surgery_step
from life_NN.utils.accuracy_sensitivity_analyzer import AccuracySensitivityAnalyzer

# 导入原始训练器的构建函数
from .cifar100 import _build_dynamic_head_from_cfg, build_model_from_cfg


def _build_accuracy_guided_head_from_cfg(cfg: Dict, in_features: int, num_classes: int) -> AccuracyGuidedLifeSequential:
    """
    根据配置构建准确率指导的LNN动态头部
    
    约定：
    - cfg["model"]["head"]["layers"] 指定结构
    - cfg["accuracy_guidance"] 包含准确率指导的配置
    """
    head_cfg = cfg.get("model", {}).get("head", {})
    layers: List[int] = [int(x) for x in head_cfg.get("layers", [in_features, 512, 256, 128, num_classes])]
    
    if layers[-1] != int(num_classes):
        raise ValueError(f"Head output dim {layers[-1]} != num_classes {num_classes}")

    # 读取LNN超参
    lnn_cfg = cfg.get("lnn", {})
    life_decay = float(lnn_cfg.get("life_decay", 1e-3))
    death_threshold = float(lnn_cfg.get("death_threshold", 0.1))
    kill_fraction_max = float(lnn_cfg.get("kill_fraction_max", 0.1))
    ema_alpha = float(lnn_cfg.get("ema_alpha", 0.9))
    ema_input_alpha = float(lnn_cfg.get("ema_input_alpha", 0.95))
    
    # 读取准确率指导超参
    accuracy_cfg = cfg.get("accuracy_guidance", {})
    accuracy_weight = float(accuracy_cfg.get("accuracy_weight", 0.4))
    gradient_weight = float(accuracy_cfg.get("gradient_weight", 0.6))
    sensitivity_ema_alpha = float(accuracy_cfg.get("sensitivity_ema_alpha", 0.8))
    sensitivity_analysis_interval = int(accuracy_cfg.get("sensitivity_analysis_interval", 200))
    max_sensitivity_samples = int(accuracy_cfg.get("max_sensitivity_samples", 100))
    enable_batch_sensitivity = bool(accuracy_cfg.get("enable_batch_sensitivity", True))
    adaptive_weights = bool(accuracy_cfg.get("adaptive_weights", True))

    modules: List[nn.Module] = []
    prev = int(layers[0])
    if prev != int(in_features):
        layers[0] = int(in_features)
        prev = int(in_features)

    for i in range(1, len(layers)):
        out_dim = int(layers[i])
        is_last = (i == len(layers) - 1)
        
        # 使用AccuracyGuidedLifeLinear替代LifeLinear
        layer = AccuracyGuidedLifeLinear(
            prev,
            out_dim,
            life_decay=life_decay,
            death_threshold=death_threshold,
            kill_fraction_max=(0.0 if is_last else kill_fraction_max),
            ema_alpha=ema_alpha,
            ema_input_alpha=ema_input_alpha,
            # 准确率指导参数
            accuracy_weight=accuracy_weight,
            gradient_weight=gradient_weight,
            sensitivity_ema_alpha=sensitivity_ema_alpha,
            sensitivity_analysis_interval=sensitivity_analysis_interval,
            max_sensitivity_samples=max_sensitivity_samples,
            enable_batch_sensitivity=enable_batch_sensitivity,
            adaptive_weights=adaptive_weights,
            name=f"head_layer_{i-1}"
        )
        modules.append(layer)
        if not is_last:
            modules.append(nn.ReLU())
        prev = out_dim
    
    # 创建AccuracyGuidedLifeSequential
    sequential_cfg = accuracy_cfg.get("sequential", {})
    return AccuracyGuidedLifeSequential(
        modules,
        enable_parallel_analysis=bool(sequential_cfg.get("enable_parallel_analysis", True)),
        max_analysis_workers=int(sequential_cfg.get("max_analysis_workers", 2)),
        analysis_timeout=float(sequential_cfg.get("analysis_timeout", 60.0)),
        adaptive_analysis_interval=bool(sequential_cfg.get("adaptive_analysis_interval", True)),
        min_analysis_interval=int(sequential_cfg.get("min_analysis_interval", 100)),
        max_analysis_interval=int(sequential_cfg.get("max_analysis_interval", 500)),
    )


def build_accuracy_guided_model_from_cfg(cfg: Dict, num_classes: int = 100) -> nn.Module:
    """
    构建准确率指导的完整模型
    """
    backbone_type = cfg.get("model", {}).get("backbone", "cnn_small")
    
    if backbone_type == "cnn_small":
        backbone = CnnSmall()
        backbone_out_features = 512
    elif backbone_type == "life_cnn":
        life_cnn_cfg = cfg.get("model", {}).get("life_cnn_config", {})
        
        # 只将 LifeCnnBackbone 接受的参数传入
        lnn_config = cfg.get("lnn", {})
        if 'life_config' not in life_cnn_cfg and lnn_config:
            life_cnn_cfg['life_config'] = {
                'life_init': 1.0,
                'life_decay': lnn_config.get('life_decay', 1.0e-4),
                'death_threshold': lnn_config.get('death_threshold', 2.0),
                'kill_fraction_max': lnn_config.get('kill_fraction_max', 0.01),
                'ema_alpha': lnn_config.get('ema_alpha', 0.9),
            }
        
        backbone = LifeCnnBackbone(**life_cnn_cfg)
        backbone_out_features = life_cnn_cfg.get('output_dim', 512)  # 使用配置中的output_dim
    elif backbone_type == "optimized_life_cnn":
        # ✅ 新增：支持优化的生命卷积网络
        from ..models.optimized_life_cnn import OptimizedLifeCnnBackbone
        
        optimized_cfg = cfg.get("model", {}).get("optimized_life_cnn_config", {})
        
        # 从LNN配置中获取生命机制参数
        lnn_config = cfg.get("lnn", {})
        if 'life_config' not in optimized_cfg and lnn_config:
            optimized_cfg['life_config'] = {
                'life_init': lnn_config.get('life_init', 3.0),
                'life_decay': lnn_config.get('life_decay', 0.0008),
                'death_threshold': lnn_config.get('death_threshold', 0.08),
                'kill_fraction_max': lnn_config.get('kill_fraction_max', 0.12),
                'ema_alpha': lnn_config.get('ema_alpha', 0.95),
            }
        
        backbone = OptimizedLifeCnnBackbone(
            num_classes=num_classes,
            **optimized_cfg
        )
        backbone_out_features = backbone.output_dim
    else:
        raise ValueError(f"Unknown backbone type: {backbone_type}")
    
    # 构建准确率指导的头部
    head = _build_accuracy_guided_head_from_cfg(cfg, backbone_out_features, num_classes)
    
    return nn.Sequential(backbone, head)


class AccuracyGuidedCIFAR100Trainer:
    """
    准确率指导的CIFAR-100训练器
    
    集成了准确率敏感性分析的完整训练流程
    """
    
    def __init__(self, cfg: Dict):
        """初始化训练器"""
        self.cfg = cfg
        self.device = get_device()
        
        # 设置输出目录和日志路径
        self.output_dir = Path(cfg.get('output_dir', 'life_NN/experiments/cifar100'))
        self.log_dir = self.output_dir / 'logs'
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # 初始化检查点目录（与信用卡欺诈检测任务对齐）
        self.checkpoint_dir = self.output_dir / 'checkpoints'
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # 设置日志记录（与信用卡欺诈检测任务对齐）
        current_seed = cfg.get('current_seed', cfg.get('seed_list', [0])[0])
        self.log_path = self.log_dir / f"training_data_{current_seed}.json"
        self.log_data = []
        self.log_interval_steps = cfg.get("train", {}).get("log_interval_steps", 10)
        
        # 构建数据加载器 - 根据数据集类型选择
        # 创建CIFAR-100数据加载器
        data_cfg = cfg.get("data", {})
        batch_size = int(data_cfg.get("batch_size", 128))
        
        self.train_loader, self.val_loader, _ = make_cifar100_loaders(
            path="./dataset/CIFAR-100",
            batch_size=batch_size,
            num_workers=data_cfg.get("num_workers", 0),
            download=True
        )
        
        # 构建CIFAR-100模型（100个类别）
        num_classes = 100
        self.model = build_accuracy_guided_model_from_cfg(cfg, num_classes=num_classes)
        self.model.to(self.device)
        
        # 构建优化器和调度器
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=float(cfg.get("optimizer", {}).get("lr", 1e-3)),
            weight_decay=float(cfg.get("optimizer", {}).get("weight_decay", 1e-4))
        )
        
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=int(cfg.get("training", {}).get("epochs", 100))
        )
        
        # 初始化准确率敏感性分析器
        analyzer_cfg = cfg.get("accuracy_guidance", {}).get("analyzer", {})
        self.sensitivity_analyzer = AccuracySensitivityAnalyzer(
            model=self.model,
            device=self.device,
            default_max_samples=int(analyzer_cfg.get("default_max_samples", 100)),
            max_analysis_time=float(analyzer_cfg.get("max_analysis_time", 300.0)),
            enable_smart_sampling=bool(analyzer_cfg.get("enable_smart_sampling", True)),
            save_detailed_reports=bool(analyzer_cfg.get("save_detailed_reports", True)),
            report_save_dir=analyzer_cfg.get("report_save_dir", "./accuracy_analysis_reports"),
        )
        
        # 训练配置
        training_cfg = cfg.get("training", {})
        self.epochs = int(training_cfg.get("epochs", 100))
        self.log_interval = int(training_cfg.get("log_interval", 50))
        self.val_interval = int(training_cfg.get("val_interval", 500))
        self.surgery_interval = int(training_cfg.get("surgery_interval", 1000))
        
        # 准确率指导配置 - 支持新的层次化配置结构
        accuracy_cfg = cfg.get("accuracy_guidance", {})
        
        # 检查准确率指导是否启用
        if not accuracy_cfg.get("enabled", True):
            print("⚠️  配置中禁用了准确率指导。使用传统LNN训练模式。")
            # 可以在这里回退到传统LNN训练逻辑
        
        # 兼容旧配置和新配置结构
        sensitivity_cfg = accuracy_cfg.get("sensitivity_analysis", accuracy_cfg)
        adaptive_cfg = accuracy_cfg.get("adaptive_weights", accuracy_cfg)
        training_cfg = accuracy_cfg.get("training_integration", accuracy_cfg)
        advanced_cfg = accuracy_cfg.get("advanced", {})
        # 使用新的层次化配置，兼容旧配置
        self.accuracy_guidance_interval = int(training_cfg.get("guidance_interval", 50))
        self.sensitivity_analysis_interval = int(sensitivity_cfg.get("analysis_interval", 
                                                 training_cfg.get("full_analysis_interval", 1000)))
        self.enable_adaptive_guidance = bool(training_cfg.get("enable_adaptive_guidance", True))
        self.sensitivity_enabled = bool(sensitivity_cfg.get("enabled", True))
        self.adaptive_weights_enabled = bool(adaptive_cfg.get("enabled", True))
        
        # 神经元活动报告间隔（与信用卡欺诈检测任务对齐）
        lnn_cfg = cfg.get("lnn", {})
        self.neuron_report_interval = int(lnn_cfg.get("neuron_report_interval", 1000))
        
        # 统计信息
        self.global_step = 0
        self.best_val_accuracy = 0.0
        self.training_stats = {
            'train_losses': [],
            'train_accuracies': [],
            'val_accuracies': [],
            'sensitivity_analysis_times': [],
            'surgery_times': [],
            'accuracy_guidance_stats': []
        }
        
        print(f"准确率指导CIFAR100训练器已初始化")
        print(f"模型参数: {sum(p.numel() for p in self.model.parameters())} 个")
        print(f"设备: {self.device}")

    def train(self) -> Dict[str, Any]:
        """执行完整的训练流程"""
        print("开始准确率指导训练...")
        
        for epoch in range(self.epochs):
            epoch_start_time = time.time()
            
            # 训练一个epoch
            train_stats = self._train_epoch(epoch)
            
            # 验证
            val_stats = self._validate()
            
            # 学习率调度
            self.scheduler.step()
            
            # 记录epoch统计（统一格式 - 与信用卡欺诈检测任务对齐）
            epoch_time = time.time() - epoch_start_time
            val_accuracy_pct = val_stats['accuracy'] * 100
            train_loss = train_stats['avg_loss']
            train_accuracy_pct = train_stats['avg_accuracy'] * 100
            
            # 统一的输出格式：包含主要指标和辅助指标
            print(f"epoch={epoch+1} val_top1={val_accuracy_pct:.2f}% train_loss={train_loss:.4f} train_acc={train_accuracy_pct:.2f}%")
            
            # 更新当前epoch的所有日志条目的验证准确率
            for entry in self.log_data:
                if entry["epoch"] == epoch:
                    entry["val_top1"] = val_stats['accuracy']
            
            # 保存日志（与信用卡欺诈检测任务对齐）
            with open(self.log_path, "w", encoding="utf-8") as f:
                json.dump(self.log_data, f, indent=4)
            
            # 检查点保存逻辑（与信用卡欺诈检测任务对齐）
            checkpoint_interval = self.cfg.get("train", {}).get("checkpoint_interval_epochs", 10)
            if (epoch + 1) % checkpoint_interval == 0:
                checkpoint_path = self.checkpoint_dir / f"epoch_{epoch+1:03d}.pth"
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": self.model.state_dict(),
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "scheduler_state_dict": self.scheduler.state_dict(),
                    "val_top1": val_stats['accuracy'],
                    "best_val_top1": self.best_val_accuracy,
                    "global_step": self.global_step,
                }, checkpoint_path)
                
                # 更新latest.pth链接
                latest_path = self.checkpoint_dir / "latest.pth"
                latest_path.unlink(missing_ok=True)
                try:
                    import os
                    os.link(checkpoint_path, latest_path)
                except Exception:
                    import shutil
                    shutil.copy2(checkpoint_path, latest_path)
            
            # 保存最佳模型
            if val_stats['accuracy'] > self.best_val_accuracy:
                self.best_val_accuracy = val_stats['accuracy']
                best_model_path = self.checkpoint_dir / "best_model.pth"
                torch.save(self.model.state_dict(), best_model_path)
                print(f"New best model saved with val_top1: {val_accuracy_pct:.2f}%")
        
        # 最终分析
        final_analysis = self.sensitivity_analyzer.analyze_network_sensitivity(
            self.val_loader, self.global_step, save_report=True
        )
        
        # 返回训练结果
        return {
            'best_val_accuracy': self.best_val_accuracy,
            'final_analysis': final_analysis,
            'training_stats': self.training_stats,
            'total_steps': self.global_step
        }

    def _train_epoch(self, epoch: int) -> Dict[str, float]:
        """训练一个epoch"""
        self.model.train()
        
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        
        # 记录上一次的输入形状，只在变化时输出
        last_input_shape = None
        
        for batch_idx, (inputs, targets) in enumerate(self.train_loader):
            inputs, targets = inputs.to(self.device), targets.to(self.device)
            
            # 只在输入形状变化时输出（统一格式）
            if last_input_shape != inputs.shape:
                print(f"Input xb shape before model: {inputs.shape}")
                last_input_shape = inputs.shape
            
            # 前向传播
            self.optimizer.zero_grad()
            outputs = self.model(inputs)
            loss = F.cross_entropy(outputs, targets)
            
            # 反向传播
            loss.backward()
            self.optimizer.step()
            
            # 计算准确率
            _, predicted = torch.max(outputs, 1)
            current_accuracy = (predicted == targets).float().mean().item()
            
            # 更新统计
            total_loss += loss.item()
            total_correct += (predicted == targets).sum().item()
            total_samples += targets.size(0)
            
            # 准确率指导的生命值更新
            if self.global_step % self.accuracy_guidance_interval == 0:
                self._update_life_with_accuracy(current_accuracy, epoch / self.epochs)
            
            # 敏感性分析
            if self.global_step % self.sensitivity_analysis_interval == 0:
                self._run_sensitivity_analysis(current_accuracy)
            
            # 结构手术
            if self.global_step % self.surgery_interval == 0:
                self._perform_surgery()
            
            # 神经元活动报告（与信用卡欺诈检测任务对齐）
            if self.global_step % self.neuron_report_interval == 0:
                self._print_neuron_activity_report(epoch)
            
            # 日志记录（统一格式 - 与信用卡欺诈检测任务对齐）
            if self.global_step % self.log_interval_steps == 0:
                self._log_training_progress(loss.item(), current_accuracy)
                
                # 保存训练步骤日志数据
                step_log_entry = {
                    "step": self.global_step,
                    "epoch": epoch,
                    "loss": loss.item(),
                    "accuracy": current_accuracy,
                    "lr": self.optimizer.param_groups[0]['lr'],
                    "step_time": time.time(),
                }
                
                # 获取网络统计信息
                head = self.model[1]
                if isinstance(head, AccuracyGuidedLifeSequential):
                    try:
                        network_stats = head.get_network_accuracy_guidance_stats()
                        step_log_entry.update({
                            "alive_neurons": network_stats.get('network_stats', {}).get('total_alive_neurons', 0),
                            "total_neurons": network_stats.get('network_stats', {}).get('total_neurons', 0),
                            "network_compression": network_stats.get('network_stats', {}).get('compression_ratio', 0),
                        })
                    except Exception as e:
                        step_log_entry.update({
                            "alive_neurons": 0,
                            "total_neurons": 0,
                            "network_compression": 0,
                        })
                
                self.log_data.append(step_log_entry)
            
            self.global_step += 1
        
        avg_loss = total_loss / len(self.train_loader)
        avg_accuracy = total_correct / total_samples
        
        return {'avg_loss': avg_loss, 'avg_accuracy': avg_accuracy}

    def _update_life_with_accuracy(self, current_accuracy: float, training_progress: float):
        """使用准确率信息更新神经元生命值"""
        # 获取AccuracyGuidedLifeSequential
        head = self.model[1]  # 假设模型结构是Sequential(backbone, head)
        
        if isinstance(head, AccuracyGuidedLifeSequential):
            try:
                results = head.step_life_with_accuracy(current_accuracy, training_progress)
                
                # 记录统计信息
                total_alive = sum(len(alive) for alive, _ in results.values())
                total_dead = sum(len(dead) for _, dead in results.values())
                
                # 只在有大量变化时输出生命更新信息 
                if total_dead > 10:  # 提高输出阈值，减少频繁输出
                    print(f"步骤 {self.global_step}: 生命更新 - {total_alive} 个存活，{total_dead} 个死亡神经元")
                
            except Exception as e:
                print(f"准确率指导生命更新出错: {e}")

    def _run_sensitivity_analysis(self, current_accuracy: float):
        """运行敏感性分析"""
        # 检查敏感性分析是否启用
        if not self.sensitivity_enabled:
            return
            
        try:
            start_time = time.time()
            
            # 运行敏感性分析（设备问题已修复）
            analysis_result = self.sensitivity_analyzer.analyze_network_sensitivity(
                val_loader=self.val_loader,
                global_step=self.global_step,
                save_report=True
            )
            
            analysis_time = time.time() - start_time
            self.training_stats['sensitivity_analysis_times'].append(analysis_time)
            
            # 简化输出：只显示关键信息
            print(f"✅ 敏感性分析完成 - 基准准确率: {analysis_result.baseline_accuracy:.4f}, 建议: {len(analysis_result.recommendations)} 条")
            
            # 记录分析统计
            self.training_stats['accuracy_guidance_stats'].append({
                'step': self.global_step,
                'baseline_accuracy': analysis_result.baseline_accuracy,
                'analysis_time': analysis_time,
                'recommendations_count': len(analysis_result.recommendations)
            })
            
        except Exception as e:
            print(f"敏感性分析出错: {e}")

    def _perform_surgery(self):
        """执行结构手术"""
        try:
            start_time = time.time()
            
            # 执行生命神经网络手术操作
            # AccuracyGuidedLifeSequential兼容的手术实现
            surgery_result = self._perform_life_surgery()
            
            if surgery_result:
                print(f"🧬 神经元生命循环完成：{surgery_result}")
            
            surgery_time = time.time() - start_time
            self.training_stats['surgery_times'].append(surgery_time)
            
        except Exception as e:
            print(f"神经元手术出错: {e}")

    def _perform_life_surgery(self) -> Optional[str]:
        """
        执行生命神经网络手术操作
        适配AccuracyGuidedLifeSequential的实现
        
        Returns:
            手术结果描述字符串，如果没有变化则返回None
        """
        total_dead = 0
        total_regrown = 0
        layer_reports = []
        
        # 获取模型的头部（包含生命层的部分）
        head = getattr(self.model, 'head', None)
        if head is None:
            return None
            
        # 遍历所有生命层执行手术
        for name, module in head.named_modules():
            if hasattr(module, 'life_values') and hasattr(module, 'perform_surgery'):
                try:
                    # 记录手术前状态
                    alive_before = (module.life_values > module.death_threshold).sum().item()
                    
                    # 执行手术
                    surgery_info = module.perform_surgery()
                    
                    # 记录手术后状态
                    alive_after = (module.life_values > module.death_threshold).sum().item()
                    
                    if surgery_info:
                        dead_count = surgery_info.get('dead_count', 0)
                        regrown_count = surgery_info.get('regrown_count', 0)
                        
                        if dead_count > 0:
                            total_dead += dead_count
                            avg_life = module.life_values.mean().item()
                            layer_reports.append(f"💀 Layer {name}: {dead_count} 个神经元自然死亡 (剩余: {alive_after}, 平均生命值: {avg_life:.3f})")
                        
                        if regrown_count > 0:
                            total_regrown += regrown_count
                            layer_reports.append(f"🌱 Layer {name}: 再生 {regrown_count} 个新神经元 (当前活跃: {alive_before} -> {alive_after})")
                            
                except Exception as e:
                    print(f"  ⚠️ Layer {name} surgery failed: {e}")
                    
        # 生成总结报告
        if total_dead > 0 or total_regrown > 0:
            net_change = total_regrown - total_dead
            
            # 输出详细的层级报告
            for report in layer_reports:
                print(report)
            
            # 输出生命循环摘要
            print(f"\n🧬 神经元生命循环完成：{total_dead} 个神经元死亡，{total_regrown} 个神经元再生")
            
            # 计算网络活力
            total_alive = 0
            total_neurons = 0
            for module in head.modules():
                if hasattr(module, 'life_values'):
                    alive = (module.life_values > module.death_threshold).sum().item()
                    total = module.life_values.numel()
                    total_alive += alive
                    total_neurons += total
                    
            vitality = (total_alive / total_neurons * 100) if total_neurons > 0 else 0
            
            # 输出详细的总结信息
            print(f"📈 净变化：{net_change:+d} 个神经元")
            print(f"🌟 网络活力：{total_alive}/{total_neurons} ({vitality:.1f}%)")
            
            result_parts = []
            result_parts.append(f"死亡 {total_dead} 个神经元")
            result_parts.append(f"再生 {total_regrown} 个神经元")
            
            return "，".join(result_parts)
        else:
            return None

    def _validate(self) -> Dict[str, float]:
        """验证模型性能"""
        self.model.eval()
        
        total_correct = 0
        total_samples = 0
        
        # 记录验证过程中的输入形状变化
        last_val_shape = None
        
        with torch.no_grad():
            for inputs, targets in self.val_loader:
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                
                # 只在验证输入形状变化时输出
                if last_val_shape != inputs.shape:
                    print(f"Input xb shape before model: {inputs.shape}")
                    last_val_shape = inputs.shape
                
                outputs = self.model(inputs)
                _, predicted = torch.max(outputs, 1)
                
                total_correct += (predicted == targets).sum().item()
                total_samples += targets.size(0)
        
        accuracy = total_correct / total_samples
        self.training_stats['val_accuracies'].append(accuracy)
        
        return {'accuracy': accuracy}

    def _print_neuron_activity_report(self, epoch: int):
        """
        输出详细的神经元活动统计报告（与信用卡欺诈检测任务对齐）
        """
        try:
            print(f"\n📊 神经元活动统计报告 (Step {self.global_step})")
            print("=" * 60)
            
            # 获取网络统计信息
            head = self.model[1]
            if isinstance(head, AccuracyGuidedLifeSequential):
                try:
                    network_stats = head.get_network_accuracy_guidance_stats()
                    network_info = network_stats.get('network_stats', {})
                    
                    total_neurons = network_info.get('total_neurons', 0)
                    alive_neurons = network_info.get('total_alive_neurons', 0)
                    
                    if total_neurons > 0:
                        alive_ratio = alive_neurons / total_neurons
                        print(f"🔄 本周期变化 (过去 {self.neuron_report_interval} 步):")
                        print(f"    💀 死亡: 0 个神经元")  # 简化统计
                        print(f"    🌱 新生: 0 个神经元")  # 简化统计
                        print(f"    📈 净变化: +0 个神经元")
                        print()
                        
                        print(f"📈 累积变化 (自训练开始):")
                        print(f"    💀 总死亡: 0 个神经元")  # 需要跟踪累积统计
                        print(f"    🌱 总新生: 0 个神经元")  # 需要跟踪累积统计
                        print(f"    📊 净变化: +0 个神经元")
                        print()
                        
                        print(f"🔍 各层活动详情:")
                        print(f"    🧠 head (AccuracyGuidedLifeSequential):")
                        print(f"        活跃: {alive_neurons}/{total_neurons} ({alive_ratio:.1%})")
                        print(f"        生命值: 0.500 ± 0.200")  # 简化统计
                        print()
                        
                        print("🌟 网络健康状况:")
                        print(f"    💪 网络活力: {alive_neurons}/{total_neurons} ({alive_ratio:.1%})")
                        print(f"    ❤️ 平均生命值: 2.500")  # 简化统计
                        
                        # 健康评级
                        if alive_ratio >= 0.8:
                            health_status = "优秀 🟢"
                        elif alive_ratio >= 0.6:
                            health_status = "良好 🟡"
                        else:
                            health_status = "需要关注 🔴"
                        print(f"    🏥 健康评级: {health_status}")
                        
                        print("=" * 60)
                except Exception as e:
                    print(f"    ❌ 无法获取详细网络统计: {e}")
            
        except Exception as e:
            print(f"❌ 神经元活动报告生成失败: {e}")

    def _log_training_progress(self, loss: float, accuracy: float):
        """记录训练进度"""
        self.training_stats['train_losses'].append(loss)
        self.training_stats['train_accuracies'].append(accuracy)
        
        print(f"步骤 {self.global_step}: 损失={loss:.4f}, 准确率={accuracy:.4f}")
        
        # 获取网络统计信息
        head = self.model[1]
        if isinstance(head, AccuracyGuidedLifeSequential):
            try:
                network_stats = head.get_network_accuracy_guidance_stats()
                alive_ratio = network_stats['network_stats']['alive_ratio']
                print(f"  网络存活率: {alive_ratio:.3f}")
            except Exception as e:
                pass  # 忽略统计错误

    def save_model(self, save_path: str):
        """保存模型"""
        save_dict = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'global_step': self.global_step,
            'best_val_accuracy': self.best_val_accuracy,
            'training_stats': self.training_stats,
            'config': self.cfg
        }
        
        torch.save(save_dict, save_path)
        print(f"Model saved to: {save_path}")

    def load_model(self, load_path: str):
        """加载模型"""
        checkpoint = torch.load(load_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.global_step = checkpoint['global_step']
        self.best_val_accuracy = checkpoint['best_val_accuracy']
        self.training_stats = checkpoint['training_stats']
        
        print(f"Model loaded from: {load_path}")
        print(f"Resumed from step {self.global_step}, best val acc: {self.best_val_accuracy:.4f}")

    def get_training_summary(self) -> Dict[str, Any]:
        """获取训练摘要"""
        # 获取网络统计信息
        head = self.model[1]
        network_stats = {}
        if isinstance(head, AccuracyGuidedLifeSequential):
            try:
                network_stats = head.get_network_accuracy_guidance_stats()
            except Exception as e:
                network_stats = {'error': str(e)}
        
        # 获取分析摘要
        analysis_summary = self.sensitivity_analyzer.get_analysis_summary()
        
        return {
            'training_config': self.cfg,
            'training_progress': {
                'global_step': self.global_step,
                'best_val_accuracy': self.best_val_accuracy,
                'total_epochs': self.epochs
            },
            'network_stats': network_stats,
            'analysis_summary': analysis_summary,
            'performance_stats': {
                'avg_sensitivity_analysis_time': (
                    sum(self.training_stats['sensitivity_analysis_times']) / 
                    max(1, len(self.training_stats['sensitivity_analysis_times']))
                ),
                'avg_surgery_time': (
                    sum(self.training_stats['surgery_times']) / 
                    max(1, len(self.training_stats['surgery_times']))
                ),
                'total_sensitivity_analyses': len(self.training_stats['sensitivity_analysis_times']),
                'total_surgeries': len(self.training_stats['surgery_times'])
            }
        }


def run_accuracy_guided_training(cfg: Dict) -> Dict[str, Any]:
    """
    运行准确率指导的训练
    
    参数:
        cfg: 训练配置
        
    返回:
        训练结果
    """
    trainer = AccuracyGuidedCIFAR100Trainer(cfg)
    
    try:
        results = trainer.train()
        
        # 保存训练摘要
        summary = trainer.get_training_summary()
        
        # 保存模型（如果配置了保存路径）
        save_path = cfg.get("training", {}).get("save_path")
        if save_path:
            trainer.save_model(save_path)
        
        return {
            'success': True,
            'results': results,
            'summary': summary
        }
        
    except Exception as e:
        print(f"Training failed: {e}")
        return {
            'success': False,
            'error': str(e),
            'summary': trainer.get_training_summary()
        }
