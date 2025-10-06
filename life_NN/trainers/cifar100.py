"""
CIFAR-100生命神经网络（LNN）培训师。
责任：
-构建数据加载器、模型（主干+LifeMLP头）、优化器、调度器
-在线step_life和定期手术（紧凑+再生）的训练循环
-记录步骤时间、内存、指标
"""
from __future__ import annotations

from typing import Dict, List
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR, _LRScheduler
import os
import sys
import shutil
from pathlib import Path
import json # Import json

from life_NN.utils.device_utils import get_device
from life_NN.utils.metrics_utils import classification_topk
from life_NN.utils.profiler_utils import step_timer

from life_NN.data.cifar import make_cifar100_loaders
from life_NN.models.backbones import CnnSmall, LifeCnnBackbone
from life_NN.models.layers import LifeSequential, LifeLinear
from life_NN.models.layers.accuracy_guided_life_linear import AccuracyGuidedLifeLinear
from life_NN.utils.accuracy_sensitivity_analyzer import AccuracySensitivityAnalyzer
from life_NN.utils.surgery import surgery_step # Import surgery_step
from life_NN.utils.logging_optimizer import training_logger
# 数据收集器导入
try:
    sys.path.append(str(Path(__file__).parent.parent.parent))
    from data_analysis.tools.data_collector import TrainingDataCollector
    DATA_COLLECTION_AVAILABLE = True
except ImportError:
    print("⚠️ 数据收集器不可用，将跳过数据收集")
    DATA_COLLECTION_AVAILABLE = False
    TrainingDataCollector = None



def _build_dynamic_head_from_cfg(cfg: Dict, in_features: int, num_classes: int) -> LifeSequential:
    """
    根据配置构建 LNN 动态头部（支持多层 LifeLinear 与 ReLU 交替）。

    约定：
    - cfg["model"]["head"]["layers"] 指定结构（例如 [512, 512, 256, 128, 100]）。
    - 最后一层输出维度必须等于 num_classes；若不一致将抛出异常。
    - LNN 超参从 cfg["lnn"] 注入到每个 LifeLinear（输出层除外的 kill_fraction_max 由全局提供，输出层强制保护）。
    """
    head_cfg = cfg.get("model", {}).get("head", {})
    layers: List[int] = [int(x) for x in head_cfg.get("layers", [in_features, 512, 256, 128, num_classes])]
    if layers[-1] != int(num_classes):
        raise ValueError(f"Head output dim {layers[-1]} != num_classes {num_classes}")

    # 读取 LNN 超参（提供默认值以增强健壮性）
    lnn_cfg = cfg.get("lnn", {})
    life_decay = float(lnn_cfg.get("life_decay", 1e-3))
    death_threshold = float(lnn_cfg.get("death_threshold", 0.1))
    kill_fraction_max = float(lnn_cfg.get("kill_fraction_max", 0.1))
    ema_alpha = float(lnn_cfg.get("ema_alpha", 0.9))
    ema_input_alpha = float(lnn_cfg.get("ema_input_alpha", 0.95))
    
    # 检查是否启用准确率指导功能
    accuracy_guidance_enabled = cfg.get("accuracy_guidance", {}).get("enabled", False)
    
    # 如果启用准确率指导，读取相关参数
    if accuracy_guidance_enabled:
        accuracy_guidance_cfg = cfg.get("accuracy_guidance", {})
        accuracy_weight = float(accuracy_guidance_cfg.get("accuracy_weight", 1.0))
        gradient_weight = float(accuracy_guidance_cfg.get("gradient_weight", 0.1))
        sensitivity_ema_alpha = float(accuracy_guidance_cfg.get("sensitivity_ema_alpha", 0.95))
        sensitivity_analysis_interval = int(accuracy_guidance_cfg.get("sensitivity_analysis_interval", 1000))
        max_sensitivity_samples = int(accuracy_guidance_cfg.get("max_sensitivity_samples", 100))
        enable_batch_sensitivity = accuracy_guidance_cfg.get("enable_batch_sensitivity", True)
        adaptive_weights = accuracy_guidance_cfg.get("adaptive_weights", True)

    modules: List[nn.Module] = []
    prev = int(layers[0])
    # 若首层输入不等于 in_features，则以 in_features 覆盖，避免主干输出不一致
    if prev != int(in_features):
        layers[0] = int(in_features)
        prev = int(in_features)

    for i in range(1, len(layers)):
        out_dim = int(layers[i])
        is_last = (i == len(layers) - 1)
        
        # 根据配置选择层类型
        if accuracy_guidance_enabled and not is_last:  # 输出层不使用准确率指导
            # 使用准确率指导的LifeLinear
            layer = AccuracyGuidedLifeLinear(
                prev,
                out_dim,
                life_decay=life_decay,
                death_threshold=death_threshold,
                kill_fraction_max=kill_fraction_max,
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
        else:
            # 使用标准的LifeLinear（输出层强制保护不剪枝）
            layer = LifeLinear(
                prev,
                out_dim,
                life_decay=life_decay,
                death_threshold=death_threshold,
                kill_fraction_max=(0.0 if is_last else kill_fraction_max),
                ema_alpha=ema_alpha,
                ema_input_alpha=ema_input_alpha,
            )
        modules.append(layer)
        if not is_last:
            modules.append(nn.ReLU())
        prev = out_dim
    return LifeSequential(modules)


def build_model_from_cfg(cfg: Dict, num_classes: int = 100) -> nn.Module:
    """
    构建完整模型：支持多种主干网络 + 配置驱动的 LNN 头部。
    
    支持的主干网络：
    - cnn_small: 传统小型CNN主干
    - life_cnn: 生命卷积CNN主干（支持动态剪枝）
    """
    # 获取主干网络配置
    backbone_type = cfg.get("model", {}).get("backbone", "cnn_small")
    
    if backbone_type == "cnn_small":
        # 传统CNN主干
        backbone = CnnSmall()
        backbone_out_features = 512
    elif backbone_type == "life_cnn":
        # 生命卷积CNN主干
        life_cnn_cfg = cfg.get("model", {}).get("life_cnn_config", {})
        
        # 提取生命机制配置
        lnn_global_cfg = cfg.get("lnn", {})
        life_config = life_cnn_cfg.get("life_config", {})
        
        # 合并配置：优先使用life_cnn_config中的设置，其次是全局lnn配置
        merged_life_config = {
            'life_init': life_config.get('life_init', lnn_global_cfg.get('life_init', 1.0)),
            'life_decay': life_config.get('life_decay', lnn_global_cfg.get('life_decay', 1e-3)),
            'death_threshold': life_config.get('death_threshold', lnn_global_cfg.get('death_threshold', 0.1)),
            'kill_fraction_max': life_config.get('kill_fraction_max', lnn_global_cfg.get('kill_fraction_max', 0.1)),
            'ema_alpha': life_config.get('ema_alpha', lnn_global_cfg.get('ema_alpha', 0.9)),
            'ema_input_alpha': life_config.get('ema_input_alpha', lnn_global_cfg.get('ema_input_alpha', 0.95)),
        }
        
        backbone = LifeCnnBackbone(
            output_dim=life_cnn_cfg.get('output_dim', 512),
            life_config=merged_life_config,
            channels=tuple(life_cnn_cfg.get('channels', [64, 128, 256, 512])),
            use_dropout=life_cnn_cfg.get('use_dropout', True),
            dropout_rate=life_cnn_cfg.get('dropout_rate', 0.1),
        )
        backbone_out_features = backbone.output_dim
    elif backbone_type == "optimized_life_cnn":
        # ✅ 新增：支持优化的生命卷积网络
        from life_NN.models.optimized_life_cnn import OptimizedLifeCnnBackbone
        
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
            num_classes=cfg["dataset"]["num_classes"],
            **optimized_cfg
        )
        backbone_out_features = backbone.output_dim
    else:
        raise ValueError(f"Unsupported backbone type: {backbone_type}")
    
    # 构建分类头
    dynamic_body = _build_dynamic_head_from_cfg(cfg, in_features=backbone_out_features, num_classes=num_classes)
    
    return nn.Sequential(backbone, dynamic_body)


def train(cfg: Dict) -> None:
    device = get_device() # Use the centralized device selection
    _prev_x_shape = None # Initialize variable to store previous shape
    checkpoint_dir = Path(cfg["output_dir"]) / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_val_top1 = 0.0
    start_epoch = 0

    # For logging intermediate data
    log_dir = Path(cfg["output_dir"]) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"training_data_{cfg.get('current_seed', cfg.get('seed_list', [0])[0])}.json"
    log_data = []
    log_interval_steps = cfg["train"].get("log_interval_steps", 10)

    # 加载数据（可复现切分、可配置归一化与线程数）
    dl_train, dl_val, dl_test = make_cifar100_loaders(
        cfg["dataset"]["path"],
        cfg["train"]["batch_size"],
        download=True,
        num_workers=int(cfg["train"].get("num_workers", 0)),  # 使用0避免多进程序列化问题
        normalization=str(cfg["dataset"].get("normalization", "imagenet")),
        seed=int(cfg.get("current_seed", cfg.get("seed_list", [0])[0])),
    )

    # 构建模型、优化器与调度器（支持 warmup + cosine）
    model = build_model_from_cfg(cfg, cfg["dataset"]["num_classes"]).to(device)
    
    # 初始化准确率敏感性分析器（如果启用了准确率指导功能）
    sensitivity_analyzer = None
    if cfg.get("accuracy_guidance", {}).get("enabled", False):
        analyzer_cfg = cfg.get("accuracy_guidance", {}).get("analyzer", {})
        
        # 构建任务特定的报告保存目录
        base_report_dir = analyzer_cfg.get("report_save_dir", "./accuracy_analysis_reports")
        task_report_dir = f"{base_report_dir}/cifar100"
        
        sensitivity_analyzer = AccuracySensitivityAnalyzer(
            model=model,
            device=device,
            default_max_samples=int(analyzer_cfg.get("default_max_samples", 100)),
            max_analysis_time=float(analyzer_cfg.get("max_analysis_time", 30.0)),
            enable_smart_sampling=bool(analyzer_cfg.get("enable_smart_sampling", True)),
            save_detailed_reports=bool(analyzer_cfg.get("save_detailed_reports", True)),
            report_save_dir=task_report_dir,
        )
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["train"]["optimizer"]["lr"]),
        weight_decay=float(cfg["train"]["optimizer"].get("weight_decay", 0.0)),
    )

    # 可选 warmup（线性暖启动）后接 Cosine 退火
    sched: _LRScheduler | None = None
    if str(cfg["train"].get("scheduler", {}).get("name", "none")).lower() == "cosine":
        total_epochs = int(cfg["train"]["epochs"])
        warmup_epochs = int(cfg["train"].get("scheduler", {}).get("warmup_epochs", 0))
        base_scheduler = CosineAnnealingLR(opt, T_max=max(1, total_epochs - warmup_epochs))

        if warmup_epochs > 0:
            class _WarmupThenScheduler(_LRScheduler):
                """先线性 warmup，再委托给 base_scheduler。"""
                def __init__(self, optimizer: torch.optim.Optimizer, warmup_epochs: int, base: _LRScheduler):
                    self._warmup_epochs = int(warmup_epochs)
                    self._base = base
                    super().__init__(optimizer)

                def get_lr(self):
                    # 第 0..warmup_epochs-1 个 epoch 做线性 warmup
                    if self.last_epoch < self._warmup_epochs:
                        scale = float(self.last_epoch + 1) / float(self._warmup_epochs)
                        return [base_lr * scale for base_lr in self.base_lrs]
                    # 之后交给 base 调度器（其 last_epoch 从 0 开始，对应 warmup 之后的 epoch 序号）
                    self._base.last_epoch = self.last_epoch - self._warmup_epochs
                    return self._base.get_last_lr()

                def step(self, epoch=None):
                    super().step(epoch)
                    if self.last_epoch >= self._warmup_epochs:
                        self._base.step(epoch=None)

            sched = _WarmupThenScheduler(opt, warmup_epochs=warmup_epochs, base=base_scheduler)
        else:
            sched = base_scheduler

    # Load checkpoint based on training mode
    training_mode = cfg.get("train", {}).get("run_mode", "train_from_scratch")
    latest_checkpoint_path = checkpoint_dir / "latest.pth"
    # 允许在 YAML 中通过 train.resume_from 指定任意检查点文件路径（绝对或相对）
    explicit_resume_path = cfg.get("resume_from", None)
    resume_policy = str(cfg.get("resume_policy", "resume")).lower()
    if explicit_resume_path:
        from pathlib import Path as _P
        explicit_resume_path = _P(explicit_resume_path)
        if not explicit_resume_path.is_absolute():
            explicit_resume_path = _P(cfg["output_dir"]) / explicit_resume_path
    
    if training_mode == "train_from_scratch":
        print("=== TRAINING FROM SCRATCH MODE ===")
        print("Ignoring any existing checkpoints and starting fresh training.")
        
        # Backup existing checkpoints
        if latest_checkpoint_path.exists():
            backup_dir = checkpoint_dir / f"backup_{int(torch.randn(1).item() * 1000000)}"
            backup_dir.mkdir(exist_ok=True)
            for ckpt_file in checkpoint_dir.glob("*.pth"):
                if ckpt_file.name != "backup":
                    shutil.move(str(ckpt_file), str(backup_dir / ckpt_file.name))
            print(f"Existing checkpoints backed up to: {backup_dir}")
        
        # Backup existing training logs (same style as checkpoints)
        log_dir = Path(cfg["output_dir"]) / "logs"
        if log_dir.exists():
            log_files = []
            for pattern in ["*.json", "*.csv", "*.log", "*.txt"]:
                for file_path in log_dir.glob(pattern):
                    if not file_path.name.startswith("backup"):
                        log_files.append(file_path)
            if log_files:
                backup_dir = log_dir / f"backup_{int(torch.randn(1).item() * 1000000)}"
                backup_dir.mkdir(exist_ok=True)
                for log_file in log_files:
                    shutil.move(str(log_file), str(backup_dir / log_file.name))
                print(f"Existing logs backed up to: {backup_dir}")
        
        start_epoch = 0
        best_val_top1 = 0.0
        
    elif training_mode == "resume_training":
        print("=== RESUME TRAINING MODE ===")
        # 若指定了 resume_from，则优先使用该路径；否则回退 latest.pth
        resume_path = explicit_resume_path if explicit_resume_path else latest_checkpoint_path
        if resume_path.exists():
            try:
                print(f"[Resume] loading checkpoint from: {resume_path}")
                checkpoint = torch.load(resume_path, map_location=device, weights_only=False)
                if resume_policy == "finetune":
                    # 仅加载权重，从 epoch 0 重新训练
                    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
                        msd = checkpoint["model_state_dict"]
                    else:
                        msd = checkpoint
                    model.load_state_dict(msd, strict=False)
                    start_epoch = 0
                    best_val_top1 = 0.0
                    print("Finetune mode: loaded weights only; starting from epoch 0")
                else:
                    # resume：尽可能加载所有状态
                    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
                        model.load_state_dict(checkpoint["model_state_dict"], strict=False)
                        try:
                            opt.load_state_dict(checkpoint["optimizer_state_dict"])
                        except Exception as e:
                            print(f"Warning: Could not load optimizer state: {e}")
                            print("Optimizer will be reinitialized.")
                        if sched and checkpoint.get("scheduler_state_dict"):
                            try:
                                sched.load_state_dict(checkpoint["scheduler_state_dict"])
                            except Exception as e:
                                print(f"Warning: Could not load scheduler state: {e}")
                        start_epoch = checkpoint.get("epoch", -1) + 1
                        best_val_top1 = checkpoint.get("best_val_top1", 0.0)
                        print(f"Successfully resumed from epoch {checkpoint.get('epoch', -1)}, best_val_top1: {best_val_top1:.2f}%")
                    else:
                        # 仅权重可用，退化为 finetune
                        model.load_state_dict(checkpoint, strict=False)
                        start_epoch = 0
                        best_val_top1 = 0.0
                        print("Provided checkpoint is weights-only; falling back to finetune from epoch 0")
            except Exception as e:
                print(f"Error loading checkpoint: {e}")
                print("Starting training from scratch...")
                start_epoch = 0
                best_val_top1 = 0.0
        else:
            print("No checkpoint found. Starting training from scratch...")
            start_epoch = 0
            best_val_top1 = 0.0

    # 使用新的 torch.amp API，按设备自适应 AMP（GPU 可用则启用 CUDA AMP）
    from torch.amp import GradScaler, autocast
    device_type = device if isinstance(device, str) else device.type
    amp_enabled = bool(cfg["train"].get("amp", True)) and (device_type == "cuda")
    scaler = GradScaler(device_type, enabled=amp_enabled)

    steps_per_epoch = len(dl_train)
    interval = int(cfg["lnn"].get("surgery_interval_steps", 999999)) if "lnn" in cfg else 999999
    surgery_warmup_epochs = int(cfg["lnn"].get("surgery_warmup_epochs", 5)) if "lnn" in cfg else 5
    label_smoothing = float(cfg["train"].get("label_smoothing", 0.0))
    grad_clip_norm = float(cfg["train"].get("grad_clip_norm", 0.0))

    # 固定时间上限（分钟）支持：与基线一致
    max_minutes = None
    try:
        if "fairness" in cfg and cfg["fairness"].get("align") and "fixed_time" in cfg["fairness"].get("align", []):
            max_minutes = float(cfg["fairness"]["fixed_time"].get("minutes", None))
    except Exception:
        max_minutes = None
    t0 = time.perf_counter()

    stop_training = False
    for epoch in range(start_epoch, cfg["train"]["epochs"]):
        epoch_start_time = time.time()  # 记录epoch开始时间
        training_logger.log_epoch_start(epoch, cfg["train"]["epochs"])  # 记录epoch开始
        model.train()
        for it, (x, y) in enumerate(dl_train):
            x, y = x.to(device), y.to(device)
            # Only print if shape changes
            current_x_shape = x.shape
            if current_x_shape != _prev_x_shape:
                print(f"Input x shape before model: {current_x_shape}")
                _prev_x_shape = current_x_shape
            with step_timer() as stats, autocast(device_type, enabled=scaler.is_enabled()):
                logits = model(x)
                expected_c = int(cfg["dataset"]["num_classes"])
                if logits.dim() != 2 or logits.size(1) != expected_c:
                    raise RuntimeError(f"Logits shape mismatch: got {tuple(logits.shape)}, expected (N,{expected_c})")
                loss = F.cross_entropy(logits, y, label_smoothing=label_smoothing)
            scaler.scale(loss).backward()
            # 可选梯度裁剪（AMP 下需先 unscale 再裁剪）
            if grad_clip_norm > 0.0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)

            # Online life update for all life layers in the model
            if epoch + 1 > surgery_warmup_epochs:
                # 更新backbone中的生命层
                if isinstance(model[0], LifeCnnBackbone):
                    model[0].step_all_life()
                
                # 更新head中的生命层 (model[1] is our LifeSequential instance)
                if isinstance(model[1], LifeSequential):
                    model[1].step_life()

            # 生命神经网络监控和动态调整
            global_step = epoch * steps_per_epoch + it + 1
            
            # 执行准确率敏感性分析（如果启用）
            if sensitivity_analyzer is not None and (epoch + 1) > surgery_warmup_epochs:
                analysis_interval = cfg.get("accuracy_guidance", {}).get("analyzer", {}).get("analysis_interval", 1000)
                if global_step % analysis_interval == 0:
                    print(f"🔍 执行敏感性分析 (步骤 {global_step})...")
                    try:
                        # 准备进行敏感性分析
                        
                        # 执行敏感性分析
                        report_path = sensitivity_analyzer.analyze_network_sensitivity(
                            val_loader=dl_val,
                            global_step=global_step,
                            max_samples=5  # 限制分析样本数量
                        )
                        
                        if report_path:
                            # 简洁的敏感性分析报告
                            if hasattr(report_path, 'network_stats'):
                                network_stats = report_path.network_stats
                                alive_ratio = network_stats.get('alive_neuron_ratio', 0) * 100
                                mean_sensitivity = network_stats.get('sensitivity_stats', {}).get('mean', 0)
                                print(f"✅ 敏感性分析完成 - 存活率: {alive_ratio:.1f}%, 平均敏感性: {mean_sensitivity:.3f}")
                                
                                # 只显示第一条关键建议
                                if hasattr(report_path, 'recommendations') and report_path.recommendations:
                                    print(f"   💡 {report_path.recommendations[0]}")
                            else:
                                print("✅ 敏感性分析完成")
                    except Exception as e:
                        print(f"⚠️ 敏感性分析失败: {e}")
            
            # 初始化神经元活动跟踪器（如果还没有初始化）
            if (epoch + 1) > surgery_warmup_epochs and isinstance(model[1], LifeSequential):
                if not hasattr(train, '_neuron_tracker'):
                    from life_NN.utils.neuron_activity_tracker import NeuronActivityTracker
                    
                    # 从配置获取报告间隔
                    report_interval = cfg.get("lnn", {}).get("neuron_report_interval", 500)
                    train._neuron_tracker = NeuronActivityTracker(report_interval_steps=report_interval)
                    train._neuron_tracker.initialize_tracking(model[1], global_step)
                
                # 更新神经元活动跟踪
                if hasattr(train, '_neuron_tracker'):
                    train._neuron_tracker.update_and_check_report(model[1], global_step)
            
            # 每步都进行层级监控和潜在的结构调整
            if (epoch + 1) > surgery_warmup_epochs and isinstance(model[1], LifeSequential):
                # 初始化层级动态协调器（如果还没有初始化）
                if not hasattr(train, '_layer_coordinator'):
                    from life_NN.utils.surgery import (
                        create_layer_dynamics_strategy_system, 
                        parse_layer_dynamics_config
                    )
                    
                    # 解析层级动态配置
                    layer_config = parse_layer_dynamics_config(cfg)
                    
                    if layer_config['enabled']:
                        # 根据策略类型创建相应的系统
                        result = create_layer_dynamics_strategy_system(
                            network=model[1],
                            strategy_type=layer_config['strategy_type'],
                            safety_mode=layer_config['safety_mode'],
                            enable_safety=layer_config['enable_safety'],
                            task_info=layer_config['task_info']
                        )
                        
                        # 处理不同策略的返回值
                        if layer_config['strategy_type'] == "traditional":
                            train._layer_coordinator, train._safety_manager = result
                            train._strategy_type = "traditional"
                        else:  # enhanced
                            train._layer_coordinator = result
                            train._safety_manager = None  # 增强策略内部管理安全
                            train._strategy_type = "enhanced"
                        
                        print(f"{layer_config['strategy_type']} layer adjustment system enabled (mode: {layer_config['safety_mode']})")
                    else:
                        train._layer_coordinator = None
                        train._safety_manager = None
                        train._strategy_type = None
                
                # 执行层级动态变化协调
                if hasattr(train, '_layer_coordinator') and train._layer_coordinator is not None:
                    # 计算验证损失（简化为训练损失）
                    val_loss = loss.item()
                    
                    # 计算当前准确率
                    with torch.no_grad():
                        _, predicted = torch.max(logits, 1)
                        current_accuracy = (predicted == y).float().mean().item()
                    
                    # 收集训练指标
                    training_metrics = {
                        'accuracy': current_accuracy,
                        'step_time_ms': stats.ms,
                        'throughput_per_s': (x.size(0) / (stats.ms / 1000.0 + 1e-12)),
                        'max_cuda_mem_bytes': int(stats.max_cuda_mem)
                    }
                    
                    # 执行协调步骤
                    coord_result = train._layer_coordinator.step(
                        current_step=global_step,
                        train_loss=loss.item(),
                        val_loss=val_loss,
                        metrics=training_metrics,
                        optimizer=opt
                    )
                    
                    # 处理协调结果
                    if coord_result.get('network_changes', False):
                        print(f"\n🔄 Step {global_step}: 网络层级结构发生变化")
                        for action in coord_result.get('actions_taken', []):
                            print(f"    ✨ {action}")
                        
                        # 显示网络状态摘要
                        try:
                            network_summary = train._layer_coordinator.get_network_summary()
                            if network_summary:
                                print(f"    📊 网络状态: 深度={network_summary.get('depth', 'N/A')}, "
                                      f"生命层={network_summary.get('life_layers', 'N/A')}, "
                                      f"总神经元={network_summary.get('total_neurons', 'N/A')}")
                        except:
                            pass
                        
                        # 如果优化器被更新，需要同步
                        # （协调器内部已经处理了优化器状态迁移）
                    
                    # 记录警告和错误
                    if coord_result.get('warnings'):
                        for warning in coord_result['warnings']:
                            # 使用协调器的去重警告方法
                            if hasattr(train._layer_coordinator, 'print_warning_once'):
                                train._layer_coordinator.print_warning_once(warning)
                            else:
                                print(f"⚠️ 层级动态变化警告: {warning}")
                    
                    # 移除重复的失败日志 - 详细信息已在coordinator中处理
                    pass
                
                # 传统的神经元级手术（保持兼容性）
                if global_step % interval == 0:
                    # 导入适配器中的surgery_step函数
                    from life_NN.utils.surgery.surgery_adapter import surgery_step
                    
                    # 🔧 修复：对整个模型进行神经元生命周期手术，而不只是Head部分
                    # 这样我们就能看到LifeConv2d层的神经元活动了！
                    
                    # 首先对Backbone部分进行手术（如果它有生命层）
                    backbone_opt = opt  # 初始优化器
                    if hasattr(model[0], 'life_layers') and len(model[0].life_layers) > 0:
                        print(f"🔬 对Backbone进行神经元手术 ({len(model[0].life_layers)} 个LifeConv2d层)")
                        
                        # 重要：在手术前清理模型的内部状态缓存
                        model.train()  # 确保模型处于训练模式
                        torch.cuda.empty_cache() if torch.cuda.is_available() else None
                        
                        # 创建一个包装，让backbone能被surgery_step处理
                        class BackboneWrapper(LifeSequential):
                            def __init__(self, backbone):
                                super().__init__([])  # 空的layers初始化
                                self.backbone = backbone
                                self.layers = nn.ModuleList(backbone.life_layers)  # 只包含生命层
                        
                        backbone_wrapper = BackboneWrapper(model[0])
                        backbone_opt = surgery_step(
                            net=backbone_wrapper,
                            old_opt=backbone_opt,
                            per_layer_fraction=float(cfg["lnn"]["regrow"]["per_layer_fraction"]) * 0.5,  # 减半避免过度手术
                            min_new=int(cfg["lnn"]["regrow"]["min_new"]),
                            max_new_total=int(cfg["lnn"]["regrow"]["max_new_total"]) // 2,  # 分配一半给backbone
                            strategy=str(cfg["lnn"]["regrow"]["strategy"]),
                            input_bias_gamma=float(cfg["lnn"]["regrow"]["input_bias_gamma"]),
                            init_scale=float(cfg["lnn"]["regrow"]["init_scale"]),
                            birth_life=None if str(cfg["lnn"]["regrow"]["birth_life"]).lower() == "auto" else float(cfg["lnn"]["regrow"]["birth_life"]),
                            migrate_adam_state=True
                        )
                        
                        # 🔥 批量同步Feature Fusion（避免多次覆盖问题）
                        from life_NN.utils.surgery.neuron_surgery import perform_pending_feature_fusion_syncs
                        perform_pending_feature_fusion_syncs()
                        
                        # 🧹 清理Backbone-Head同步状态（为下次训练步骤做准备）
                        from life_NN.utils.surgery.neuron_surgery import _synced_backbone_head_connections
                        _synced_backbone_head_connections.clear()
                    
                    # 然后对Head部分进行手术
                    print(f"🔬 对Head进行神经元手术 ({len(model[1].layers)} 个LifeLinear层)")
                    new_opt = surgery_step(
                        net=model[1], 
                        old_opt=backbone_opt,  # 使用backbone手术后的优化器
                        per_layer_fraction=float(cfg["lnn"]["regrow"]["per_layer_fraction"]),
                        min_new=int(cfg["lnn"]["regrow"]["min_new"]),
                        max_new_total=int(cfg["lnn"]["regrow"]["max_new_total"]),  # 给头部完整的配额，确保维度一致性
                        strategy=str(cfg["lnn"]["regrow"]["strategy"]),
                        input_bias_gamma=float(cfg["lnn"]["regrow"]["input_bias_gamma"]),
                        init_scale=float(cfg["lnn"]["regrow"]["init_scale"]),
                        birth_life=None if str(cfg["lnn"]["regrow"]["birth_life"]).lower() == "auto" else float(cfg["lnn"]["regrow"]["birth_life"]),
                        migrate_adam_state=True # Crucial for stability
                    )
                    if new_opt is not None: # surgery_step returns None if old_opt is None and migrate_adam_state is False
                        opt = new_opt
                    # The old optimizer rebuild is removed as surgery_step handles it

            # Log intermediate data
            if global_step % log_interval_steps == 0:
                log_entry = {
                    "epoch": epoch,
                    "global_step": global_step,
                    "loss": loss.item(),
                    "val_top1": -1.0, # Placeholder, updated at epoch end
                    # 记录效率指标：步时、吞吐量、CUDA 峰值显存
                    "metrics": {
                        "step_time_ms": stats.ms,
                        "throughput_per_s": (x.size(0) / (stats.ms / 1000.0 + 1e-12)),
                        "max_cuda_mem_bytes": int(stats.max_cuda_mem),
                    },
                    "lnn_stats": {},
                    "layer_dynamics": {},  # 新增：层级动态变化统计
                }
                # Collect LNN specific stats
                lnn_stats = {}
                
                # 收集backbone中的生命层统计
                if isinstance(model[0], LifeCnnBackbone):
                    backbone_stats = model[0].get_life_stats()
                    lnn_stats["backbone_total_channels"] = backbone_stats["total_channels"]
                    lnn_stats["backbone_alive_channels"] = backbone_stats["alive_channels"]
                    lnn_stats["backbone_alive_ratio"] = backbone_stats["alive_ratio"]
                    lnn_stats["backbone_avg_life"] = backbone_stats["avg_life_score"]
                    
                    # 为每个卷积层添加详细统计
                    for layer_stat in backbone_stats["layer_stats"]:
                        layer_name = layer_stat["layer_name"]
                        lnn_stats[f"{layer_name}_channels"] = layer_stat["total_channels"]
                        lnn_stats[f"{layer_name}_alive"] = layer_stat["alive_channels"]
                        lnn_stats[f"{layer_name}_life_mean"] = layer_stat["avg_life_score"]
                
                # 收集head中的生命层统计
                if isinstance(model[1], LifeSequential):
                    head_stats = model[1].get_lnn_stats()
                    lnn_stats["head_total_neurons"] = head_stats["total_neurons"]
                    lnn_stats["head_alive_neurons"] = head_stats["alive_neurons"]
                    lnn_stats["head_alive_ratio"] = head_stats.get("global_alive_ratio", 0.0)
                    lnn_stats["head_avg_life"] = head_stats["avg_life_score"]
                    
                    # 为每个线性层添加详细统计（保持向后兼容）
                    fc_count = 0
                    for layer_detail in head_stats["layer_details"]:
                        if layer_detail["layer_type"] == "LifeLinear":
                            fc_count += 1
                            lnn_stats[f"fc{fc_count}_out_features"] = layer_detail["total_neurons"]
                            lnn_stats[f"fc{fc_count}_alive_neurons"] = layer_detail["alive_neurons"]
                            lnn_stats[f"fc{fc_count}_life_mean"] = layer_detail["avg_life_score"]
                
                # 收集层级动态变化统计
                layer_dynamics_stats = {}
                
                # 如果启用了层级动态变化，收集相关统计
                if hasattr(train, '_layer_coordinator') and train._layer_coordinator is not None:
                    # 添加调试信息（只在第一次输出）
                    if not hasattr(train, '_debug_info_printed'):
                        print(f"🔍 调试: 协调器类型 = {type(train._layer_coordinator)}")
                        print(f"🔍 调试: 协调器是否有get_status_report方法 = {hasattr(train._layer_coordinator, 'get_status_report')}")
                        train._debug_info_printed = True
                    
                    if hasattr(train._layer_coordinator, 'get_status_report'):
                        coordinator_status = train._layer_coordinator.get_status_report()
                    else:
                        print("⚠️ 警告: 协调器缺少get_status_report方法，使用默认状态")
                        coordinator_status = {
                            'network_depth': len(model[1].layers) if hasattr(model[1], 'layers') else 0,
                            'safety_mode': getattr(train._layer_coordinator, '_safety_mode', 'unknown'),
                            'layer_status': {}
                        }
                    
                    # 基本状态信息
                    layer_dynamics_stats["enabled"] = True
                    layer_dynamics_stats["safety_mode"] = coordinator_status.get("safety_mode", "unknown")
                    layer_dynamics_stats["network_depth"] = coordinator_status.get("network_depth", 0)
                    layer_dynamics_stats["life_layers_count"] = coordinator_status.get("life_layers_count", 0)
                    layer_dynamics_stats["structure_changes"] = coordinator_status.get("performance_tracker", {}).get("structure_changes", 0)
                    layer_dynamics_stats["successful_operations"] = coordinator_status.get("performance_tracker", {}).get("successful_operations", 0)
                    layer_dynamics_stats["failed_operations"] = coordinator_status.get("performance_tracker", {}).get("failed_operations", 0)
                    layer_dynamics_stats["rollbacks"] = coordinator_status.get("performance_tracker", {}).get("rollbacks", 0)
                    layer_dynamics_stats["validation_failures"] = coordinator_status.get("performance_tracker", {}).get("validation_failures", 0)
                    
                    # 检查点和操作历史
                    layer_dynamics_stats["checkpoints_count"] = coordinator_status.get("checkpoints_count", 0)
                    layer_dynamics_stats["operation_history_length"] = coordinator_status.get("operation_history_length", 0)
                    
                    # 渐进式死亡状态
                    gradual_death_status = coordinator_status.get("gradual_death_status", {})
                    layer_dynamics_stats["dying_layers_count"] = len(gradual_death_status)
                    if gradual_death_status:
                        layer_dynamics_stats["dying_layers_progress"] = {
                            str(layer_idx): status["progress"] for layer_idx, status in gradual_death_status.items()
                        }
                    
                    # 层级状态详情
                    layer_status = coordinator_status.get("layer_status", {})
                    if layer_status:
                        layer_dynamics_stats["layer_life_values"] = {}
                        layer_dynamics_stats["layer_activity_values"] = {}
                        for layer_key, status in layer_status.items():
                            layer_dynamics_stats["layer_life_values"][layer_key] = status.get("life_value", 0.0)
                            layer_dynamics_stats["layer_activity_values"][layer_key] = status.get("activity", 0.0)
                
                # 如果启用了安全管理器，收集安全统计
                if hasattr(train, '_safety_manager') and train._safety_manager is not None:
                    safety_status = train._safety_manager.get_safety_status()
                    
                    layer_dynamics_stats["safety_enabled"] = safety_status.get("safety_enabled", False)
                    layer_dynamics_stats["emergency_active"] = safety_status.get("emergency_active", False)
                    layer_dynamics_stats["performance_degradation"] = safety_status.get("performance_degradation", False)
                    layer_dynamics_stats["stability_score"] = safety_status.get("stability_score", 1.0)
                    layer_dynamics_stats["consecutive_degradations"] = safety_status.get("consecutive_degradations", 0)
                    layer_dynamics_stats["recent_changes"] = safety_status.get("recent_changes", 0)
                    layer_dynamics_stats["emergency_history_count"] = safety_status.get("emergency_history_count", 0)
                    
                    # 性能退化详情
                    degradation_info = safety_status.get("degradation_info")
                    if degradation_info:
                        layer_dynamics_stats["degradation_severity"] = degradation_info.get("severity", "none")
                        layer_dynamics_stats["loss_degradation"] = degradation_info.get("loss_degradation", False)
                        layer_dynamics_stats["accuracy_degradation"] = degradation_info.get("accuracy_degradation", False)
                        layer_dynamics_stats["gradient_anomaly"] = degradation_info.get("gradient_anomaly", False)
                
                # 如果没有启用层级动态变化
                if not layer_dynamics_stats:
                    layer_dynamics_stats["enabled"] = False
                    layer_dynamics_stats["reason"] = "layer_dynamics_not_initialized"
                
                log_entry["lnn_stats"] = lnn_stats
                log_entry["layer_dynamics"] = layer_dynamics_stats
                log_data.append(log_entry)

            # 固定时间上限检查
            if max_minutes is not None and (time.perf_counter() - t0) >= max_minutes * 60.0:
                stop_training = True
                break

        if sched is not None:
            # epoch 级调度步进（warmup 期间线性增，之后 cosine 退火）
            sched.step()

        # Validation
        model.eval()
        correct1 = 0.0
        total = 0
        with torch.no_grad():
            for x, y in dl_val:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                acc1 = classification_topk(logits, y, k=1)
                correct1 += acc1 * x.size(0) / 100.0
                total += x.size(0)
        top1 = correct1 / max(1, total)
        
        # 使用优化的日志格式
        val_metrics = {"val_top1": top1*100}
        train_metrics = {}  # 可以在这里添加训练指标如果可用
        is_best = top1 > best_val_top1
        epoch_time = time.time() - epoch_start_time
        training_logger.log_epoch_end(epoch, train_metrics, val_metrics, 
                                    epoch_time, is_best=is_best)

        # Update val_top1 for all log entries of this epoch
        for entry in log_data:
            if entry["epoch"] == epoch:
                entry["val_top1"] = top1
        with open(log_path, "w", encoding="utf-8") as f:
            json.dump(log_data, f, indent=4)

        # Checkpoint logic
        checkpoint_interval = cfg["train"].get("checkpoint_interval_epochs", 1) # Default to 1 if not specified
        if (epoch + 1) % checkpoint_interval == 0:
            checkpoint_path = checkpoint_dir / f"epoch_{epoch+1:03d}.pth"
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": opt.state_dict(),
                "scheduler_state_dict": sched.state_dict() if sched else None,
                "val_top1": top1,
                "best_val_top1": best_val_top1,
            }, checkpoint_path)
            (checkpoint_dir / "latest.pth").unlink(missing_ok=True)
            # Windows/部分文件系统不支持硬链接：尝试硬链接，失败则回退复制
            try:
                os.link(checkpoint_path, checkpoint_dir / "latest.pth")
            except Exception:
                shutil.copy2(checkpoint_path, checkpoint_dir / "latest.pth")

        if top1 > best_val_top1:
            best_val_top1 = top1
            best_model_path = checkpoint_dir / "best_model.pth"
            torch.save(model.state_dict(), best_model_path)
            # 模型保存日志已在training_logger.log_epoch_end中处理

        if stop_training:
            print(f"Reached fixed time budget ({max_minutes} min). Stopping training early.")
            break
    
    # 训练完成日志
    total_epochs = cfg["train"]["epochs"]
    training_logger.log_training_complete(total_epochs, "val_top1", best_val_top1*100)
