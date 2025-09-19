"""
信用卡欺诈检测（表格数据）在生命神经网络（LNN）上的训练器实现。

功能与特点：
- 使用 `TabMLPBackbone` + LNN 头 `LifeMLP`（最后一层静态保护）。
- 从 CSV 读取数据，支持自动特征选择与标准化，分层划分 train/val/test。
- 按配置支持混合精度、Cosine 调度、类权重、效率与性能指标（AUC/PR-AUC/F1/Recall/Precision）。
- 支持完整的检查点保存、恢复和训练日志记录功能。
- 集成增强数据收集器，支持训练中断时自动保存数据。
"""
from __future__ import annotations

from typing import Dict, Tuple, List
import time
import os
import json
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR, _LRScheduler
import pandas as pd
import numpy as np
from pathlib import Path

from life_NN.models.backbones import TabMLPBackbone
from life_NN.models.layers import LifeSequential, LifeLinear
from life_NN.utils.metrics_utils import binary_cls_metrics, binary_roc_auc, binary_pr_auc
from life_NN.utils.device_utils import get_device
from life_NN.utils.profiler_utils import step_timer
from life_NN.utils.accuracy_sensitivity_analyzer import AccuracySensitivityAnalyzer

# 增强数据收集器导入
try:
    sys.path.append(str(Path(__file__).parent.parent.parent))
    from data_analysis.tools.enhanced_data_collector import EnhancedTrainingDataCollector
    DATA_COLLECTION_AVAILABLE = True
except ImportError:
    print("⚠️ 增强数据收集器不可用，将跳过数据收集")
    DATA_COLLECTION_AVAILABLE = False
    EnhancedTrainingDataCollector = None



class LifeMLP(nn.Module):
    """简化版 LNN 头：按层宽列表堆叠 LifeLinear 与 ReLU，最后一层静态。"""
    def __init__(self, layers: List[int], last_layer_static: bool = True) -> None:
        super().__init__()
        modules: List[nn.Module] = []
        for i in range(len(layers) - 1):
            in_f, out_f = int(layers[i]), int(layers[i + 1])
            is_last = (i == len(layers) - 2)
            modules.append(LifeLinear(in_f, out_f, kill_fraction_max=(0.0 if (last_layer_static and is_last) else 0.1)))
            if not is_last:
                modules.append(nn.ReLU())
        self.net = LifeSequential(modules)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_model(in_features: int, cfg: Dict) -> nn.Module:
    """构建 TabMLP 主干 + LNN 头，头部层级从配置读取（默认 [128, 64, 1]）。"""
    backbone = TabMLPBackbone(in_features)
    head_layers = [int(x) for x in cfg.get("model", {}).get("head", {}).get("layers", [128, 64, 1])]
    # 保证首层宽度与主干输出一致
    if head_layers[0] != backbone.net[-2].out_features:  # type: ignore
        head_layers[0] = backbone.net[-2].out_features  # type: ignore
    head = LifeMLP(head_layers, last_layer_static=True)
    return nn.Sequential(backbone, head)


def _load_credit_dataset(cfg: Dict) -> Tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader, torch.utils.data.DataLoader, int]:
    """
    从 CSV 加载信用卡欺诈检测数据，执行：
    - 特征选择（auto/all/列表），
    - 标准化（均值0方差1），
    - 分层划分 train/val/test，
    返回 dataloader 与特征维度。
    """
    path = Path(cfg["dataset"]["path"])
    df = pd.read_csv(path)
    target_col = cfg["dataset"].get("target", "Class")
    features_cfg = cfg["dataset"].get("features", "auto")
    y = df[target_col].astype(int).values

    if features_cfg == "all":
        feature_cols = [c for c in df.columns if c != target_col]
    elif features_cfg == "auto":
        feature_cols = [c for c in df.columns if c != target_col and np.issubdtype(df[c].dtype, np.number)]
    else:
        feature_cols = list(features_cfg)

    X = df[feature_cols].astype(float).values
    # 标准化
    mean = X.mean(axis=0, keepdims=True)
    std = X.std(axis=0, keepdims=True) + 1e-6
    X = (X - mean) / std

    # 分层划分
    rng = np.random.default_rng(int(cfg.get("current_seed", cfg.get("seed_list", [0])[0])))
    n = len(X)
    idx = np.arange(n)
    # 先 train/(val+test)
    train_ratio = float(cfg["dataset"].get("split", {}).get("train", 0.8))
    val_ratio = float(cfg["dataset"].get("split", {}).get("val", 0.1))
    test_ratio = float(cfg["dataset"].get("split", {}).get("test", 0.1))
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6

    # 分层：按 y 分别打乱后取比例
    def stratified_split(indices: np.ndarray, labels: np.ndarray, ratios: Tuple[float, float, float]):
        train_idx: List[int] = []
        val_idx: List[int] = []
        test_idx: List[int] = []
        for c in [0, 1]:
            c_idx = indices[labels[indices] == c]
            rng.shuffle(c_idx)
            n_c = len(c_idx)
            n_train = int(round(n_c * ratios[0]))
            n_val = int(round(n_c * ratios[1]))
            train_idx.extend(c_idx[:n_train])
            val_idx.extend(c_idx[n_train:n_train + n_val])
            test_idx.extend(c_idx[n_train + n_val:])
        return np.array(train_idx), np.array(val_idx), np.array(test_idx)

    train_idx, val_idx, test_idx = stratified_split(idx, y, (train_ratio, val_ratio, test_ratio))

    def to_loader(sel_idx: np.ndarray, shuffle: bool) -> torch.utils.data.DataLoader:
        x_t = torch.from_numpy(X[sel_idx]).float()
        y_t = torch.from_numpy(y[sel_idx]).float()
        ds = torch.utils.data.TensorDataset(x_t, y_t)
        return torch.utils.data.DataLoader(ds, batch_size=int(cfg["train"]["batch_size"]), shuffle=shuffle, num_workers=int(cfg["train"].get("num_workers", 0)), pin_memory=True)

    dl_train = to_loader(train_idx, shuffle=True)
    dl_val = to_loader(val_idx, shuffle=False)
    dl_test = to_loader(test_idx, shuffle=False)
    return dl_train, dl_val, dl_test, int(X.shape[1])


def train(cfg: Dict, feature_dim: int | None = None) -> None:
    device = get_device()
    
    # 初始化增强数据收集器
    data_collector = None
    if DATA_COLLECTION_AVAILABLE:
        try:
            data_collector = EnhancedTrainingDataCollector("credit", auto_save_interval=3)
            # 收集配置信息
            data_collector.collect_hyperparameter_config(cfg)
            print(f"✅ 增强数据收集器初始化成功: {data_collector.session_id}")
        except Exception as e:
            print(f"⚠️ 数据收集器初始化失败: {e}")
            data_collector = None
    
    # 初始化检查点和日志目录
    checkpoint_dir = Path(cfg["output_dir"]) / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_dir = Path(cfg["output_dir"]) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    
    # 初始化训练状态
    best_val_auc = 0.0
    start_epoch = 0
    
    # 设置日志记录
    log_path = log_dir / f"training_data_{cfg.get('current_seed', cfg.get('seed_list', [0])[0])}.json"
    log_data = []
    log_interval_steps = cfg["train"].get("log_interval_steps", 10)
    
    # 处理训练模式 - 优先使用标准格式 train.run_mode
    training_mode = cfg.get("train", {}).get("run_mode", "train_from_scratch")
    latest_checkpoint_path = checkpoint_dir / "latest.pth"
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
        
        # 创建时间戳格式的备份目录名
        from datetime import datetime
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # 备份现有检查点
        checkpoint_files = list(checkpoint_dir.glob("*.pth"))
        if checkpoint_files:
            backup_dir = checkpoint_dir / f"backup_{timestamp}"
            backup_dir.mkdir(exist_ok=True)
            import shutil
            for ckpt_file in checkpoint_files:
                if not ckpt_file.name.startswith("backup"):
                    shutil.move(str(ckpt_file), str(backup_dir / ckpt_file.name))
            print(f"Existing checkpoints backed up to: {backup_dir}")
        
        # 备份现有日志
        if log_dir.exists():
            log_files = []
            for pattern in ["*.json", "*.csv", "*.log", "*.txt"]:
                for file_path in log_dir.glob(pattern):
                    if not file_path.name.startswith("backup"):
                        log_files.append(file_path)
            if log_files:
                import shutil
                backup_dir = log_dir / f"backup_{timestamp}"
                backup_dir.mkdir(exist_ok=True)
                for log_file in log_files:
                    shutil.move(str(log_file), str(backup_dir / log_file.name))
                print(f"Existing logs backed up to: {backup_dir}")
        
        start_epoch = 0
        best_val_auc = 0.0
        
    elif training_mode == "resume_training":
        print("=== RESUME TRAINING MODE ===")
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
                    start_epoch = 0
                    best_val_auc = 0.0
                    print("Finetune mode: loaded weights only; starting from epoch 0")
                else:
                    # resume：尽可能加载所有状态
                    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
                        start_epoch = checkpoint.get("epoch", -1) + 1
                        best_val_auc = checkpoint.get("best_val_auc", 0.0)
                        print(f"Successfully resumed from epoch {checkpoint.get('epoch', -1)}, best_val_auc: {best_val_auc:.4f}")
                    else:
                        # 仅权重可用，退化为 finetune
                        start_epoch = 0
                        best_val_auc = 0.0
                        print("Provided checkpoint is weights-only; falling back to finetune from epoch 0")
            except Exception as e:
                print(f"Error loading checkpoint: {e}")
                print("Starting training from scratch...")
                start_epoch = 0
                best_val_auc = 0.0
        else:
            print("No checkpoint found. Starting training from scratch...")
            start_epoch = 0
            best_val_auc = 0.0
    
    # 数据加载（若外部未传 feature_dim，则自动从 CSV 推断）
    dl_train, dl_val, dl_test, inferred_dim = _load_credit_dataset(cfg)
    feature_dim = int(feature_dim or inferred_dim)

    model = build_model(feature_dim, cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["train"]["optimizer"]["lr"]), weight_decay=float(cfg["train"]["optimizer"].get("weight_decay", 0.0)))
    
    # 初始化敏感性分析器（如果启用准确率指导功能）
    sensitivity_analyzer = None
    if cfg.get("accuracy_guidance", {}).get("enabled", False):
        analyzer_cfg = cfg.get("accuracy_guidance", {}).get("analyzer", {})
        
        # 构建任务特定的报告保存目录
        base_report_dir = analyzer_cfg.get("report_save_dir", "./accuracy_analysis_reports")
        task_report_dir = f"{base_report_dir}/credit"
        
        sensitivity_analyzer = AccuracySensitivityAnalyzer(
            model=model,
            device=device,
            default_max_samples=int(analyzer_cfg.get("default_max_samples", 100)),
            max_analysis_time=float(analyzer_cfg.get("max_analysis_time", 120.0)),  # 信用卡数据分析时间稍短
            enable_smart_sampling=bool(analyzer_cfg.get("enable_smart_sampling", True)),
            save_detailed_reports=bool(analyzer_cfg.get("save_detailed_reports", True)),
            report_save_dir=task_report_dir,
        )
    
    # 学习率调度器设置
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
                    if self.last_epoch < self._warmup_epochs:
                        scale = float(self.last_epoch + 1) / float(self._warmup_epochs)
                        return [base_lr * scale for base_lr in self.base_lrs]
                    self._base.last_epoch = self.last_epoch - self._warmup_epochs
                    return self._base.get_last_lr()

                def step(self, epoch=None):
                    super().step(epoch)
                    if self.last_epoch >= self._warmup_epochs:
                        self._base.step(epoch=None)

            sched = _WarmupThenScheduler(opt, warmup_epochs=warmup_epochs, base=base_scheduler)
        else:
            sched = base_scheduler
    
    # 加载检查点状态（如果需要）
    if training_mode == "resume_training" and (explicit_resume_path or latest_checkpoint_path.exists()):
        resume_path = explicit_resume_path if explicit_resume_path else latest_checkpoint_path
        if resume_path.exists() and resume_policy == "resume":
            try:
                checkpoint = torch.load(resume_path, map_location=device, weights_only=False)
                if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
                    model.load_state_dict(checkpoint["model_state_dict"], strict=False)
                    try:
                        opt.load_state_dict(checkpoint["optimizer_state_dict"])
                    except Exception as e:
                        print(f"Warning: Could not load optimizer state: {e}")
                    if sched and checkpoint.get("scheduler_state_dict"):
                        try:
                            sched.load_state_dict(checkpoint["scheduler_state_dict"])
                        except Exception as e:
                            print(f"Warning: Could not load scheduler state: {e}")
                else:
                    model.load_state_dict(checkpoint, strict=False)
            except Exception as e:
                print(f"Error loading checkpoint states: {e}")
    
    from torch.amp import GradScaler, autocast
    device_type = device if isinstance(device, str) else device.type
    amp_enabled = bool(cfg["train"].get("amp", True)) and (device_type == "cuda")
    scaler = GradScaler(device_type, enabled=amp_enabled)

    class_weighting = bool(cfg["train"].get("class_weighting", True))
    if class_weighting:
        # 计算类别权重：n_samples / (n_classes * bincount)
        labels = torch.cat([y for _, y in dl_train]).long()
        bincount = torch.bincount(labels, minlength=2).float()
        weights = (labels.numel() / (2.0 * bincount)).to(device)
    else:
        weights = torch.tensor([1.0, 1.0], device=device)

    def evaluate(dloader: torch.utils.data.DataLoader) -> Dict:
        model.eval()
        all_logits: List[torch.Tensor] = []
        all_targets: List[torch.Tensor] = []
        with torch.no_grad():
            for xb, yb in dloader:
                xb = xb.to(device)
                yb = yb.to(device)
                logits = model(xb)
                
                # 处理不同的输出维度
                if logits.shape[-1] == 1:
                    # 单输出二分类 (sigmoid)
                    all_logits.append(logits.view(-1))
                elif logits.shape[-1] == 2:
                    # 双输出二分类 (softmax) - 取正类的logit
                    all_logits.append(logits[:, 1])
                else:
                    raise ValueError(f"不支持的输出维度: {logits.shape[-1]}")
                
                all_targets.append(yb.view(-1))
        logits_cat = torch.cat(all_logits)
        targets_cat = torch.cat(all_targets)
        precision, recall, f1_score = binary_cls_metrics(logits_cat, targets_cat)
        
        m = {
            "precision": precision,
            "recall": recall,
            "f1": f1_score,
            "auc": binary_roc_auc(logits_cat, targets_cat),
            "pr_auc": binary_pr_auc(logits_cat, targets_cat)
        }
        return m

    # 训练循环
    steps_per_epoch = len(dl_train)
    interval = int(cfg["lnn"].get("surgery_interval_steps", 999999)) if "lnn" in cfg else 999999
    surgery_warmup_epochs = int(cfg["lnn"].get("surgery_warmup_epochs", 5)) if "lnn" in cfg else 5
    
    # Track input shape changes for debugging
    _prev_xb_shape = None
    
    # 增加训练指标收集变量
    train_loss_epoch = 0.0
    train_samples_count = 0
    train_correct_predictions = 0
    
    best_auc = best_val_auc
    for epoch in range(start_epoch, int(cfg["train"]["epochs"])):
        model.train()
        
        # 重置训练指标
        train_loss_epoch = 0.0
        train_samples_count = 0
        train_correct_predictions = 0
        for it, (xb, yb) in enumerate(dl_train):
            xb = xb.to(device)
            yb = yb.to(device)
            
            # Only print if shape changes
            current_xb_shape = xb.shape
            if current_xb_shape != _prev_xb_shape:
                print(f"Input xb shape before model: {current_xb_shape}")
                _prev_xb_shape = current_xb_shape
            
            with step_timer() as stats, autocast(device_type, enabled=scaler.is_enabled()):
                logits = model(xb)
                
                # 检查输出维度，适应不同的分类方式
                if logits.shape[-1] == 1:
                    # 单输出二分类 (sigmoid)
                    logits = logits.view(-1)
                    w = torch.where(yb > 0.5, weights[1], weights[0])
                    loss = F.binary_cross_entropy_with_logits(logits, yb, weight=w)
                elif logits.shape[-1] == 2:
                    # 双输出二分类 (softmax)
                    yb_long = yb.long()  # 转换为长整型用于交叉熵
                    # 计算类别权重
                    class_weights = torch.tensor([weights[0], weights[1]], device=logits.device)
                    loss = F.cross_entropy(logits, yb_long, weight=class_weights)
                else:
                    raise ValueError(f"不支持的输出维度: {logits.shape[-1]}")
                
            
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            
            # 收集训练指标
            train_loss_epoch += loss.item()
            train_samples_count += xb.size(0)
            
            # 计算训练准确率（对于二分类任务）
            with torch.no_grad():
                if logits.shape[-1] == 1 or len(logits.shape) == 1:
                    # 单输出二分类 (sigmoid)
                    probs = torch.sigmoid(logits)
                    pred_binary = (probs > 0.5).float()
                    train_correct_predictions += (pred_binary == yb.float()).sum().item()
                elif logits.shape[-1] == 2:
                    # 双输出二分类 (softmax)
                    pred_classes = torch.argmax(logits, dim=1)
                    train_correct_predictions += (pred_classes == yb.long()).sum().item()
            
            # 更新生命值
            if hasattr(model[1], 'net') and isinstance(model[1].net, LifeSequential):
                model[1].net.step_life()
            
            # 生命神经网络监控和动态调整
            global_step = epoch * steps_per_epoch + it + 1
            
            # 初始化神经元活动跟踪器（如果还没有初始化）
            if (epoch + 1) > surgery_warmup_epochs and hasattr(model[1], 'net') and isinstance(model[1].net, LifeSequential):
                if not hasattr(train, '_neuron_tracker'):
                    from life_NN.utils.neuron_activity_tracker import NeuronActivityTracker
                    
                    # 从配置获取报告间隔
                    report_interval = cfg.get("lnn", {}).get("neuron_report_interval", 300)
                    train._neuron_tracker = NeuronActivityTracker(report_interval_steps=report_interval)
                    train._neuron_tracker.initialize_tracking(model[1].net, global_step)
                    print(f"🔍 神经元活动跟踪器已启动")
                    print(f"    ⏰ 报告间隔: 每 {report_interval} 步")
                
                # 更新神经元活动跟踪
                if hasattr(train, '_neuron_tracker'):
                    train._neuron_tracker.update_and_check_report(model[1].net, global_step)
            
            # 每步都进行层级监控和潜在的结构调整
            if (epoch + 1) > surgery_warmup_epochs and hasattr(model[1], 'net') and isinstance(model[1].net, LifeSequential):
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
                            network=model[1].net,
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
                        
                        print(f"✨ {layer_config['strategy_type']}层级调整系统已启用 (模式: {layer_config['safety_mode']})")
                    else:
                        train._layer_coordinator = None
                        train._safety_manager = None
                        train._strategy_type = None
                
                # 执行层级动态变化协调
                if hasattr(train, '_layer_coordinator') and train._layer_coordinator is not None:
                    # 计算验证损失（简化为训练损失）
                    val_loss = loss.item()
                    
                    # 计算当前AUC（简化处理）
                    with torch.no_grad():
                        if logits.shape[-1] == 1:
                            # 单输出二分类 (sigmoid)
                            probs = torch.sigmoid(logits).squeeze()
                        elif logits.shape[-1] == 2:
                            # 双输出二分类 (softmax)
                            probs = torch.softmax(logits, dim=-1)[:, 1]  # 取正类概率
                        else:
                            probs = torch.zeros(logits.shape[0], device=logits.device)
                        
                        # 简化的AUC计算，实际训练中会使用更精确的方法
                        current_auc = 0.5  # 占位符
                    
                    # 收集训练指标
                    training_metrics = {
                        'auc': current_auc,
                        'step_time_ms': stats.ms,
                        'throughput_per_s': (xb.size(0) / (stats.ms / 1000.0 + 1e-12)),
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
                        print(f"\n🔄 Step {global_step}: 表格数据网络结构发生变化")
                        for action in coord_result.get('actions_taken', []):
                            print(f"    ✨ {action}")
                        
                        # 显示网络状态摘要
                        try:
                            network_summary = train._layer_coordinator.get_network_summary()
                            if network_summary:
                                print(f"    📊 网络状态: 深度={network_summary.get('depth', 'N/A')}, "
                                      f"生命层={network_summary.get('life_layers', 'N/A')}, "
                                      f"总神经元={network_summary.get('total_neurons', 'N/A')}")
                                print(f"    💳 当前AUC: {current_auc:.4f}")
                        except:
                            pass
                    
                    # 记录警告和错误
                    if coord_result.get('warnings'):
                        for warning in coord_result['warnings']:
                            # 使用协调器的去重警告方法，为每种警告类型指定唯一键
                            if hasattr(train._layer_coordinator, 'print_warning_once'):
                                # 为"未找到合适的层级插入位置"这类警告使用特定键
                                if "未找到合适的层级插入位置" in warning:
                                    warning_key = "insertion_position_not_found"
                                elif "层级插入失败" in warning:
                                    warning_key = "layer_insertion_failed"
                                else:
                                    warning_key = warning  # 其他警告使用原文作为键
                                
                                train._layer_coordinator.print_warning_once(warning, warning_key)
                            else:
                                print(f"⚠️ 层级动态变化警告: {warning}")
                    
                    if not coord_result.get('validation_passed', True):
                        print(f"❌ 层级动态变化验证失败")
                
                # 传统的神经元级手术（保持兼容性）
                if global_step % interval == 0:
                    # 导入适配器中的surgery_step函数
                    from life_NN.utils.surgery.surgery_adapter import surgery_step
                    
                    # 执行生命循环：死亡与再生的平衡
                    new_opt = surgery_step(
                        net=model[1].net, 
                        old_opt=opt,
                        per_layer_fraction=float(cfg["lnn"]["regrow"]["per_layer_fraction"]),
                        min_new=int(cfg["lnn"]["regrow"]["min_new"]),
                        max_new_total=int(cfg["lnn"]["regrow"]["max_new_total"]),
                        strategy=str(cfg["lnn"]["regrow"]["strategy"]),
                        input_bias_gamma=float(cfg["lnn"]["regrow"]["input_bias_gamma"]),
                        init_scale=float(cfg["lnn"]["regrow"]["init_scale"]),
                        birth_life=None if str(cfg["lnn"]["regrow"]["birth_life"]).lower() == "auto" else float(cfg["lnn"]["regrow"]["birth_life"]),
                        migrate_adam_state=True
                    )
                    if new_opt is not None:
                        opt = new_opt
            
            # 执行敏感性分析（如果启用且到达分析间隔）
            sensitivity_analysis_interval = cfg.get("accuracy_guidance", {}).get("sensitivity_analysis", {}).get("analysis_interval", 1000)
            if sensitivity_analyzer and global_step > 0 and global_step % sensitivity_analysis_interval == 0:
                try:
                    print(f"🔍 执行敏感性分析 (步骤 {global_step})...")
                    analysis_result = sensitivity_analyzer.analyze_network_sensitivity(
                        val_loader=dl_val,
                        global_step=global_step,
                        save_report=True,
                        max_samples=5  # 限制分析样本数量
                    )
                    
                    # 简洁的敏感性分析报告
                    if hasattr(analysis_result, 'network_stats'):
                        network_stats = analysis_result.network_stats
                        alive_ratio = network_stats.get('alive_neuron_ratio', 0) * 100
                        mean_sensitivity = network_stats.get('sensitivity_stats', {}).get('mean', 0)
                        baseline_auc = analysis_result.baseline_accuracy
                        print(f"✅ 敏感性分析完成 - 存活率: {alive_ratio:.1f}%, 平均敏感性: {mean_sensitivity:.3f}, 基准AUC: {baseline_auc:.4f}")
                        
                        # 只显示第一条关键建议
                        if hasattr(analysis_result, 'recommendations') and analysis_result.recommendations:
                            print(f"   💡 {analysis_result.recommendations[0]}")
                    else:
                        print(f"✅ 敏感性分析完成 - 基准AUC: {analysis_result.baseline_accuracy:.4f}")
                except Exception as e:
                    print(f"⚠️ 敏感性分析失败: {e}")
            
            # 记录训练日志
            if global_step % log_interval_steps == 0:
                log_entry = {
                    "epoch": epoch,
                    "global_step": global_step,
                    "loss": loss.item(),
                    "val_auc": -1.0,  # 占位符，在epoch结束时更新
                    "metrics": {
                        "step_time_ms": stats.ms,
                        "throughput_per_s": (xb.size(0) / (stats.ms / 1000.0 + 1e-12)),
                        "max_cuda_mem_bytes": int(stats.max_cuda_mem),
                    },
                    "lnn_stats": {},  # 收集LNN统计信息
                    "layer_dynamics": {},  # 新增：层级动态变化统计
                }
                # 收集LNN特定统计信息
                if isinstance(model[1], LifeSequential):
                    lnn_stats = {}
                    for idx, layer in enumerate(model[1].net.layers):
                        if isinstance(layer, LifeLinear):
                            lnn_stats[f"fc{idx//2 + 1}_out_features"] = layer.out_features
                            lnn_stats[f"fc{idx//2 + 1}_life_mean"] = layer.life.mean().item()
                            lnn_stats[f"fc{idx//2 + 1}_life_std"] = layer.life.std().item()
                    log_entry["lnn_stats"] = lnn_stats
                
                # 收集层级动态变化统计（使用通用函数）
                try:
                    from life_NN.utils.layer_dynamics_logger import collect_layer_dynamics_stats
                    layer_dynamics_stats = collect_layer_dynamics_stats(train)
                except ImportError:
                    layer_dynamics_stats = {"enabled": False, "reason": "logger_not_available"}
                
                log_entry["layer_dynamics"] = layer_dynamics_stats
                log_data.append(log_entry)

        # 学习率调度
        if sched is not None:
            sched.step()

        # 验证评估
        metrics_val = evaluate(dl_val)
        print(f"epoch={epoch+1} val_auc={metrics_val['auc']:.4f} pr_auc={metrics_val['pr_auc']:.4f} f1={metrics_val['f1']:.4f} recall={metrics_val['recall']:.4f}")
        
        # 收集epoch数据
        if data_collector:
            try:
                # 计算平均训练指标
                avg_train_loss = train_loss_epoch / len(dl_train) if len(dl_train) > 0 else 0.0
                train_accuracy = train_correct_predictions / train_samples_count if train_samples_count > 0 else 0.0
                
                epoch_metrics = {
                    "train_accuracy": train_accuracy,  # 二分类训练准确率
                    "train_loss": avg_train_loss,  # 平均训练损失
                    "val_accuracy": metrics_val['auc'],  # 使用AUC作为主要指标
                    "val_loss": 0.0,  # 验证损失（可以后续添加）
                    "val_auc": metrics_val['auc'],
                    "val_pr_auc": metrics_val['pr_auc'],
                    "val_f1": metrics_val['f1'],
                    "val_recall": metrics_val['recall'],
                    "learning_rate": sched.get_last_lr()[0] if sched and hasattr(sched, 'get_last_lr') else cfg["train"]["lr"],
                    "epoch_time": 0.0,  # 可以添加时间统计
                    "memory_usage": torch.cuda.memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
                }
                
                # 收集网络信息
                network_info = {
                    "alive_neurons": sum(1 for module in model.modules() 
                                       if hasattr(module, 'life_values') and 
                                       hasattr(module, 'life_threshold') and
                                       (module.life_values > module.life_threshold).sum().item()),
                    "network_depth": len([m for m in model.modules() if isinstance(m, (nn.Linear, LifeLinear))]),
                    "parameters_count": sum(p.numel() for p in model.parameters() if p.requires_grad),
                    "feature_dim": feature_dim or 30
                }
                
                data_collector.collect_epoch_data(epoch + 1, epoch_metrics, network_info)
            except Exception as e:
                print(f"⚠️ Epoch数据收集失败: {e}")
        
        # 更新当前epoch的所有日志条目的验证AUC
        for entry in log_data:
            if entry["epoch"] == epoch:
                entry["val_auc"] = metrics_val['auc']
        
        # 保存日志
        with open(log_path, "w", encoding="utf-8") as f:
            json.dump(log_data, f, indent=4)

        # 检查点保存逻辑
        checkpoint_interval = cfg["train"].get("checkpoint_interval_epochs", 10)
        if (epoch + 1) % checkpoint_interval == 0:
            checkpoint_path = checkpoint_dir / f"epoch_{epoch+1:03d}.pth"
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": opt.state_dict(),
                "scheduler_state_dict": sched.state_dict() if sched else None,
                "val_auc": metrics_val['auc'],
                "best_val_auc": best_auc,
            }, checkpoint_path)
            
            # 更新latest.pth链接
            (checkpoint_dir / "latest.pth").unlink(missing_ok=True)
            try:
                os.link(checkpoint_path, checkpoint_dir / "latest.pth")
            except Exception:
                import shutil
                shutil.copy2(checkpoint_path, checkpoint_dir / "latest.pth")

        # 保存最佳模型
        if metrics_val["auc"] > best_auc:
            best_auc = metrics_val["auc"]
            best_model_path = checkpoint_dir / "best_model.pth"
            torch.save(model.state_dict(), best_model_path)
            print(f"New best model saved with val_auc: {best_auc:.4f}")

    # 最终在测试集评估
    metrics_test = evaluate(dl_test)
    print(f"TEST auc={metrics_test['auc']:.4f} pr_auc={metrics_test['pr_auc']:.4f} f1={metrics_test['f1']:.4f} recall={metrics_test['recall']:.4f} precision={metrics_test['precision']:.4f}")
    
    # 保存收集的数据
    if data_collector:
        try:
            session_path = data_collector.save_training_session(completed=True)
            print(f"📊 Credit训练数据已保存到: {session_path}")
        except Exception as e:
            print(f"⚠️ 数据保存失败: {e}")
