"""
信用卡欺诈检测（表格数据）在经典神经网络上的训练器实现。

功能与特点：
- 使用固定结构的 `TabMLPBackbone` + 标准 `MLP` 头
- 与LNN版本保持相同的数据处理和评估逻辑
- 支持完整的检查点保存、恢复和训练日志记录功能
- 作为LNN的性能对比基线
"""
from __future__ import annotations

from typing import Dict, Tuple, List
import time
import os
import json

import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np
from pathlib import Path
from torch.utils.data import Dataset, DataLoader, TensorDataset
from torch.optim.lr_scheduler import CosineAnnealingLR, _LRScheduler
# 移除sklearn依赖，使用PyTorch原生实现

from classic_NN.models.backbones import TabMLPBackbone
from classic_NN.models.heads import MLP
from common.config import get_device
from common.metrics import binary_cls_metrics, binary_roc_auc, binary_pr_auc
from common.profiler import step_timer


def build_model(in_features: int, cfg: Dict) -> nn.Module:
    """
    构建信用卡欺诈检测模型（经典版本）
    
    参数:
        in_features: 输入特征维度
        cfg: 配置字典，包含模型参数
    
    返回:
        完整的分类模型
    """
    # 从配置文件读取模型参数
    model_cfg = cfg.get("model", {})
    backbone_cfg = model_cfg.get("backbone", {})
    head_cfg = model_cfg.get("head", {})
    
    # 构建backbone
    backbone = TabMLPBackbone(
        in_features, 
        hidden_dims=backbone_cfg.get("hidden_dims", [128, 64]),
        dropout=backbone_cfg.get("dropout", 0.1)
    )
    
    # 构建分类头
    head_layers = head_cfg.get("layers", [64, 32, 1])
    if head_layers[0] != backbone.out_features:
        head_layers[0] = backbone.out_features
    if head_layers[-1] != 1:
        head_layers[-1] = 1
    
    head = MLP(head_layers)
    model = nn.Sequential(backbone, head)
    
    print(f"构建经典MLP模型: backbone={backbone_cfg.get('hidden_dims', [128, 64])}, head={head_layers}")
    return model


def _stratified_split(X: np.ndarray, y: np.ndarray, test_size: float, random_state: int = 0) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    分层抽样数据分割（不依赖sklearn）
    """
    np.random.seed(random_state)
    
    # 获取每个类别的索引
    unique_classes = np.unique(y)
    train_indices = []
    test_indices = []
    
    for cls in unique_classes:
        cls_indices = np.where(y == cls)[0]
        np.random.shuffle(cls_indices)
        
        n_test = int(len(cls_indices) * test_size)
        test_indices.extend(cls_indices[:n_test])
        train_indices.extend(cls_indices[n_test:])
    
    train_indices = np.array(train_indices)
    test_indices = np.array(test_indices)
    
    return X[train_indices], X[test_indices], y[train_indices], y[test_indices]


def _standardize_features(X_train: np.ndarray, X_val: np.ndarray, X_test: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    特征标准化（不依赖sklearn）
    """
    # 计算训练集的均值和标准差
    mean = np.mean(X_train, axis=0)
    std = np.std(X_train, axis=0)
    std = np.where(std == 0, 1, std)  # 避免除零
    
    # 标准化所有数据集
    X_train_scaled = (X_train - mean) / std
    X_val_scaled = (X_val - mean) / std
    X_test_scaled = (X_test - mean) / std
    
    return X_train_scaled, X_val_scaled, X_test_scaled


def _compute_class_weights(y: np.ndarray) -> np.ndarray:
    """
    计算类权重（不依赖sklearn）
    """
    unique_classes, counts = np.unique(y, return_counts=True)
    total_samples = len(y)
    n_classes = len(unique_classes)
    
    # 计算平衡权重
    weights = total_samples / (n_classes * counts)
    return weights


def _load_credit_data(cfg: Dict) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    加载并预处理信用卡欺诈检测数据
    
    返回:
        X_train, X_val, X_test, y_train, y_val, y_test
    """
    data_path = Path(cfg["dataset"]["path"]) / "creditcardfraud.csv"
    if not data_path.exists():
        raise FileNotFoundError(f"数据文件不存在: {data_path}")
    
    # 读取数据
    df = pd.read_csv(data_path)
    print(f"加载数据: {df.shape[0]} 样本, {df.shape[1]} 特征")
    
    # 分离特征和标签
    target_col = cfg["dataset"].get("target", "Class")
    if target_col not in df.columns:
        raise ValueError(f"目标列 '{target_col}' 不存在于数据中")
    
    X = df.drop(columns=[target_col]).values.astype(np.float32)
    y = df[target_col].values.astype(np.float32)
    
    print(f"正样本比例: {y.mean():.4f}")
    
    # 数据分割
    split_cfg = cfg["dataset"].get("split", {"train": 0.8, "val": 0.1, "test": 0.1})
    stratify = cfg["dataset"].get("stratify", True)
    random_state = cfg.get("current_seed", 0)
    
    if stratify:
        # 先分出训练集和临时集
        X_train, X_temp, y_train, y_temp = _stratified_split(
            X, y, 
            test_size=1.0 - split_cfg["train"],
            random_state=random_state
        )
        
        # 再从临时集分出验证集和测试集
        val_ratio = split_cfg["val"] / (split_cfg["val"] + split_cfg["test"])
        X_val, X_test, y_val, y_test = _stratified_split(
            X_temp, y_temp,
            test_size=1.0 - val_ratio,
            random_state=random_state + 1
        )
    else:
        # 简单随机分割
        np.random.seed(random_state)
        indices = np.random.permutation(len(X))
        
        train_end = int(len(X) * split_cfg["train"])
        val_end = train_end + int(len(X) * split_cfg["val"])
        
        train_idx = indices[:train_end]
        val_idx = indices[train_end:val_end]
        test_idx = indices[val_end:]
        
        X_train, X_val, X_test = X[train_idx], X[val_idx], X[test_idx]
        y_train, y_val, y_test = y[train_idx], y[val_idx], y[test_idx]
    
    # 标准化特征
    X_train, X_val, X_test = _standardize_features(X_train, X_val, X_test)
    
    print(f"数据分割: 训练={X_train.shape[0]}, 验证={X_val.shape[0]}, 测试={X_test.shape[0]}")
    
    # 转换为张量
    return (
        torch.from_numpy(X_train), torch.from_numpy(X_val), torch.from_numpy(X_test),
        torch.from_numpy(y_train), torch.from_numpy(y_val), torch.from_numpy(y_test)
    )


def train(cfg: Dict, feature_dim: int | None = None) -> None:
    device = get_device()
    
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
    
    # 处理训练模式
    training_mode = cfg.get("training_mode", "resume_training")
    latest_checkpoint_path = checkpoint_dir / "latest.pth"
    explicit_resume_path = cfg.get("train", {}).get("resume_from", None)
    resume_policy = str(cfg.get("train", {}).get("resume_policy", "resume")).lower()
    
    if explicit_resume_path:
        from pathlib import Path as _P
        explicit_resume_path = _P(explicit_resume_path)
        if not explicit_resume_path.is_absolute():
            explicit_resume_path = _P(cfg["output_dir"]) / explicit_resume_path
    
    if training_mode == "train_from_scratch":
        print("=== TRAINING FROM SCRATCH MODE ===")
        print("Ignoring any existing checkpoints and starting fresh training.")
        
        # 备份现有检查点
        if latest_checkpoint_path.exists():
            backup_dir = checkpoint_dir / f"backup_{int(torch.randn(1).item() * 1000000)}"
            backup_dir.mkdir(exist_ok=True)
            import shutil
            for ckpt_file in checkpoint_dir.glob("*.pth"):
                if ckpt_file.name != "backup":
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
                backup_dir = log_dir / f"backup_{int(torch.randn(1).item() * 1000000)}"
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

    # 加载数据
    X_train, X_val, X_test, y_train, y_val, y_test = _load_credit_data(cfg)
    actual_feature_dim = X_train.shape[1]
    
    # 创建数据加载器
    train_dataset = TensorDataset(X_train, y_train)
    val_dataset = TensorDataset(X_val, y_val)
    test_dataset = TensorDataset(X_test, y_test)
    
    batch_size = int(cfg["train"].get("batch_size", 1024))
    dl_train = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=int(cfg["train"].get("num_workers", 0)))
    dl_val = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=int(cfg["train"].get("num_workers", 0)))
    dl_test = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=int(cfg["train"].get("num_workers", 0)))

    # 构建模型
    model = build_model(actual_feature_dim, cfg).to(device)
    
    # 优化器设置
    opt = torch.optim.AdamW(
        model.parameters(), 
        lr=float(cfg["train"]["optimizer"]["lr"]), 
        weight_decay=float(cfg["train"]["optimizer"].get("weight_decay", 1e-5))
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
    
    # 类权重处理
    class_weights = None
    if cfg["train"].get("class_weighting", False):
        weights = _compute_class_weights(y_train.numpy())
        class_weights = torch.tensor(weights, dtype=torch.float32, device=device)
        print(f"使用类权重: {class_weights}")
    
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
    amp_enabled = bool(cfg["train"].get("amp", True)) and (device.type == "cuda")
    scaler = GradScaler(device.type, enabled=amp_enabled)

    def evaluate(dloader: DataLoader) -> Tuple[float, float, Dict[str, float]]:
        """评估模型性能"""
        model.eval()
        all_preds = []
        all_labels = []
        total_loss = 0.0
        
        with torch.no_grad():
            for xb, yb in dloader:
                xb = xb.to(device)
                yb = yb.to(device)
                
                with autocast(device.type, enabled=scaler.is_enabled()):
                    logits = model(xb).squeeze(-1)
                    if class_weights is not None:
                        # 为每个样本分配对应类别的权重
                        sample_weights = class_weights[yb.long()]
                        loss = F.binary_cross_entropy_with_logits(logits, yb, weight=sample_weights)
                    else:
                        loss = F.binary_cross_entropy_with_logits(logits, yb)
                
                total_loss += loss.item() * xb.size(0)
                probs = torch.sigmoid(logits)
                all_preds.extend(probs.cpu().numpy())
                all_labels.extend(yb.cpu().numpy())
        
        avg_loss = total_loss / len(dloader.dataset)
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        
        # 计算各种指标
        # 将numpy数组转换为张量以兼容metrics函数
        labels_tensor = torch.from_numpy(all_labels)
        preds_tensor = torch.from_numpy(all_preds)
        
        # 将概率转换回logits（因为metrics函数期望logits）
        # logit(p) = log(p / (1 - p))
        eps = 1e-7  # 防止数值不稳定
        preds_clamped = torch.clamp(preds_tensor, eps, 1 - eps)
        logits_tensor = torch.log(preds_clamped / (1 - preds_clamped))
        
        auc = binary_roc_auc(logits_tensor, labels_tensor)
        pr_auc = binary_pr_auc(logits_tensor, labels_tensor)
        
        # 使用logits计算分类指标（binary_cls_metrics会自动应用sigmoid和阈值）
        cls_metrics = binary_cls_metrics(logits_tensor, labels_tensor, threshold=0.5)
        
        metrics = {
            "auc": auc,
            "pr_auc": pr_auc,
            "f1": cls_metrics["f1"],
            "recall": cls_metrics["recall"],
            "precision": cls_metrics["precision"],
        }
        
        return avg_loss, auc, metrics

    # 训练循环
    steps_per_epoch = len(dl_train)
    for epoch in range(start_epoch, int(cfg["train"]["epochs"])):
        model.train()
        for it, (xb, yb) in enumerate(dl_train):
            xb = xb.to(device)
            yb = yb.to(device)
            
            with step_timer() as stats, autocast(device.type, enabled=scaler.is_enabled()):
                logits = model(xb).squeeze(-1)
                if class_weights is not None:
                    # 为每个样本分配对应类别的权重
                    sample_weights = class_weights[yb.long()]
                    loss = F.binary_cross_entropy_with_logits(logits, yb, weight=sample_weights)
                else:
                    loss = F.binary_cross_entropy_with_logits(logits, yb)
            
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            
            # 记录训练日志
            global_step = epoch * steps_per_epoch + it + 1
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
                }
                log_data.append(log_entry)

        # 学习率调度
        if sched is not None:
            sched.step()

        # 验证评估
        val_loss, val_auc, val_metrics = evaluate(dl_val)
        print(f"epoch={epoch+1} val_loss={val_loss:.4f} val_auc={val_auc:.4f} val_f1={val_metrics['f1']:.4f}")
        
        # 更新当前epoch的所有日志条目的验证指标
        for entry in log_data:
            if entry["epoch"] == epoch:
                entry["val_auc"] = val_auc
                entry["metrics"].update(val_metrics)
        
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
                "val_auc": val_auc,
                "best_val_auc": best_val_auc,
            }, checkpoint_path)
            
            # 更新latest.pth链接
            (checkpoint_dir / "latest.pth").unlink(missing_ok=True)
            try:
                os.link(checkpoint_path, checkpoint_dir / "latest.pth")
            except Exception:
                import shutil
                shutil.copy2(checkpoint_path, checkpoint_dir / "latest.pth")

        # 保存最佳模型
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_model_path = checkpoint_dir / "best_model.pth"
            torch.save(model.state_dict(), best_model_path)
            print(f"New best model saved with val_auc: {best_val_auc:.4f}")

    # 最终测试评估
    test_loss, test_auc, test_metrics = evaluate(dl_test)
    print(f"TEST loss={test_loss:.4f} auc={test_auc:.4f} f1={test_metrics['f1']:.4f}")

