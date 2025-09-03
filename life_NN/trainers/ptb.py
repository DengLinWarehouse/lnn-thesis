"""
Penn Treebank（PTB）语言模型在生命神经网络（LNN）上的训练器实现。

说明：
- 使用 `LstmSmall` 作为主干，`LMHead` 作为词汇投影头。
- 接入简单的 PTB 文本读取与分词（基于空格切分），构造词表并数值化。
- 使用标准 BPTT（截断反向传播）训练循环，评估困惑度（PPL）。
- 支持完整的检查点保存、恢复和训练日志记录功能。
"""
from __future__ import annotations

from typing import Dict, List, Tuple
import time
import os
import json

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR, _LRScheduler
from pathlib import Path
import math

from life_NN.models.backbones import LstmSmall
from life_NN.models.layers import LifeLinear, LifeSequential
from common.config import get_device
from common.metrics import perplexity
from common.profiler import step_timer



class LMHead(nn.Module):
    def __init__(self, hidden: int, vocab_size: int, use_life_linear: bool = True) -> None:
        super().__init__()
        if use_life_linear:
            # 使用LifeLinear实现生命神经网络机制
            self.proj = LifeLinear(hidden, vocab_size, kill_fraction_max=0.1)
        else:
            self.proj = nn.Linear(hidden, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


def build_model(vocab_size: int, cfg: Dict) -> nn.Module:
    """
    构建PTB语言模型
    
    参数:
        vocab_size: 词汇表大小
        cfg: 配置字典，包含模型参数
    
    返回:
        完整的语言模型
    """
    # 从配置文件读取LSTM参数，如果没有则使用默认值
    lstm_params = cfg.get("model", {}).get("lstm_params", {})
    emb_dim = int(lstm_params.get("emb_dim", 256))
    hidden_dim = int(lstm_params.get("hidden_dim", 650))
    num_layers = int(lstm_params.get("num_layers", 2))
    
    print(f"构建LSTM模型: emb_dim={emb_dim}, hidden_dim={hidden_dim}, num_layers={num_layers}")
    
    # 创建LSTM核心，传入配置参数
    core = LstmSmall(vocab_size, emb=emb_dim, hidden=hidden_dim, num_layers=num_layers)
    
    # 检查是否启用生命神经网络头部
    use_life_head = cfg.get("model", {}).get("head", {}).get("type") == "LifeLinear"
    head = LMHead(core.hidden, vocab_size, use_life_linear=use_life_head)
    
    if use_life_head:
        # 使用LifeSequential包装以支持生命机制
        model = nn.Sequential(core, LifeSequential([head]))
        print("使用生命神经网络头部 (LifeLinear)")
    else:
        model = nn.Sequential(core, head)
        print("使用标准线性头部")
    
    return model


class _PTBDataset(Dataset):
    """将长 token 序列按 BPTT 长度切片生成 (x, y) 对。"""
    def __init__(self, tokens: List[int], bptt: int):
        self.tokens = tokens
        self.bptt = int(bptt)

    def __len__(self) -> int:
        # 每个样本提供 bptt 长度的输入，预测下一个 token
        return max(0, len(self.tokens) - self.bptt)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x = torch.tensor(self.tokens[idx: idx + self.bptt], dtype=torch.long)
        y = torch.tensor(self.tokens[idx + 1: idx + self.bptt + 1], dtype=torch.long)
        return x, y


def _load_ptb_tokens(cfg: Dict) -> Tuple[List[int], List[int], List[int], int]:
    """
    从 `dataset/path` 读取 `train.txt/valid.txt/test.txt`，用空格分词构造词表，返回数值化后的 token 序列。
    若文件不存在，则抛出异常提示用户准备 PTB 数据集。
    """
    base = Path(cfg["dataset"].get("path", "dataset/PTB")).expanduser()
    train_txt = base / "train.txt"
    valid_txt = base / "valid.txt"
    test_txt = base / "test.txt"
    if not train_txt.exists() or not valid_txt.exists() or not test_txt.exists():
        raise FileNotFoundError(f"PTB 数据文件缺失，请在 {base} 下提供 train.txt/valid.txt/test.txt")

    def read_tokens(p: Path) -> List[str]:
        return (p.read_text(encoding="utf-8").strip().split())

    train_words = read_tokens(train_txt)
    valid_words = read_tokens(valid_txt)
    test_words = read_tokens(test_txt)

    # 构建词表（按训练集词频排序）
    from collections import Counter
    cnt = Counter(train_words)
    vocab = {w: i for i, (w, _) in enumerate(cnt.most_common())}

    def to_ids(words: List[str]) -> List[int]:
        return [vocab.get(w, 0) for w in words]  # 未登录词映射到 0

    train_ids = to_ids(train_words)
    valid_ids = to_ids(valid_words)
    test_ids = to_ids(test_words)
    return train_ids, valid_ids, test_ids, max(vocab.values()) + 1


def train(cfg: Dict) -> None:
    device = get_device()
    bptt = int(cfg["dataset"].get("bptt", 70))
    
    # 初始化检查点和日志目录
    checkpoint_dir = Path(cfg["output_dir"]) / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_dir = Path(cfg["output_dir"]) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    
    # 初始化训练状态
    best_val_ppl = float('inf')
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
        best_val_ppl = float('inf')
        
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
                    best_val_ppl = float('inf')
                    print("Finetune mode: loaded weights only; starting from epoch 0")
                else:
                    # resume：尽可能加载所有状态
                    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
                        start_epoch = checkpoint.get("epoch", -1) + 1
                        best_val_ppl = checkpoint.get("best_val_ppl", float('inf'))
                        print(f"Successfully resumed from epoch {checkpoint.get('epoch', -1)}, best_val_ppl: {best_val_ppl:.2f}")
                    else:
                        # 仅权重可用，退化为 finetune
                        start_epoch = 0
                        best_val_ppl = float('inf')
                        print("Provided checkpoint is weights-only; falling back to finetune from epoch 0")
            except Exception as e:
                print(f"Error loading checkpoint: {e}")
                print("Starting training from scratch...")
                start_epoch = 0
                best_val_ppl = float('inf')
        else:
            print("No checkpoint found. Starting training from scratch...")
            start_epoch = 0
            best_val_ppl = float('inf')

    # 加载 PTB token 序列
    train_ids, valid_ids, test_ids, vocab_size = _load_ptb_tokens(cfg)

    # DataLoader（batch_first=True 的 LSTM，需将样本堆叠为 [B, T]）
    def make_loader(ids: List[int], shuffle: bool) -> DataLoader:
        ds = _PTBDataset(ids, bptt=bptt)
        return DataLoader(ds, batch_size=int(cfg["train"].get("batch_size", 64)), shuffle=shuffle, num_workers=int(cfg["train"].get("num_workers", 0)))

    dl_train = make_loader(train_ids, shuffle=True)
    dl_valid = make_loader(valid_ids, shuffle=False)
    dl_test = make_loader(test_ids, shuffle=False)

    # 模型与优化器
    model = build_model(vocab_size, cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["train"]["optimizer"]["lr"]), weight_decay=float(cfg["train"]["optimizer"].get("weight_decay", 0.0)))
    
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
    amp_enabled = bool(cfg["train"].get("amp", True)) and (device.type == "cuda")
    scaler = GradScaler(device.type, enabled=amp_enabled)

    def evaluate(dloader: DataLoader) -> Tuple[float, float]:
        model.eval()
        total_loss = 0.0
        total_tokens = 0
        with torch.no_grad():
            for xb, yb in dloader:
                xb = xb.to(device)
                yb = yb.to(device)
                with autocast(device.type, enabled=scaler.is_enabled()):
                    logits = model(xb)
                    loss = F.cross_entropy(logits.view(-1, vocab_size), yb.view(-1), reduction="sum")
                total_loss += loss.item()
                total_tokens += yb.numel()
        avg_loss = total_loss / max(1, total_tokens)
        return avg_loss, perplexity(torch.tensor(avg_loss))

    # 训练循环
    steps_per_epoch = len(dl_train)
    interval = int(cfg["lnn"].get("surgery_interval_steps", 999999)) if "lnn" in cfg else 999999
    surgery_warmup_epochs = int(cfg["lnn"].get("surgery_warmup_epochs", 5)) if "lnn" in cfg else 5
    
    for epoch in range(start_epoch, int(cfg["train"]["epochs"])):
        model.train()
        for it, (xb, yb) in enumerate(dl_train):
            xb = xb.to(device)
            yb = yb.to(device)
            
            with step_timer() as stats, autocast(device.type, enabled=scaler.is_enabled()):
                logits = model(xb)
                loss = F.cross_entropy(logits.view(-1, vocab_size), yb.view(-1))
            
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            
            # 更新生命值
            if len(model) > 1 and isinstance(model[1], LifeSequential):
                model[1].step_life()
            
            # 生命神经网络手术机制
            global_step = epoch * steps_per_epoch + it + 1
            if (epoch + 1) > surgery_warmup_epochs and (global_step % interval == 0):
                if len(model) > 1 and isinstance(model[1], LifeSequential):
                    # 导入适配器中的surgery_step函数
                    from life_NN.utils.surgery.surgery_adapter import surgery_step
                    
                    # 执行生命循环：死亡与再生的平衡
                    new_opt = surgery_step(
                        net=model[1], 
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
            
            # 记录训练日志
            if global_step % log_interval_steps == 0:
                log_entry = {
                    "epoch": epoch,
                    "global_step": global_step,
                    "loss": loss.item(),
                    "val_ppl": -1.0,  # 占位符，在epoch结束时更新
                    "metrics": {
                        "step_time_ms": stats.ms,
                        "throughput_per_s": (xb.size(0) / (stats.ms / 1000.0 + 1e-12)),
                        "max_cuda_mem_bytes": int(stats.max_cuda_mem),
                    },
                    "lnn_stats": {},  # 收集LNN统计信息
                }
                # 收集LNN特定统计信息
                if len(model) > 1 and isinstance(model[1], LifeSequential):
                    lnn_stats = {}
                    for idx, layer in enumerate(model[1].layers):
                        if isinstance(layer, LifeLinear):
                            lnn_stats[f"lm_head_out_features"] = layer.out_features
                            lnn_stats[f"lm_head_life_mean"] = layer.life.mean().item()
                            lnn_stats[f"lm_head_life_std"] = layer.life.std().item()
                    log_entry["lnn_stats"] = lnn_stats
                log_data.append(log_entry)

        # 学习率调度
        if sched is not None:
            sched.step()

        # 验证评估
        val_loss, val_ppl = evaluate(dl_valid)
        print(f"epoch={epoch+1} val_loss={val_loss:.4f} val_ppl={val_ppl:.2f}")
        
        # 更新当前epoch的所有日志条目的验证困惑度
        for entry in log_data:
            if entry["epoch"] == epoch:
                entry["val_ppl"] = val_ppl
        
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
                "val_ppl": val_ppl,
                "best_val_ppl": best_val_ppl,
            }, checkpoint_path)
            
            # 更新latest.pth链接
            (checkpoint_dir / "latest.pth").unlink(missing_ok=True)
            try:
                os.link(checkpoint_path, checkpoint_dir / "latest.pth")
            except Exception:
                import shutil
                shutil.copy2(checkpoint_path, checkpoint_dir / "latest.pth")

        # 保存最佳模型
        if val_ppl < best_val_ppl:
            best_val_ppl = val_ppl
            best_model_path = checkpoint_dir / "best_model.pth"
            torch.save(model.state_dict(), best_model_path)
            print(f"New best model saved with val_ppl: {best_val_ppl:.2f}")

    # 最终测试评估
    test_loss, test_ppl = evaluate(dl_test)
    print(f"TEST loss={test_loss:.4f} ppl={test_ppl:.2f}")
