"""
Penn Treebank（PTB）语言模型在生命神经网络（LNN）上的训练器实现。

说明：
- 使用 `LstmSmall` 作为主干，`LMHead` 作为词汇投影头。
- 接入简单的 PTB 文本读取与分词（基于空格切分），构造词表并数值化。
- 使用标准 BPTT（截断反向传播）训练循环，评估困惑度（PPL）。
- 支持完整的检查点保存、恢复和训练日志记录功能。
- 集成增强数据收集器，支持训练中断时自动保存数据。
"""
from __future__ import annotations

from typing import Dict, List, Tuple
import time
import os
import json
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR, _LRScheduler
from pathlib import Path
import math

from life_NN.models.backbones import LstmSmall
from life_NN.models.layers import LifeLinear, LifeSequential
from life_NN.utils.device_utils import get_device
from life_NN.utils.metrics_utils import perplexity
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



class LMHead(nn.Module):
    def __init__(self, hidden: int, vocab_size: int, use_life_linear: bool = True, life_config: dict = None) -> None:
        super().__init__()
        if use_life_linear:
            # 使用LifeLinear实现生命神经网络机制，从配置文件获取生命参数
            if life_config is None:
                life_config = {}
            self.proj = LifeLinear(
                hidden, 
                vocab_size, 
                life_decay=life_config.get('life_decay', 1.0e-3),
                death_threshold=life_config.get('death_threshold', 0.085),
                kill_fraction_max=life_config.get('kill_fraction_max', 0.10),
                ema_alpha=life_config.get('ema_alpha', 0.88)
            )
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
    
    # 获取生命配置参数，优先使用head配置，备用使用全局LNN配置
    head_life_config = cfg.get("model", {}).get("head", {}).get("life_config", {})
    lnn_config = cfg.get("lnn", {})
    
    # 合并配置，head配置优先
    final_life_config = {
        'life_decay': head_life_config.get('life_decay', lnn_config.get('life_decay', 1.0e-3)),
        'death_threshold': head_life_config.get('death_threshold', lnn_config.get('death_threshold', 0.085)),
        'kill_fraction_max': head_life_config.get('kill_fraction_max', lnn_config.get('kill_fraction_max', 0.10)),
        'ema_alpha': head_life_config.get('ema_alpha', lnn_config.get('ema_alpha', 0.88))
    }
    
    head = LMHead(core.hidden, vocab_size, use_life_linear=use_life_head, life_config=final_life_config)
    
    if use_life_head:
        # 使用LifeSequential包装以支持生命机制
        model = nn.Sequential(core, LifeSequential([head]))
        print("使用生命神经网络头部 (LifeLinear)")
        print(f"头部生命参数: decay={final_life_config['life_decay']}, threshold={final_life_config['death_threshold']}, kill_max={final_life_config['kill_fraction_max']}")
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
    
    # 初始化增强数据收集器
    data_collector = None
    if DATA_COLLECTION_AVAILABLE:
        try:
            data_collector = EnhancedTrainingDataCollector("ptb", auto_save_interval=3)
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
    best_val_ppl = float('inf')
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
    
    # 初始化敏感性分析器（如果启用准确率指导功能）
    sensitivity_analyzer = None
    if cfg.get("accuracy_guidance", {}).get("enabled", False):
        print("⚠️ 注意：PTB语言模型任务不支持准确率敏感性分析，该功能已被禁用")
        print("💡 提示：敏感性分析器专为分类任务设计，不适用于语言建模任务")
        # 不初始化敏感性分析器，保持为None
    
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

    def evaluate(dloader: DataLoader) -> Tuple[float, float]:
        model.eval()
        total_loss = 0.0
        total_tokens = 0
        with torch.no_grad():
            for xb, yb in dloader:
                xb = xb.to(device)
                yb = yb.to(device)
                with autocast(device_type, enabled=scaler.is_enabled()):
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
    
    # Track input shape changes for debugging
    _prev_xb_shape = None
    
    # 增加训练指标收集变量
    train_loss_epoch = 0.0
    train_samples_count = 0
    
    for epoch in range(start_epoch, int(cfg["train"]["epochs"])):
        model.train()
        
        # 重置训练指标
        train_loss_epoch = 0.0
        train_samples_count = 0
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
                loss = F.cross_entropy(logits.view(-1, vocab_size), yb.view(-1))
            
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            
            # 收集训练指标
            train_loss_epoch += loss.item()
            train_samples_count += xb.size(0)
            
            # 更新生命值
            if len(model) > 1 and isinstance(model[1], LifeSequential):
                model[1].step_life()
            
            # 生命神经网络监控和动态调整
            global_step = epoch * steps_per_epoch + it + 1
            
            # 初始化神经元活动跟踪器（如果还没有初始化）
            if (epoch + 1) > surgery_warmup_epochs and len(model) > 1 and isinstance(model[1], LifeSequential):
                if not hasattr(train, '_neuron_tracker'):
                    from life_NN.utils.neuron_activity_tracker import NeuronActivityTracker
                    
                    # 从配置获取报告间隔
                    report_interval = cfg.get("lnn", {}).get("neuron_report_interval", 800)  # PTB使用更长间隔
                    train._neuron_tracker = NeuronActivityTracker(report_interval_steps=report_interval)
                    train._neuron_tracker.initialize_tracking(model[1], global_step)
                
                # 更新神经元活动跟踪
                if hasattr(train, '_neuron_tracker'):
                    train._neuron_tracker.update_and_check_report(model[1], global_step)
            
            # 每步都进行层级监控和潜在的结构调整
            if (epoch + 1) > surgery_warmup_epochs and len(model) > 1 and isinstance(model[1], LifeSequential):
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
                        
                        print(f"✨ {layer_config['strategy_type']}层级调整系统已启用 (模式: {layer_config['safety_mode']})")
                    else:
                        train._layer_coordinator = None
                        train._safety_manager = None
                        train._strategy_type = None
                
                # 执行层级动态变化协调
                if hasattr(train, '_layer_coordinator') and train._layer_coordinator is not None:
                    # 计算验证损失（简化为训练损失）
                    val_loss = loss.item()
                    
                    # 收集训练指标
                    training_metrics = {
                        'perplexity': perplexity(loss).item(),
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
                        print(f"\n🔄 Step {global_step}: 语言模型层级结构发生变化")
                        for action in coord_result.get('actions_taken', []):
                            print(f"    ✨ {action}")
                        
                        # 显示网络状态摘要
                        try:
                            network_summary = train._layer_coordinator.get_network_summary()
                            if network_summary:
                                print(f"    📊 网络状态: 深度={network_summary.get('depth', 'N/A')}, "
                                      f"生命层={network_summary.get('life_layers', 'N/A')}, "
                                      f"总神经元={network_summary.get('total_neurons', 'N/A')}")
                                print(f"    📝 当前困惑度: {perplexity(loss):.2f}")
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
            
            # 执行敏感性分析（如果启用且到达分析间隔）
            sensitivity_analysis_interval = cfg.get("accuracy_guidance", {}).get("sensitivity_analysis", {}).get("analysis_interval", 2000)
            if sensitivity_analyzer and global_step > 0 and global_step % sensitivity_analysis_interval == 0:
                try:
                    print(f"🔍 执行敏感性分析 (步骤 {global_step})...")
                    analysis_result = sensitivity_analyzer.analyze_network_sensitivity(
                        val_loader=dl_valid,
                        global_step=global_step,
                        save_report=True,
                        max_samples=5  # 限制分析样本数量
                    )
                    
                    # 简洁的敏感性分析报告
                    if hasattr(analysis_result, 'network_stats'):
                        network_stats = analysis_result.network_stats
                        alive_ratio = network_stats.get('alive_neuron_ratio', 0) * 100
                        mean_sensitivity = network_stats.get('sensitivity_stats', {}).get('mean', 0)
                        baseline_perplexity = analysis_result.baseline_accuracy
                        print(f"✅ 敏感性分析完成 - 存活率: {alive_ratio:.1f}%, 平均敏感性: {mean_sensitivity:.3f}, 基准困惑度: {baseline_perplexity:.4f}")
                        
                        # 只显示第一条关键建议
                        if hasattr(analysis_result, 'recommendations') and analysis_result.recommendations:
                            print(f"   💡 {analysis_result.recommendations[0]}")
                    else:
                        print(f"✅ 敏感性分析完成 - 基准困惑度: {analysis_result.baseline_accuracy:.4f}")
                except Exception as e:
                    print(f"⚠️ 敏感性分析失败: {e}")
            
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
                    "layer_dynamics": {},  # 新增：层级动态变化统计
                }
                # 收集LNN特定统计信息
                if len(model) > 1 and isinstance(model[1], LifeSequential):
                    lnn_stats = {}
                    for idx, layer in enumerate(model[1].layers):
                        if isinstance(layer, LifeLinear):
                            lnn_stats[f"lm_head_out_features"] = int(layer.out_features)
                            # 确保转换为Python标量值
                            life_mean = layer.life.mean()
                            life_std = layer.life.std()
                            lnn_stats[f"lm_head_life_mean"] = float(life_mean.item() if life_mean.numel() == 1 else life_mean.mean().item())
                            lnn_stats[f"lm_head_life_std"] = float(life_std.item() if life_std.numel() == 1 else life_std.mean().item())
                    log_entry["lnn_stats"] = lnn_stats
                
                # 收集层级动态变化统计（复用CIFAR100的逻辑）
                layer_dynamics_stats = {}
                
                # 如果启用了层级动态变化，收集相关统计
                if hasattr(train, '_layer_coordinator') and train._layer_coordinator is not None:
                    coordinator_status = train._layer_coordinator.get_status_report()
                    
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
                
                log_entry["layer_dynamics"] = layer_dynamics_stats
                log_data.append(log_entry)

        # 学习率调度
        if sched is not None:
            sched.step()

        # 验证评估
        val_loss, val_ppl = evaluate(dl_valid)
        print(f"epoch={epoch+1} val_loss={val_loss:.4f} val_ppl={val_ppl:.2f}")
        
        # 收集epoch数据
        if data_collector:
            try:
                # 计算平均训练指标
                avg_train_loss = train_loss_epoch / len(dl_train) if len(dl_train) > 0 else 0.0
                
                epoch_metrics = {
                    "train_accuracy": 0.0,  # PTB语言模型不使用准确率指标
                    "train_loss": avg_train_loss,  # 平均训练损失
                    "val_accuracy": 0.0,  # PTB语言模型不使用准确率指标
                    "val_loss": val_loss,
                    "val_ppl": val_ppl,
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
                    "vocab_size": vocab_size
                }
                
                data_collector.collect_epoch_data(epoch + 1, epoch_metrics, network_info)
            except Exception as e:
                print(f"⚠️ Epoch数据收集失败: {e}")
        
        # 更新当前epoch的所有日志条目的验证困惑度
        for entry in log_data:
            if entry["epoch"] == epoch:
                entry["val_ppl"] = val_ppl
        
        # 保存日志 - 使用自定义序列化器处理张量
        def convert_tensors_to_python(obj):
            """递归转换张量为Python原生类型"""
            if isinstance(obj, torch.Tensor):
                if obj.numel() == 1:
                    return float(obj.item())
                else:
                    return obj.tolist()
            elif isinstance(obj, dict):
                return {k: convert_tensors_to_python(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_tensors_to_python(item) for item in obj]
            elif isinstance(obj, (int, float, str, bool, type(None))):
                return obj
            else:
                # 对于其他类型，尝试转换为字符串
                return str(obj)
        
        # 转换日志数据
        serializable_log_data = convert_tensors_to_python(log_data)
        
        with open(log_path, "w", encoding="utf-8") as f:
            json.dump(serializable_log_data, f, indent=4)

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
    
    # 保存收集的数据
    if data_collector:
        try:
            session_path = data_collector.save_training_session(completed=True)
            print(f"📊 PTB训练数据已保存到: {session_path}")
        except Exception as e:
            print(f"⚠️ 数据保存失败: {e}")
