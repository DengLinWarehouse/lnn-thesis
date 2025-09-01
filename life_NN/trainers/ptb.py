"""
Penn Treebank（PTB）语言模型在生命神经网络（LNN）上的训练器实现。

说明：
- 使用 `LstmSmall` 作为主干，`LMHead` 作为词汇投影头。
- 接入简单的 PTB 文本读取与分词（基于空格切分），构造词表并数值化。
- 使用标准 BPTT（截断反向传播）训练循环，评估困惑度（PPL）。
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import math

from life_NN.models.backbones import LstmSmall
from life_NN.models.life_layers import LifeLinear
from common.config import get_device
from common.metrics import perplexity



class LMHead(nn.Module):
    def __init__(self, hidden: int, vocab_size: int) -> None:
        super().__init__()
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
    # 中间可插入 LifeLinear 以示例（此处使用线性映射保持简洁）
    head = LMHead(core.hidden, vocab_size)
    model = nn.Sequential(core, head)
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
    
    # 设置日志目录并备份现有日志（如果是从头训练）
    log_dir = Path(cfg["output_dir"]) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    
    training_mode = cfg.get("training_mode", "resume_training")
    if training_mode == "train_from_scratch":
        print("=== TRAINING FROM SCRATCH MODE ===")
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

    for epoch in range(int(cfg["train"]["epochs"])):
        model.train()
        for xb, yb in dl_train:
            xb = xb.to(device)
            yb = yb.to(device)
            with autocast(device.type, enabled=scaler.is_enabled()):
                logits = model(xb)
                loss = F.cross_entropy(logits.view(-1, vocab_size), yb.view(-1))
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)

        val_loss, val_ppl = evaluate(dl_valid)
        print(f"epoch={epoch+1} val_loss={val_loss:.4f} val_ppl={val_ppl:.2f}")

    test_loss, test_ppl = evaluate(dl_test)
    print(f"TEST loss={test_loss:.4f} ppl={test_ppl:.2f}")


