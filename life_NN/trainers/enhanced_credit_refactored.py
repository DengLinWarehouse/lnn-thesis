"""
重构版Credit增强训练器

基于BaseEnhancedTrainer基类，专注于信用卡欺诈检测任务特定的实现。
针对表格数据和二分类任务进行了优化。

作者: DengLinWarehouse
版本: v2.0 - 重构版
日期: 2025年9月19日
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import StepLR, _LRScheduler
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc, f1_score

from .base_enhanced_trainer import BaseEnhancedTrainer
from life_NN.models.backbones import TabMLPBackbone
from life_NN.models.layers import LifeSequential, LifeLinear
from life_NN.models.layers.accuracy_guided_life_linear import AccuracyGuidedLifeLinear


class LifeMLP(nn.Module):
    """生命MLP分类器（Credit特定）"""
    
    def __init__(self, input_dim: int, hidden_dims: List[int], 
                 use_accuracy_guided: bool = False, life_config: dict = None):
        super().__init__()
        
        life_config = life_config or {}
        life_decay = life_config.get("life_decay", 1e-3)
        death_threshold = life_config.get("death_threshold", 0.1)
        kill_fraction_max = life_config.get("kill_fraction_max", 0.3)
        
        layers = []
        prev_dim = input_dim
        
        for i, hidden_dim in enumerate(hidden_dims[:-1]):
            layer = LifeLinear(
                prev_dim, hidden_dim,
                life_init=1.0,
                life_decay=life_decay,
                death_threshold=death_threshold,
                kill_fraction_max=kill_fraction_max,
                name=f"hidden_{i}"
            )
            layers.append(layer)
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.Dropout(0.2))
            prev_dim = hidden_dim
        
        # 输出层（静态保护或准确率指导）
        if use_accuracy_guided:
            output_layer = AccuracyGuidedLifeLinear(
                prev_dim, hidden_dims[-1],
                life_init=2.0,  # 更高的初始生命值
                life_decay=life_decay * 0.5,  # 更慢的衰减
                death_threshold=death_threshold * 0.5,  # 更低的死亡阈值
                kill_fraction_max=0.05,  # 更保守的杀死比例
                name="output_guided"
            )
        else:
            output_layer = LifeLinear(
                prev_dim, hidden_dims[-1],
                life_init=2.0,
                life_decay=life_decay * 0.5,
                death_threshold=death_threshold * 0.5,
                kill_fraction_max=0.05,
                name="output_static"
            )
        
        layers.append(output_layer)
        self.classifier = LifeSequential(*layers)
    
    def forward(self, x):
        return self.classifier(x)


class EnhancedCreditTrainer(BaseEnhancedTrainer):
    """重构版信用卡欺诈检测增强训练器"""
    
    def __init__(self, cfg: Dict):
        super().__init__(cfg, "credit")
        self.best_metric_name = "val_auc"
        
        # Credit特定配置
        self.input_dim = 30  # 信用卡数据特征维度
        self.num_classes = 1  # 二分类
        
        # 数据预处理
        self.scaler = StandardScaler()
        self.pos_weight = None
        
        print("💳 初始化信用卡欺诈检测训练器")
    
    def _load_credit_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """加载信用卡数据"""
        data_path = "dataset/creditcardfraud/creditcardfraud.csv"
        print(f"📊 加载数据: {data_path}")
        
        try:
            df = pd.read_csv(data_path)
            print(f"  📈 数据形状: {df.shape}")
            
            # 分离特征和标签
            X = df.drop('Class', axis=1).values.astype(np.float32)
            y = df['Class'].values.astype(np.float32)
            
            # 统计类别分布
            fraud_count = (y == 1).sum()
            normal_count = (y == 0).sum()
            print(f"  📊 正常交易: {normal_count:,}")
            print(f"  ⚠️ 欺诈交易: {fraud_count:,}")
            print(f"  📉 欺诈比例: {fraud_count/len(y)*100:.2f}%")
            
            # 计算正样本权重
            self.pos_weight = torch.tensor(normal_count / fraud_count, dtype=torch.float32)
            print(f"  ⚖️ 正样本权重: {self.pos_weight:.2f}")
            
            return X, y
            
        except Exception as e:
            raise RuntimeError(f"数据加载失败: {e}")
    
    def _prepare_data(self) -> Tuple[DataLoader, DataLoader]:
        """准备信用卡数据"""
        X, y = self._load_credit_data()
        
        data_cfg = self.cfg.get("data", {})
        test_size = data_cfg.get("test_size", 0.2)
        batch_size = data_cfg.get("batch_size", 256)
        
        # 分层划分数据集
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=42
        )
        
        # 标准化特征
        X_train = self.scaler.fit_transform(X_train)
        X_val = self.scaler.transform(X_val)
        
        # 转换为PyTorch张量
        X_train = torch.tensor(X_train, dtype=torch.float32)
        y_train = torch.tensor(y_train, dtype=torch.float32)
        X_val = torch.tensor(X_val, dtype=torch.float32)
        y_val = torch.tensor(y_val, dtype=torch.float32)
        
        # 创建数据加载器
        train_dataset = TensorDataset(X_train, y_train)
        val_dataset = TensorDataset(X_val, y_val)
        
        train_loader = DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True, 
            num_workers=0  # Windows环境建议使用0
        )
        val_loader = DataLoader(
            val_dataset, batch_size=batch_size, shuffle=False,
            num_workers=0
        )
        
        print(f"  ✅ 训练集: {len(train_dataset)} 样本")
        print(f"  ✅ 验证集: {len(val_dataset)} 样本")
        
        return train_loader, val_loader
    
    def _build_model(self) -> nn.Module:
        """构建Credit检测模型"""
        model_cfg = self.cfg.get("model", {})
        hidden_dims = model_cfg.get("hidden_dims", [256, 128, 64, 1])
        use_accuracy_guided = self.cfg.get("accuracy_guided", {}).get("enabled", False)
        
        print(f"🏗️ 构建模型: 隐藏层 {hidden_dims}")
        
        model = LifeMLP(
            input_dim=self.input_dim,
            hidden_dims=hidden_dims,
            use_accuracy_guided=use_accuracy_guided,
            life_config=self.cfg.get("lnn", {})
        )
        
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
        use_scheduler = train_cfg.get("use_step_scheduler", True)
        
        if use_scheduler:
            step_size = train_cfg.get("step_size", 30)
            gamma = train_cfg.get("gamma", 0.5)
            scheduler = StepLR(optimizer, step_size=step_size, gamma=gamma)
            print(f"📈 学习率调度: StepLR (step_size={step_size}, gamma={gamma})")
            return scheduler
        
        return None
    
    def _build_criterion(self) -> nn.Module:
        """构建损失函数"""
        criterion = nn.BCEWithLogitsLoss(pos_weight=self.pos_weight.to(self.device))
        print(f"🎯 损失函数: BCEWithLogitsLoss (pos_weight={self.pos_weight:.2f})")
        return criterion
    
    def _compute_binary_metrics(self, outputs: torch.Tensor, targets: torch.Tensor) -> Dict[str, float]:
        """计算二分类指标"""
        # 转换为概率
        probs = torch.sigmoid(outputs.squeeze()).cpu().numpy()
        targets_np = targets.cpu().numpy()
        
        # 计算各种指标
        try:
            roc_auc = roc_auc_score(targets_np, probs)
        except:
            roc_auc = 0.0
        
        try:
            precision, recall, _ = precision_recall_curve(targets_np, probs)
            pr_auc = auc(recall, precision)
        except:
            pr_auc = 0.0
        
        # 使用0.5阈值计算F1分数
        preds = (probs > 0.5).astype(int)
        try:
            f1 = f1_score(targets_np, preds)
        except:
            f1 = 0.0
        
        # 计算召回率和精确率
        true_positives = ((preds == 1) & (targets_np == 1)).sum()
        false_positives = ((preds == 1) & (targets_np == 0)).sum()
        false_negatives = ((preds == 0) & (targets_np == 1)).sum()
        
        precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0.0
        recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0.0
        
        return {
            "val_auc": roc_auc,
            "pr_auc": pr_auc,
            "f1": f1,
            "precision": precision,
            "recall": recall
        }
    
    def _compute_metrics(self, model: nn.Module, data_loader: DataLoader) -> Dict[str, float]:
        """计算Credit评估指标"""
        model.eval()
        all_outputs = []
        all_targets = []
        
        with torch.no_grad():
            for data, target in data_loader:
                data, target = data.to(self.device), target.to(self.device)
                output = model(data)
                
                all_outputs.append(output)
                all_targets.append(target)
        
        # 合并所有输出
        all_outputs = torch.cat(all_outputs, dim=0)
        all_targets = torch.cat(all_targets, dim=0)
        
        return self._compute_binary_metrics(all_outputs, all_targets)
    
    def _compute_metrics_from_tensors(self, outputs: torch.Tensor, 
                                    targets: torch.Tensor) -> Dict[str, float]:
        """从张量计算Credit指标"""
        return self._compute_binary_metrics(outputs, targets)
    
    def _format_epoch_log(self, epoch: int, train_metrics: Dict[str, float], 
                         val_metrics: Dict[str, float], epoch_time: float) -> str:
        """格式化Credit训练日志"""
        log_parts = [
            f"epoch={epoch}",
            f"val_auc={val_metrics.get('val_auc', 0.0):.4f}",
            f"pr_auc={val_metrics.get('pr_auc', 0.0):.4f}",
            f"f1={val_metrics.get('f1', 0.0):.4f}",
            f"recall={val_metrics.get('recall', 0.0):.4f}",
            f"train_loss={train_metrics.get('loss', 0.0):.4f}",
            f"time={epoch_time:.1f}s"
        ]
        return " ".join(log_parts)
    
    def _train_epoch(self, model: nn.Module, train_loader: DataLoader, 
                    optimizer: torch.optim.Optimizer, criterion: nn.Module) -> Dict[str, float]:
        """训练一个epoch（Credit特定）"""
        model.train()
        total_loss = 0.0
        all_outputs = []
        all_targets = []
        
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(self.device), target.to(self.device)
            target = target.unsqueeze(1)  # 调整维度为 [batch_size, 1]
            
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            
            # 执行生命步骤
            self._execute_life_steps(model)
            
            optimizer.step()
            
            # 统计
            total_loss += loss.item()
            all_outputs.append(output.detach())
            all_targets.append(target.detach())
            
            self.current_step += 1
            
            # 定期手术
            if self._should_perform_surgery():
                self._perform_surgery(model, optimizer)
        
        # 计算训练指标
        all_outputs = torch.cat(all_outputs, dim=0)
        all_targets = torch.cat(all_targets, dim=0)
        train_metrics = self._compute_binary_metrics(all_outputs, all_targets)
        train_metrics["loss"] = total_loss / len(train_loader)
        
        return train_metrics


def train(cfg: Dict) -> None:
    """Credit训练入口函数"""
    trainer = EnhancedCreditTrainer(cfg)
    trainer.train()


if __name__ == "__main__":
    # 简单测试
    test_cfg = {
        "model": {"hidden_dims": [128, 64, 1]},
        "training": {"epochs": 5, "learning_rate": 1e-3},
        "data": {"batch_size": 128},
        "lnn": {"surgery_interval": 100}
    }
    train(test_cfg)
