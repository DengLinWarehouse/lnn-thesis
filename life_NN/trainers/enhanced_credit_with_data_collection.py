"""
增强版Credit训练器 - 集成数据收集器

基于原有credit.py训练器，集成数据分析系统的数据收集功能。
专门针对信用卡欺诈检测任务的特点进行优化。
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
from torch.optim.lr_scheduler import StepLR
import json
import pandas as pd
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc

# 导入原有模块
from life_NN.utils.device_utils import get_device
from life_NN.utils.metrics_utils import binary_classification_metrics
from life_NN.models.layers import LifeSequential, LifeLinear
from life_NN.models.layers.accuracy_guided_life_linear import AccuracyGuidedLifeLinear
from life_NN.utils.surgery import surgery_step

# 导入数据收集器
sys.path.append(str(Path(__file__).parent.parent.parent))
from data_analysis.tools.data_collector import TrainingDataCollector


class EnhancedCreditTrainerWithDataCollection:
    """增强版Credit训练器 - 集成数据收集功能"""
    
    def __init__(self, cfg: Dict):
        self.cfg = cfg
        self.device = get_device()
        
        # 初始化数据收集器
        self.data_collector = TrainingDataCollector("credit")
        self._collect_initial_config()
        
        # 训练状态
        self.current_epoch = 0
        self.current_step = 0
        self.best_val_auc = 0.0
        
        print(f"✅ 初始化增强版Credit训练器（集成数据收集）")
        print(f"📊 数据收集器会话ID: {self.data_collector.session_id}")
    
    def _collect_initial_config(self):
        """收集初始配置信息"""
        config_data = {
            # 基础训练参数
            "learning_rate": self.cfg.get("training", {}).get("lr", 0.001),
            "batch_size": self.cfg.get("training", {}).get("batch_size", 256),
            "epochs": self.cfg.get("training", {}).get("epochs", 50),
            "optimizer": self.cfg.get("training", {}).get("optimizer", "Adam"),
            "scheduler": "StepLR",
            
            # LNN核心参数
            "life_threshold": self.cfg.get("lnn", {}).get("life_threshold", 0.05),
            "death_threshold": self.cfg.get("lnn", {}).get("life_threshold", 0.05),
            "life_decay": self.cfg.get("lnn", {}).get("life_decay", 5e-4),
            "surgery_interval": self.cfg.get("lnn", {}).get("surgery_interval", 200),
            "kill_fraction_max": self.cfg.get("lnn", {}).get("kill_fraction_max", 0.2),
            
            # 网络架构参数
            "initial_layers": self.cfg.get("model", {}).get("layers", [30, 64, 32, 16, 1]),
            "activation_function": "ReLU",
            "dropout_rate": self.cfg.get("model", {}).get("dropout", 0.1),
            
            # 任务特定参数
            "task_name": "credit",
            "task_type": "binary_classification",
            "num_classes": 2,
            "dataset_features": 30,  # Credit数据集特征数
            "class_imbalance": True,  # 信用卡欺诈数据不平衡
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
            if isinstance(module, (nn.Linear, LifeLinear, AccuracyGuidedLifeLinear)):
                depth += 1
        return depth
    
    def _collect_epoch_data(self, epoch: int, train_metrics: Dict[str, float], 
                           val_metrics: Dict[str, float], model: nn.Module, 
                           optimizer, epoch_time: float):
        """收集每个epoch的训练数据"""
        
        # 计算内存使用
        if torch.cuda.is_available():
            memory_mb = torch.cuda.memory_allocated() / (1024 ** 2)
        else:
            memory_mb = 0.0
        
        # 收集基础指标（针对二分类任务）
        metrics = {
            "train_accuracy": train_metrics.get("accuracy", 0.0),
            "train_loss": train_metrics.get("loss", 0.0),
            "train_auc": train_metrics.get("auc", 0.0),
            "train_precision": train_metrics.get("precision", 0.0),
            "train_recall": train_metrics.get("recall", 0.0),
            "val_accuracy": val_metrics.get("accuracy", 0.0),
            "val_loss": val_metrics.get("loss", 0.0),
            "val_auc": val_metrics.get("auc", 0.0),
            "val_precision": val_metrics.get("precision", 0.0),
            "val_recall": val_metrics.get("recall", 0.0),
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
    
    def _collect_surgery_data(self, step: int, model: nn.Module, 
                             auc_before: float, auc_after: float):
        """收集手术操作数据"""
        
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
        
        surgery_info = {
            "dead_neurons_removed": dead_neurons,
            "new_neurons_added": new_neurons,
            "optimizer_state_migrated": True,
            "accuracy_before": auc_before,  # 对于信用卡任务，使用AUC作为主要指标
            "accuracy_after": auc_after,
            "layers_modified": modified_layers
        }
        
        self.data_collector.collect_surgery_data(step, surgery_info)
    
    def _load_credit_data(self):
        """加载信用卡欺诈检测数据"""
        data_path = Path("dataset/creditcardfraud/creditcardfraud.csv")
        
        if not data_path.exists():
            raise FileNotFoundError(f"数据文件不存在: {data_path}")
        
        # 加载数据
        df = pd.read_csv(data_path)
        
        # 分离特征和标签
        X = df.drop('Class', axis=1).values
        y = df['Class'].values
        
        # 标准化特征
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        X = scaler.fit_transform(X)
        
        # 划分训练集和验证集
        from sklearn.model_selection import train_test_split
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # 转换为PyTorch张量
        X_train = torch.FloatTensor(X_train)
        X_val = torch.FloatTensor(X_val)
        y_train = torch.FloatTensor(y_train)
        y_val = torch.FloatTensor(y_val)
        
        # 创建数据加载器
        from torch.utils.data import TensorDataset, DataLoader
        
        train_dataset = TensorDataset(X_train, y_train)
        val_dataset = TensorDataset(X_val, y_val)
        
        train_loader = DataLoader(
            train_dataset, 
            batch_size=self.cfg["training"]["batch_size"], 
            shuffle=True
        )
        val_loader = DataLoader(
            val_dataset, 
            batch_size=self.cfg["training"]["batch_size"], 
            shuffle=False
        )
        
        return train_loader, val_loader, X.shape[1]
    
    def _build_model(self, input_features: int) -> nn.Module:
        """构建LNN模型"""
        layers = self.cfg.get("model", {}).get("layers", [input_features, 64, 32, 16, 1])
        
        # 确保第一层输入维度正确
        layers[0] = input_features
        
        lnn_cfg = self.cfg.get("lnn", {})
        life_decay = float(lnn_cfg.get("life_decay", 5e-4))
        life_threshold = float(lnn_cfg.get("life_threshold", 0.05))
        kill_fraction_max = float(lnn_cfg.get("kill_fraction_max", 0.2))
        
        use_accuracy_guided = self.cfg.get("accuracy_guided", {}).get("enabled", False)
        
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
                # 添加dropout（除了最后一层）
                dropout_rate = self.cfg.get("model", {}).get("dropout", 0.1)
                if dropout_rate > 0:
                    modules.append(nn.Dropout(dropout_rate))
        
        return LifeSequential(*modules).to(self.device)
    
    def _compute_binary_metrics(self, outputs: torch.Tensor, targets: torch.Tensor) -> Dict[str, float]:
        """计算二分类指标"""
        # 转换为概率
        probs = torch.sigmoid(outputs).detach().cpu().numpy()
        targets_np = targets.detach().cpu().numpy()
        
        # 计算预测标签
        preds = (probs > 0.5).astype(int)
        
        # 计算指标
        accuracy = (preds == targets_np).mean()
        
        try:
            auc = roc_auc_score(targets_np, probs)
        except:
            auc = 0.5
        
        # 计算精确率和召回率
        from sklearn.metrics import precision_score, recall_score
        try:
            precision = precision_score(targets_np, preds, zero_division=0)
            recall = recall_score(targets_np, preds, zero_division=0)
        except:
            precision = recall = 0.0
        
        return {
            "accuracy": accuracy * 100,
            "auc": auc,
            "precision": precision,
            "recall": recall
        }
    
    def train(self):
        """执行训练（集成数据收集）"""
        print("🚀 开始Credit训练（集成数据收集）...")
        
        # 加载数据
        train_loader, val_loader, input_features = self._load_credit_data()
        print(f"📊 数据加载完成: 特征维度={input_features}, 训练样本={len(train_loader.dataset)}")
        
        # 构建模型
        model = self._build_model(input_features)
        
        # 构建优化器和调度器
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=self.cfg["training"]["lr"],
            weight_decay=self.cfg["training"].get("weight_decay", 1e-5)
        )
        
        scheduler = StepLR(
            optimizer,
            step_size=self.cfg["training"].get("lr_step", 10),
            gamma=self.cfg["training"].get("lr_gamma", 0.5)
        )
        
        # 使用BCEWithLogitsLoss处理类别不平衡
        pos_weight = torch.tensor([10.0]).to(self.device)  # 调整正样本权重
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        
        # 训练循环
        for epoch in range(self.cfg["training"]["epochs"]):
            epoch_start_time = time.time()
            self.current_epoch = epoch
            
            # 训练阶段
            model.train()
            train_loss = 0.0
            train_outputs = []
            train_targets = []
            
            for batch_idx, (data, target) in enumerate(train_loader):
                data, target = data.to(self.device), target.to(self.device)
                target = target.unsqueeze(1)  # 调整维度为 [batch_size, 1]
                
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
                train_outputs.append(output.detach())
                train_targets.append(target.detach())
                
                self.current_step += 1
                
                # 定期手术
                surgery_interval = self.cfg.get("lnn", {}).get("surgery_interval", 200)
                if self.current_step % surgery_interval == 0:
                    # 记录手术前AUC
                    auc_before = self._quick_validation_auc(model, val_loader)
                    
                    # 执行手术
                    surgery_step(model, optimizer)
                    
                    # 记录手术后AUC
                    auc_after = self._quick_validation_auc(model, val_loader)
                    
                    # 收集手术数据
                    self._collect_surgery_data(self.current_step, model, auc_before, auc_after)
            
            # 计算训练指标
            train_outputs_cat = torch.cat(train_outputs, dim=0)
            train_targets_cat = torch.cat(train_targets, dim=0)
            train_metrics = self._compute_binary_metrics(train_outputs_cat, train_targets_cat)
            train_metrics["loss"] = train_loss / len(train_loader)
            
            # 验证阶段
            model.eval()
            val_loss = 0.0
            val_outputs = []
            val_targets = []
            
            with torch.no_grad():
                for data, target in val_loader:
                    data, target = data.to(self.device), target.to(self.device)
                    target = target.unsqueeze(1)
                    
                    output = model(data)
                    loss = criterion(output, target)
                    
                    val_loss += loss.item()
                    val_outputs.append(output)
                    val_targets.append(target)
            
            # 计算验证指标
            val_outputs_cat = torch.cat(val_outputs, dim=0)
            val_targets_cat = torch.cat(val_targets, dim=0)
            val_metrics = self._compute_binary_metrics(val_outputs_cat, val_targets_cat)
            val_metrics["loss"] = val_loss / len(val_loader)
            
            # 收集epoch数据
            epoch_time = time.time() - epoch_start_time
            self._collect_epoch_data(epoch, train_metrics, val_metrics, model, optimizer, epoch_time)
            
            # 更新学习率
            scheduler.step()
            
            # 打印进度
            print(f"Epoch {epoch+1}/{self.cfg['training']['epochs']}: "
                  f"Train AUC: {train_metrics['auc']:.4f}, Val AUC: {val_metrics['auc']:.4f}, "
                  f"Val Acc: {val_metrics['accuracy']:.2f}%, Time: {epoch_time:.1f}s")
            
            # 更新最佳验证AUC
            if val_metrics['auc'] > self.best_val_auc:
                self.best_val_auc = val_metrics['auc']
        
        # 训练完成，保存数据
        session_path = self.data_collector.save_training_session()
        print(f"✅ 训练完成！数据已保存到: {session_path}")
        print(f"📊 最佳验证AUC: {self.best_val_auc:.4f}")
        
        return {
            "best_val_auc": self.best_val_auc,
            "session_path": session_path,
            "total_epochs": self.cfg["training"]["epochs"],
            "total_steps": self.current_step
        }
    
    def _quick_validation_auc(self, model: nn.Module, val_loader) -> float:
        """快速验证AUC（用于手术前后对比）"""
        model.eval()
        outputs = []
        targets = []
        
        max_batches = 5
        with torch.no_grad():
            for batch_idx, (data, target) in enumerate(val_loader):
                if batch_idx >= max_batches:
                    break
                
                data, target = data.to(self.device), target.to(self.device)
                output = model(data)
                
                outputs.append(torch.sigmoid(output).cpu())
                targets.append(target.cpu())
        
        if outputs:
            outputs_cat = torch.cat(outputs, dim=0).numpy()
            targets_cat = torch.cat(targets, dim=0).numpy()
            
            try:
                return roc_auc_score(targets_cat, outputs_cat)
            except:
                return 0.5
        
        return 0.5


def train_credit_with_data_collection(cfg: Dict) -> Dict[str, Any]:
    """训练Credit（集成数据收集）的入口函数"""
    trainer = EnhancedCreditTrainerWithDataCollection(cfg)
    return trainer.train()


if __name__ == "__main__":
    # 测试配置
    test_cfg = {
        "training": {
            "lr": 0.001,
            "batch_size": 256,
            "epochs": 3,  # 测试用少量epoch
            "weight_decay": 1e-5,
            "lr_step": 5,
            "lr_gamma": 0.5
        },
        "model": {
            "layers": [30, 64, 32, 16, 1],
            "dropout": 0.1
        },
        "lnn": {
            "life_threshold": 0.05,
            "life_decay": 5e-4,
            "kill_fraction_max": 0.2,
            "surgery_interval": 100
        },
        "accuracy_guided": {
            "enabled": False
        }
    }
    
    print("🧪 测试增强版Credit训练器...")
    try:
        result = train_credit_with_data_collection(test_cfg)
        print(f"🎉 测试完成: {result}")
    except Exception as e:
        print(f"❌ 测试失败: {e}")
