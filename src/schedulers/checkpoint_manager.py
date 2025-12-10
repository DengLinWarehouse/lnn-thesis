"""
Checkpoint 管理器 (Checkpoint Manager)

管理模型 checkpoint 的保存、加载和最优模型选择。

参考文档：《LNN 高级优化策略 v2.4》第 3.3 节
"""

import torch
import os
import json
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import numpy as np


class CheckpointManager:
    """
    Checkpoint 管理器
    
    核心功能：
    1. 周期性保存 checkpoint
    2. 记录多维度指标
    3. 事后选择最优模型
    4. 支持多目标优化
    """
    
    def __init__(
        self,
        save_dir: str,
        checkpoint_interval: int = 5,
        max_checkpoints: int = 20,
        metrics_weights: Optional[Dict[str, float]] = None
    ):
        """
        Args:
            save_dir: checkpoint 保存目录
            checkpoint_interval: 保存间隔（epoch）
            max_checkpoints: 最大保存数量（超过后删除旧的）
            metrics_weights: 多目标优化权重
                例如: {'val_acc': 0.6, 'param_efficiency': 0.2, 'ths': 0.2}
        """
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        self.checkpoint_interval = checkpoint_interval
        self.max_checkpoints = max_checkpoints
        
        # 默认权重：60% 精度，20% 参数效率，20% 拓扑健康度
        self.metrics_weights = metrics_weights or {
            'val_acc': 0.6,
            'param_efficiency': 0.2,
            'ths': 0.2
        }
        
        # 归一化权重
        total_weight = sum(self.metrics_weights.values())
        self.metrics_weights = {
            k: v / total_weight for k, v in self.metrics_weights.items()
        }
        
        # 记录所有 checkpoint
        self.checkpoints: List[Dict] = []
        
        # 元数据文件
        self.metadata_file = self.save_dir / 'checkpoints_metadata.json'
        self._load_metadata()
    
    def _load_metadata(self):
        """加载已有的元数据"""
        if self.metadata_file.exists():
            with open(self.metadata_file, 'r') as f:
                self.checkpoints = json.load(f)
            print(f"[CheckpointManager] Loaded {len(self.checkpoints)} existing checkpoints")
    
    def _save_metadata(self):
        """保存元数据"""
        with open(self.metadata_file, 'w') as f:
            json.dump(self.checkpoints, f, indent=2)
    
    def should_save(self, epoch: int) -> bool:
        """判断是否应该保存 checkpoint"""
        return (epoch % self.checkpoint_interval == 0) or (epoch == 0)
    
    def save(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        metrics: Dict[str, float],
        life_layers: Optional[List[torch.nn.Module]] = None
    ) -> Optional[str]:
        """
        保存 checkpoint 的便捷入口
        """
        if self.should_save(epoch):
            return self.save_checkpoint(epoch, model, optimizer, metrics)
        return None

    def save_checkpoint(
        self,
        epoch: int,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        metrics: Dict[str, float],
        extra_state: Optional[Dict] = None
    ) -> str:
        """
        保存 checkpoint
        
        Args:
            epoch: 当前 epoch
            model: 模型
            optimizer: 优化器
            metrics: 评估指标字典
                必需: 'train_loss', 'val_loss', 'val_acc', 'total_params'
                可选: 'fisher_entropy', 'ths', 等
            extra_state: 额外状态（如 scheduler state）
        
        Returns:
            str: checkpoint 文件路径
        """
        # 生成文件名
        filename = f'checkpoint_epoch_{epoch:04d}.pt'
        filepath = self.save_dir / filename
        
        # 计算参数效率（归一化到 [0, 1]）
        total_params = metrics.get('total_params', 1e6)
        param_efficiency = 1.0 - (total_params / 1e7)  # 假设 10M 参数为上限
        param_efficiency = max(0.0, min(1.0, param_efficiency))
        
        # 保存 checkpoint
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'metrics': metrics,
            'param_efficiency': param_efficiency,
            'extra_state': extra_state or {}
        }
        
        torch.save(checkpoint, filepath)
        
        # 记录元数据
        metadata = {
            'epoch': epoch,
            'filepath': str(filepath),
            'metrics': metrics,
            'param_efficiency': param_efficiency,
            'composite_score': None  # 稍后计算
        }
        
        self.checkpoints.append(metadata)
        self._save_metadata()
        
        # 清理旧的 checkpoint
        self._cleanup_old_checkpoints()
        
        print(f"[CheckpointManager] Saved checkpoint at epoch {epoch}: {filepath}")
        return str(filepath)
    
    def _cleanup_old_checkpoints(self):
        """删除超出数量限制的旧 checkpoint"""
        if len(self.checkpoints) > self.max_checkpoints:
            # 按 epoch 排序
            self.checkpoints.sort(key=lambda x: x['epoch'])
            
            # 删除最旧的
            to_remove = self.checkpoints[:len(self.checkpoints) - self.max_checkpoints]
            
            for ckpt in to_remove:
                filepath = Path(ckpt['filepath'])
                if filepath.exists():
                    filepath.unlink()
                    print(f"[CheckpointManager] Deleted old checkpoint: {filepath.name}")
            
            # 更新列表
            self.checkpoints = self.checkpoints[-self.max_checkpoints:]
            self._save_metadata()
    
    def compute_composite_scores(self):
        """
        计算所有 checkpoint 的综合评分
        
        使用归一化的多目标加权和
        """
        if not self.checkpoints:
            return
        
        # 提取所有指标
        val_accs = [ckpt['metrics'].get('val_acc', 0.0) for ckpt in self.checkpoints]
        param_effs = [ckpt.get('param_efficiency', 0.0) for ckpt in self.checkpoints]
        ths_scores = [ckpt['metrics'].get('ths', 0.5) for ckpt in self.checkpoints]
        
        # 归一化到 [0, 1]
        def normalize(values):
            arr = np.array(values)
            min_val, max_val = arr.min(), arr.max()
            if max_val - min_val < 1e-10:
                return np.ones_like(arr)
            return (arr - min_val) / (max_val - min_val)
        
        norm_val_accs = normalize(val_accs)
        norm_param_effs = normalize(param_effs)
        norm_ths = normalize(ths_scores)
        
        # 计算综合分数
        for i, ckpt in enumerate(self.checkpoints):
            score = (
                self.metrics_weights.get('val_acc', 0.6) * norm_val_accs[i] +
                self.metrics_weights.get('param_efficiency', 0.2) * norm_param_effs[i] +
                self.metrics_weights.get('ths', 0.2) * norm_ths[i]
            )
            ckpt['composite_score'] = float(score)
        
        self._save_metadata()
    
    def select_best_checkpoint(
        self,
        criterion: str = 'composite',
        top_k: int = 1
    ) -> List[Dict]:
        """
        选择最优 checkpoint
        
        Args:
            criterion: 选择标准
                - 'composite': 综合评分
                - 'val_acc': 验证集精度
                - 'param_efficiency': 参数效率
                - 'ths': 拓扑健康分数
            top_k: 返回前 k 个
        
        Returns:
            List[Dict]: 最优 checkpoint(s) 的元数据
        """
        if not self.checkpoints:
            return []
        
        # 如果是综合评分，先计算
        if criterion == 'composite':
            self.compute_composite_scores()
        
        # 排序
        if criterion == 'composite':
            sorted_ckpts = sorted(
                self.checkpoints, 
                key=lambda x: x.get('composite_score', 0.0),
                reverse=True
            )
        elif criterion == 'val_acc':
            sorted_ckpts = sorted(
                self.checkpoints,
                key=lambda x: x['metrics'].get('val_acc', 0.0),
                reverse=True
            )
        elif criterion == 'param_efficiency':
            sorted_ckpts = sorted(
                self.checkpoints,
                key=lambda x: x.get('param_efficiency', 0.0),
                reverse=True
            )
        elif criterion == 'ths':
            sorted_ckpts = sorted(
                self.checkpoints,
                key=lambda x: x['metrics'].get('ths', 0.0),
                reverse=True
            )
        else:
            raise ValueError(f"Unknown criterion: {criterion}")
        
        return sorted_ckpts[:top_k]
    
    def load_checkpoint(
        self,
        checkpoint_path: str,
        model: torch.nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None
    ) -> Dict:
        """
        加载 checkpoint
        
        Args:
            checkpoint_path: checkpoint 文件路径
            model: 模型（状态会被加载到此模型）
            optimizer: 优化器（可选，状态会被加载）
        
        Returns:
            Dict: checkpoint 数据
        """
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        
        model.load_state_dict(checkpoint['model_state_dict'])
        
        if optimizer is not None and 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        print(f"[CheckpointManager] Loaded checkpoint from {checkpoint_path}")
        print(f"  Epoch: {checkpoint['epoch']}")
        print(f"  Metrics: {checkpoint.get('metrics', {})}")
        
        return checkpoint
    
    def print_report(self):
        """打印 checkpoint 管理报告"""
        if not self.checkpoints:
            print("\n[CheckpointManager] No checkpoints saved yet.")
            return
        
        print("\n" + "="*60)
        print("Checkpoint 管理报告")
        print("="*60)
        print(f"保存目录: {self.save_dir}")
        print(f"总 checkpoint 数: {len(self.checkpoints)}")
        print(f"保存间隔: {self.checkpoint_interval} epochs")
        print(f"最大保存数: {self.max_checkpoints}")
        
        print(f"\n多目标权重:")
        for metric, weight in self.metrics_weights.items():
            print(f"  {metric}: {weight:.2f}")
        
        # 计算并显示最优 checkpoint
        print(f"\n最优 Checkpoint (按综合评分):")
        best_ckpts = self.select_best_checkpoint('composite', top_k=3)
        
        for i, ckpt in enumerate(best_ckpts, 1):
            print(f"\n  {i}. Epoch {ckpt['epoch']}")
            print(f"     综合评分: {ckpt.get('composite_score', 0.0):.4f}")
            print(f"     验证精度: {ckpt['metrics'].get('val_acc', 0.0):.4f}")
            print(f"     参数数量: {ckpt['metrics'].get('total_params', 0)}")
            print(f"     THS: {ckpt['metrics'].get('ths', 0.0):.4f}")
            print(f"     文件: {Path(ckpt['filepath']).name}")
        
        print("="*60 + "\n")
    
    def export_best_model(
        self,
        output_path: str,
        criterion: str = 'composite'
    ) -> Optional[str]:
        """
        导出最优模型为单独文件
        
        Args:
            output_path: 输出路径
            criterion: 选择标准
        
        Returns:
            str: 导出的文件路径
        """
        best_ckpts = self.select_best_checkpoint(criterion, top_k=1)
        
        if not best_ckpts:
            print("[CheckpointManager] No checkpoints available for export")
            return None
        
        best_ckpt = best_ckpts[0]
        
        # 复制最优 checkpoint
        import shutil
        shutil.copy(best_ckpt['filepath'], output_path)
        
        print(f"[CheckpointManager] Best model exported to {output_path}")
        print(f"  Selected by: {criterion}")
        print(f"  Epoch: {best_ckpt['epoch']}")
        print(f"  Metrics: {best_ckpt['metrics']}")
        
        return output_path

