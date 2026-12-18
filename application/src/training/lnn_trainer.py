# -*- coding: utf-8 -*-
"""
LNN训练器 (包含进化调度、完整数据收集和早停机制)

统一支持神经元级和连接级剪枝的混合进化：
- neuron: 仅神经元级（通道级）剪枝
- connection: 仅连接级物理剪枝  
- hybrid: 混合模式 - 同时使用两种剪枝策略

核心变化：
使用统一的 EvolutionaryOptimizerWrapper，它同时管理 life_layers 和 sparse_layers，
通过 evolve_all() 方法实现混合进化。
"""

import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Dict, Optional, List, Tuple
from tqdm import tqdm

from models.lnn import EvolutionaryOptimizerWrapper, AdaptiveEvolutionScheduler
from models.lnn.layers import LifeConv2d, LifeLinear
from utils.experiment_logger import ExperimentLogger
from utils.early_stopping import EarlyStopping

# 可选导入稀疏层（仅用于类型检查和日志）
try:
    from models.lnn.sparse_layers import SparseLifeConv2d, SparseLifeLinear
    SPARSE_AVAILABLE = True
except ImportError:
    SPARSE_AVAILABLE = False
    SparseLifeConv2d = None
    SparseLifeLinear = None


class LNNTrainer:
    """
    LNN训练器类 - 统一的神经元/连接级混合进化
    
    核心特性：
    1. 使用统一的 EvolutionaryOptimizerWrapper
    2. 支持 evolve_all() 混合进化接口
    3. 完整的数据收集和日志功能
    4. 早停机制
    """
    
    def __init__(
        self, 
        model, 
        train_loader, 
        test_loader, 
        config, 
        device='cuda',
        experiment_name: str = "LNN_Experiment",
        save_dir: str = "./experiments",
        early_stopping_patience: int = 0  # 0 表示禁用早停
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.config = config
        self.device = device
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = None
        self.evo_wrapper = None
        self.evo_scheduler = None
        self.pruning_mode = 'neuron'  # 默认模式
        
        # 参数统计
        self.initial_params = self.count_parameters()
        
        # 历史记录 (向后兼容)
        self.history = {
            'train_loss': [], 'train_acc': [], 
            'test_loss': [], 'test_acc': [], 
            'params': [], 'entropy': []
        }
        
        # 实验日志器
        self.logger = ExperimentLogger(
            experiment_name=experiment_name,
            save_dir=save_dir,
            mode="lnn",
            config=self._get_config_dict()
        )
        self.logger.set_initial_params(self.initial_params)
        
        # 手术统计
        self.surgery_count = 0
        self.total_pruned = 0
        self.total_grown = 0
        
        # 连接级剪枝统计
        self.total_pruned_connections = 0
        self.total_grown_connections = 0
        
        # 全局step计数
        self.global_step = 0
        
        # 早停机制
        self.early_stopping = None
        if early_stopping_patience > 0:
            best_model_path = f"{save_dir}/{experiment_name}_best.pt"
            self.early_stopping = EarlyStopping(
                patience=early_stopping_patience,
                mode='max',  # 监控准确率
                delta=0.1,   # 最小改善0.1%
                save_path=best_model_path,
                verbose=True
            )
            print(f"[LNNTrainer] 早停机制已启用 (patience={early_stopping_patience})")
    
    def _get_config_dict(self) -> Dict:
        """获取配置字典"""
        from configs import lnn_config
        config_dict = {
            'model_depth': lnn_config.MODEL_CONFIG.get('depth', 50),
            'batch_size': lnn_config.TRAINING_CONFIG.get('batch_size', 32),
            'epochs': lnn_config.EPOCHS,
            'evolution': {
                'pruning_mode': lnn_config.EVOLUTION_CONFIG.get('pruning_mode', 'neuron'),
                'base_prune_rate': lnn_config.EVOLUTION_CONFIG['base_prune_rate'],
                'base_grow_rate': lnn_config.EVOLUTION_CONFIG['base_grow_rate'],
                'surgery_interval': lnn_config.EVOLUTION_CONFIG['surgery_interval'],
                'min_neurons': lnn_config.EVOLUTION_CONFIG['min_neurons'],
                'max_neurons': lnn_config.EVOLUTION_CONFIG['max_neurons'],
            }
        }
        
        # 如果是连接级模式，添加相关配置
        pruning_mode = lnn_config.EVOLUTION_CONFIG.get('pruning_mode', 'neuron')
        if pruning_mode in ['connection', 'hybrid']:
            config_dict['evolution'].update({
                'connection_prune_rate': lnn_config.EVOLUTION_CONFIG.get('connection_prune_rate', 0.05),
                'connection_grow_rate': lnn_config.EVOLUTION_CONFIG.get('connection_grow_rate', 0.3),
                'min_connections_ratio': lnn_config.EVOLUTION_CONFIG.get('min_connections_ratio', 0.05),
            })
        
        return config_dict
    
    def count_parameters(self) -> int:
        """计算模型参数量"""
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad)
    
    def get_layer_sizes(self) -> Dict[str, int]:
        """获取每层的神经元/通道数量"""
        sizes = {}
        for name, module in self.model.named_modules():
            if isinstance(module, LifeConv2d):
                sizes[f"{name}_out"] = module.out_channels
            elif isinstance(module, LifeLinear):
                sizes[f"{name}_out"] = module.out_features
            # 稀疏层（如果可用）
            elif SPARSE_AVAILABLE and SparseLifeConv2d is not None and isinstance(module, SparseLifeConv2d):
                sizes[f"{name}_out"] = module.out_channels
                sizes[f"{name}_connections"] = module.num_connections
                sizes[f"{name}_sparsity"] = module.sparsity
            elif SPARSE_AVAILABLE and SparseLifeLinear is not None and isinstance(module, SparseLifeLinear):
                sizes[f"{name}_out"] = module.out_features
                sizes[f"{name}_connections"] = module.num_connections
                sizes[f"{name}_sparsity"] = module.sparsity
        return sizes
    
    def setup(self):
        """
        配置优化器和进化系统
        
        核心变化：使用统一的 EvolutionaryOptimizerWrapper，
        它会自动发现和管理 life_layers 和 sparse_layers。
        """
        from configs import lnn_config
        
        # 获取剪枝模式
        self.pruning_mode = lnn_config.EVOLUTION_CONFIG.get('pruning_mode', 'neuron')
        
        # 优化器
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=lnn_config.TRAINING_CONFIG['adam']['lr'],
            betas=lnn_config.TRAINING_CONFIG['adam']['betas'],
            weight_decay=lnn_config.TRAINING_CONFIG['adam']['weight_decay']
        )
        
        # 统一的进化包装器
        # 它会自动发现：
        # - life_layers: LifeLinear, LifeConv2d (神经元级剪枝)
        # - sparse_layers: SparseLifeLinear, SparseLifeConv2d (连接级剪枝)
        self.evo_wrapper = EvolutionaryOptimizerWrapper(
            self.optimizer, self.model,
            fisher_beta=lnn_config.EVOLUTION_CONFIG['fisher_beta'],
            min_neurons=lnn_config.EVOLUTION_CONFIG['min_neurons']
        )
        
        # 构建依赖链（用于级联同步）
        if hasattr(self.model, 'build_chain'):
            self.model.build_chain(self.evo_wrapper)
        
        # 挂载评估器的梯度钩子
        self.evo_wrapper.attach_hooks()
        
        # 三阶段进化调度器（扩展支持连接级剪枝率）
        self.evo_scheduler = AdaptiveEvolutionScheduler(
            total_epochs=lnn_config.EPOCHS,
            base_prune_rate=lnn_config.EVOLUTION_CONFIG['base_prune_rate'],
            base_grow_rate=lnn_config.EVOLUTION_CONFIG['base_grow_rate'],
            explore_phase_ratio=lnn_config.EVOLUTION_CONFIG['explore_phase_ratio'],
            finetune_phase_ratio=lnn_config.EVOLUTION_CONFIG['finetune_phase_ratio'],
            min_rate=lnn_config.EVOLUTION_CONFIG['min_surgery_rate'],
            finetune_rate=lnn_config.EVOLUTION_CONFIG['finetune_rate'],
            entropy_gate_threshold=lnn_config.EVOLUTION_CONFIG['entropy_gate_threshold'],
            base_surgery_interval=lnn_config.EVOLUTION_CONFIG['surgery_interval'],
            connection_prune_rate=lnn_config.EVOLUTION_CONFIG.get('connection_prune_rate', 0.05),
            connection_grow_rate=lnn_config.EVOLUTION_CONFIG.get('connection_grow_rate', 0.03)
        )
        
        # 打印模式信息
        mode_desc = {
            'neuron': '神经元级（通道级）',
            'connection': '连接级',
            'hybrid': '混合（神经元+连接）'
        }
        print(f"[LNNTrainer] 剪枝模式: {mode_desc.get(self.pruning_mode, self.pruning_mode)}")
        
        # 检查是否发现了稀疏层
        if self.evo_wrapper.has_sparse_layers():
            sparse_summary = self.evo_wrapper.get_sparse_summary()
            print(f"[LNNTrainer] 发现 {sparse_summary['num_sparse_layers']} 个稀疏层, "
                  f"总连接数: {sparse_summary['total_connections']:,}")
        else:
            if self.pruning_mode in ['connection', 'hybrid']:
                print(f"[LNNTrainer] 警告: 选择了 '{self.pruning_mode}' 模式，但未发现稀疏层")
                print(f"[LNNTrainer] 将仅使用神经元级剪枝")
        
        print(f"[LNNTrainer] 初始化完成，初始参数量: {self.initial_params:,}")
    
    def train_epoch(self, epoch: int) -> Tuple[float, float, Dict]:
        """
        训练一个epoch
        
        使用 evolve_all() 实现混合进化
        
        Returns:
            (train_loss, train_acc, epoch_stats)
        """
        from configs import lnn_config
        
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        # 获取当前Fisher熵和进化配置
        current_entropy = self.evo_wrapper.compute_fisher_entropy()
        evo_config = self.evo_scheduler.get_rates(epoch, current_entropy)
        
        # 判断是否在warmup或cooldown
        is_warmup = epoch < lnn_config.TRAINING_CONFIG['warmup_epochs']
        is_cooldown = epoch >= (lnn_config.EPOCHS - lnn_config.TRAINING_CONFIG['cooldown_epochs'])
        
        # Epoch统计
        epoch_pruned_neurons = 0
        epoch_grown_neurons = 0
        epoch_pruned_connections = 0
        epoch_grown_connections = 0
        surgery_events = 0
        
        # 开始epoch计时
        self.logger.start_epoch(epoch)
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch:3d} [{evo_config['phase']}]")
        
        for i, (inputs, labels) in enumerate(pbar):
            inputs = inputs.to(self.device)
            labels = labels.to(self.device).long()
            
            self.optimizer.zero_grad()
            outputs = self.model(inputs)
            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()
            
            # 记录batch loss
            self.logger.log_batch(loss.item())
            
            # 执行手术 (剪枝/生长)
            if not is_warmup and not is_cooldown and i > 0:
                if self.evo_scheduler.should_perform_surgery(i, evo_config):
                    params_before = self.count_parameters()
                    
                    # 根据剪枝模式选择进化策略
                    evo_stats = self._perform_evolution(evo_config)
                    
                    params_after = self.count_parameters()
                    
                    # 记录手术事件
                    total_change = (evo_stats.get('neuron_pruned', 0) + 
                                   evo_stats.get('neuron_grown', 0) +
                                   evo_stats.get('connection_pruned', 0) + 
                                   evo_stats.get('connection_grown', 0))
                    
                    if total_change > 0:
                        self.logger.log_surgery(
                            epoch=epoch,
                            step=self.global_step,
                            pruned=evo_stats.get('neuron_pruned', 0) + evo_stats.get('connection_pruned', 0),
                            grown=evo_stats.get('neuron_grown', 0) + evo_stats.get('connection_grown', 0),
                            params_before=params_before,
                            params_after=params_after,
                            layer_details=self.get_layer_sizes()
                        )
                        
                        epoch_pruned_neurons += evo_stats.get('neuron_pruned', 0)
                        epoch_grown_neurons += evo_stats.get('neuron_grown', 0)
                        epoch_pruned_connections += evo_stats.get('connection_pruned', 0)
                        epoch_grown_connections += evo_stats.get('connection_grown', 0)
                        surgery_events += 1
                        self.surgery_count += 1
                        self.total_pruned += evo_stats.get('neuron_pruned', 0)
                        self.total_grown += evo_stats.get('neuron_grown', 0)
                        self.total_pruned_connections += evo_stats.get('connection_pruned', 0)
                        self.total_grown_connections += evo_stats.get('connection_grown', 0)
            
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            self.global_step += 1
            
            # 更新进度条
            pbar.set_postfix({
                'Loss': f"{running_loss/(i+1):.4f}",
                'Acc': f"{100.*correct/total:.2f}%",
                'Params': f"{self.count_parameters():,}"
            })
        
        train_loss = running_loss / len(self.train_loader)
        train_acc = 100. * correct / total
        
        epoch_stats = {
            'pruned': epoch_pruned_neurons + epoch_pruned_connections,
            'grown': epoch_grown_neurons + epoch_grown_connections,
            'pruned_neurons': epoch_pruned_neurons,
            'grown_neurons': epoch_grown_neurons,
            'pruned_connections': epoch_pruned_connections,
            'grown_connections': epoch_grown_connections,
            'surgery_events': surgery_events,
            'entropy': current_entropy,
            'phase': evo_config['phase']
        }
        
        return train_loss, train_acc, epoch_stats
    
    def _perform_evolution(self, evo_config: Dict) -> Dict:
        """
        根据剪枝模式执行进化操作
        
        统一使用 EvolutionaryOptimizerWrapper 的方法
        """
        from configs import lnn_config
        
        if self.pruning_mode == 'neuron':
            # 仅神经元级剪枝
            stats = {
                'neuron_pruned': 0,
                'neuron_grown': 0,
                'connection_pruned': 0,
                'connection_grown': 0,
            }
            
            if evo_config.get('prune_rate', 0) > 0:
                prune_result = self.evo_wrapper.prune_global(
                    prune_ratio=evo_config['prune_rate']
                )
                stats['neuron_pruned'] = prune_result.get('total_pruned', 0)
            
            if evo_config.get('grow_rate', 0) > 0:
                grow_result = self.evo_wrapper.grow_global(
                    grow_ratio=evo_config['grow_rate'],
                    max_neurons=lnn_config.EVOLUTION_CONFIG['max_neurons']
                )
                stats['neuron_grown'] = grow_result.get('total_grown', 0)
            
            return stats
        
        elif self.pruning_mode == 'connection':
            # 仅连接级剪枝
            stats = {
                'neuron_pruned': 0,
                'neuron_grown': 0,
                'connection_pruned': 0,
                'connection_grown': 0,
            }
            
            conn_prune_rate = evo_config.get('connection_prune_rate', 0)
            conn_grow_rate = evo_config.get('connection_grow_rate', 0)
            
            if conn_prune_rate > 0:
                prune_result = self.evo_wrapper.prune_connections_global(
                    prune_ratio=conn_prune_rate
                )
                stats['connection_pruned'] = prune_result.get('total_pruned_connections', 0)
                stats['neurons_dead'] = prune_result.get('total_pruned_neurons', 0)
            
            if conn_grow_rate > 0:
                grow_result = self.evo_wrapper.grow_connections_global(
                    grow_ratio=conn_grow_rate
                )
                stats['connection_grown'] = grow_result.get('total_grown_connections', 0)
            
            return stats
        
        else:  # hybrid
            # 混合模式 - 使用 evolve_all() 统一接口
            return self.evo_wrapper.evolve_all(
                neuron_prune_ratio=evo_config.get('prune_rate', 0),
                neuron_grow_ratio=evo_config.get('grow_rate', 0),
                connection_prune_ratio=evo_config.get('connection_prune_rate', 0),
                connection_grow_ratio=evo_config.get('connection_grow_rate', 0),
                max_neurons=lnn_config.EVOLUTION_CONFIG['max_neurons']
            )
    
    def evaluate(self) -> Tuple[float, float, Dict]:
        """
        评估模型
        
        Returns:
            (test_loss, test_acc, eval_stats)
        """
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for inputs, labels in self.test_loader:
                inputs = inputs.to(self.device)
                labels = labels.to(self.device).long()
                outputs = self.model(inputs)
                loss = self.criterion(outputs, labels)
                running_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
                
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        test_loss = running_loss / len(self.test_loader)
        test_acc = 100. * correct / total
        
        eval_stats = {
            'predictions': all_preds,
            'labels': all_labels
        }
        
        return test_loss, test_acc, eval_stats
    
    def train(self, epochs: int) -> Tuple[Dict, float]:
        """
        完整训练流程
        
        Returns:
            (history, best_acc)
        """
        best_acc = 0.0
        actual_epochs = 0
        
        # 开始实验
        self.logger.start_experiment()
        
        # 记录初始层级大小
        self.logger.log_layer_sizes(0, self.get_layer_sizes())
        
        for epoch in range(epochs):
            actual_epochs = epoch + 1
            
            # 训练
            train_loss, train_acc, epoch_stats = self.train_epoch(epoch)
            
            # 评估
            test_loss, test_acc, _ = self.evaluate()
            
            # 获取当前状态
            current_params = self.count_parameters()
            compression = self.initial_params / current_params
            current_entropy = epoch_stats['entropy']
            
            # 获取当前学习率
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # 记录到logger
            self.logger.end_epoch(
                epoch=epoch,
                train_loss=train_loss,
                train_acc=train_acc,
                test_loss=test_loss,
                test_acc=test_acc,
                params=current_params,
                phase=epoch_stats['phase'],
                fisher_entropy=current_entropy,
                lr=current_lr,
                extra_metrics={
                    'epoch_pruned': epoch_stats['pruned'],
                    'epoch_grown': epoch_stats['grown'],
                    'epoch_pruned_neurons': epoch_stats.get('pruned_neurons', 0),
                    'epoch_grown_neurons': epoch_stats.get('grown_neurons', 0),
                    'epoch_pruned_connections': epoch_stats.get('pruned_connections', 0),
                    'epoch_grown_connections': epoch_stats.get('grown_connections', 0),
                }
            )
            
            # 记录层级大小
            self.logger.log_layer_sizes(epoch, self.get_layer_sizes())
            
            # 向后兼容的history
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['test_loss'].append(test_loss)
            self.history['test_acc'].append(test_acc)
            self.history['params'].append(current_params)
            self.history['entropy'].append(current_entropy)
            
            # 打印信息
            print(f"Epoch {epoch:3d} | Train: {train_acc:.2f}% | Test: {test_acc:.2f}% | "
                  f"Params: {current_params:,} ({compression:.2f}x) | "
                  f"Phase: {epoch_stats['phase']}")
            
            if epoch_stats['pruned'] > 0 or epoch_stats['grown'] > 0:
                detail_parts = []
                if epoch_stats.get('pruned_neurons', 0) > 0:
                    detail_parts.append(f"神经元剪枝: {epoch_stats['pruned_neurons']}")
                if epoch_stats.get('grown_neurons', 0) > 0:
                    detail_parts.append(f"神经元生长: {epoch_stats['grown_neurons']}")
                if epoch_stats.get('pruned_connections', 0) > 0:
                    detail_parts.append(f"连接剪枝: {epoch_stats['pruned_connections']}")
                if epoch_stats.get('grown_connections', 0) > 0:
                    detail_parts.append(f"连接生长: {epoch_stats['grown_connections']}")
                
                if detail_parts:
                    print(f"          | {', '.join(detail_parts)}")
                else:
                    print(f"          | Pruned: {epoch_stats['pruned']}, Grown: {epoch_stats['grown']}")
            
            if test_acc > best_acc:
                best_acc = test_acc
            
            # 早停检查 (注意：LNN在精调期才考虑早停)
            if self.early_stopping is not None and epoch_stats['phase'].startswith('finetuning'):
                self.early_stopping(test_acc, self.model, epoch)
                if self.early_stopping.early_stop:
                    print(f"\n🛑 早停触发! 在 epoch {epoch} (精调期) 停止训练")
                    print(f"   最佳准确率: {self.early_stopping.best_score:.2f}% (epoch {self.early_stopping.best_epoch})")
                    # 加载最佳模型
                    self.early_stopping.load_best_model(self.model)
                    break
        
        # 清理hooks
        if hasattr(self, 'evo_wrapper') and self.evo_wrapper is not None:
            self.evo_wrapper.detach_hooks()
        
        # 保存最终报告
        self.logger.save_final_report()
        
        # 打印稀疏层统计（如果有）
        if self.evo_wrapper.has_sparse_layers():
            sparse_summary = self.evo_wrapper.get_sparse_summary()
            print(f"\n[稀疏层统计]")
            print(f"  总剪枝连接: {sparse_summary['total_pruned_connections']:,}")
            print(f"  总生长连接: {sparse_summary['total_grown_connections']:,}")
            print(f"  总删除神经元: {sparse_summary['total_pruned_neurons']:,}")
        
        # 如果使用了早停，打印统计
        if self.early_stopping is not None:
            summary = self.early_stopping.get_summary()
            if summary['best_score'] is not None:
                print(f"\n[早停统计] 实际训练 {actual_epochs}/{epochs} epochs, "
                      f"最佳: {summary['best_score']:.2f}% @ epoch {summary['best_epoch']}")
        
        return self.history, best_acc
    
    def save(self, path: str):
        """保存模型"""
        save_data = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'initial_params': self.initial_params,
            'final_params': self.count_parameters(),
            'compression': self.initial_params / self.count_parameters(),
            'history': self.history,
            'surgery_stats': {
                'total_surgeries': self.surgery_count,
                'total_pruned': self.total_pruned,
                'total_grown': self.total_grown,
                'total_pruned_connections': self.total_pruned_connections,
                'total_grown_connections': self.total_grown_connections,
            }
        }
        torch.save(save_data, path)
        print(f"[LNNTrainer] 模型已保存: {path}")
    
    def get_experiment_dir(self) -> str:
        """获取实验目录路径"""
        return str(self.logger.experiment_dir)
