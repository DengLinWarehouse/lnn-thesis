"""
有丝分裂追踪器 (Mitosis Tracker)

追踪神经元分裂对，计算分化健康指数（DHI）。

参考文档：《LNN 高级优化策略 v2.4》第 1 章
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional
from collections import defaultdict
import numpy as np

from src.core.life_linear import LifeLinear
from src.core.life_conv import LifeConv2d


class MitosisTracker:
    """
    有丝分裂追踪器
    
    核心功能：
    1. 追踪分裂神经元对
    2. 计算分化健康指数（DHI）
    3. 识别失败的分化对
    4. 维护优先剪枝黑名单
    
    注意：这是 Phase 3 的高级功能，当前为骨架实现
    """
    
    def __init__(
        self,
        dhi_threshold_fail: float = 0.4,
        dhi_threshold_success: float = 0.7,
        track_duration: int = 200,  # 只追踪前 200 步
        alpha: float = 0.2,  # 余弦相似度权重
        beta: float = 0.5,   # CKA 权重
        gamma: float = 0.3   # 梯度分化度权重
    ):
        """
        Args:
            dhi_threshold_fail: DHI 低于此值判定为分化失败
            dhi_threshold_success: DHI 高于此值判定为分化成功
            track_duration: 追踪持续时间（步数）
            alpha, beta, gamma: DHI 综合评分权重
        """
        self.dhi_threshold_fail = dhi_threshold_fail
        self.dhi_threshold_success = dhi_threshold_success
        self.track_duration = track_duration
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        
        # 存储分裂对：{(layer_idx, parent_idx, child_idx): birth_step}
        self.pairs: Dict[Tuple[int, int, int], int] = {}
        
        # DHI 历史：{pair_id: List[dhi_values]}
        self.dhi_history: Dict[Tuple[int, int, int], List[float]] = defaultdict(list)
        
        # 分化状态：{pair_id: 'tracking'/'success'/'failed'}
        self.pair_status: Dict[Tuple[int, int, int], str] = {}
        
        # 失败分化的黑名单：{(layer_idx, neuron_idx)}
        self.low_dhi_neurons: set = set()
        
        # 当前全局步数
        self.current_step = 0
        
        # 激活值缓存（用于计算 CKA）
        self.activation_cache: Dict[int, torch.Tensor] = {}
        self.hooks: List[torch.utils.hooks.RemovableHandle] = []
        self.enable_activation_cache = False

    def register_hooks(self, model: nn.Module):
        """注册 Forward Hooks 以捕获激活值"""
        self.remove_hooks() # 清除旧的 hooks
        self.activation_cache.clear()
        
        def get_activation_hook(module_id):
            def hook(model, input, output):
                if self.enable_activation_cache:
                    # Detach to save memory, clone to persist
                    self.activation_cache[module_id] = output.detach()
            return hook

        for module in model.modules():
            if isinstance(module, (LifeLinear, LifeConv2d)):
                handle = module.register_forward_hook(get_activation_hook(id(module)))
                self.hooks.append(handle)
        
        print(f"[MitosisTracker] Registered {len(self.hooks)} activation hooks")

    def remove_hooks(self):
        """移除所有 Hooks"""
        for handle in self.hooks:
            handle.remove()
        self.hooks.clear()
        self.activation_cache.clear()

    def register_pair(
        self, 
        layer_idx: int, 
        parent_idx: int, 
        child_idx: int, 
        step: Optional[int] = None
    ):
        """
        注册一个新的分裂对
        
        Args:
            layer_idx: 层索引
            parent_idx: 母神经元索引
            child_idx: 子神经元索引
            step: 分裂发生的步数（如果为 None，使用 current_step）
        """
        if step is None:
            step = self.current_step
        
        pair_id = (layer_idx, parent_idx, child_idx)
        self.pairs[pair_id] = step
        self.pair_status[pair_id] = 'tracking'
        
        print(f"[MitosisTracker] Registered pair: Layer {layer_idx}, "
              f"Parent {parent_idx}, Child {child_idx} at step {step}")
    
    def enable_caching(self):
        """启用激活值缓存（用于 CKA 计算）"""
        self.enable_activation_cache = True
        print("[MitosisTracker] Activation caching enabled for CKA computation")
    
    def disable_caching(self):
        """禁用激活值缓存（节省显存）"""
        self.enable_activation_cache = False
        self.activation_cache.clear()
        print("[MitosisTracker] Activation caching disabled")
    
    @torch.no_grad()
    def compute_cosine_similarity(
        self, 
        layer: nn.Module, 
        idx1: int, 
        idx2: int
    ) -> float:
        """
        计算两个神经元权重的余弦相似度
        
        Args:
            layer: Life 层
            idx1, idx2: 神经元索引
        
        Returns:
            float: 余弦相似度 [-1, 1]
        """
        if isinstance(layer, LifeLinear):
            w1 = layer.weight[idx1]
            w2 = layer.weight[idx2]
        elif isinstance(layer, LifeConv2d):
            w1 = layer.weight[idx1]  # [C_in, K, K]
            w2 = layer.weight[idx2]
        else:
            return 0.0
        
        # Flatten and compute cosine similarity
        w1_flat = w1.flatten()
        w2_flat = w2.flatten()
        
        cos_sim = F.cosine_similarity(w1_flat.unsqueeze(0), w2_flat.unsqueeze(0), dim=1)
        return cos_sim.item()
    
    @torch.no_grad()
    def compute_cka(
        self, 
        activation1: torch.Tensor, 
        activation2: torch.Tensor
    ) -> float:
        """
        计算 Centered Kernel Alignment (CKA)
        
        Args:
            activation1, activation2: [B] 或 [B, ...] 形状的激活值
        
        Returns:
            float: CKA 值 [0, 1]
        """
        # Flatten to [B]
        if activation1.dim() > 1:
            activation1 = activation1.flatten(1).mean(1)
        if activation2.dim() > 1:
            activation2 = activation2.flatten(1).mean(1)
        
        # Center activations
        a1 = activation1 - activation1.mean()
        a2 = activation2 - activation2.mean()
        
        # CKA formula
        numerator = (a1 * a2).sum() ** 2
        denominator = (a1 ** 2).sum() * (a2 ** 2).sum()
        
        if denominator < 1e-10:
            return 1.0  # 两者都是零，认为完全相似
        
        cka = (numerator / denominator).item()
        return float(np.clip(cka, 0.0, 1.0))
    
    @torch.no_grad()
    def compute_gradient_divergence(
        self, 
        layer: nn.Module, 
        idx1: int, 
        idx2: int
    ) -> float:
        """
        计算梯度分化度
        
        GradDiv = 1 - cos(∇w1, ∇w2)
        
        Args:
            layer: Life 层
            idx1, idx2: 神经元索引
        
        Returns:
            float: 梯度分化度 [0, 2]（值越大越分化）
        """
        if not hasattr(layer, 'weight') or layer.weight.grad is None:
            return 0.0
        
        if isinstance(layer, LifeLinear):
            g1 = layer.weight.grad[idx1]
            g2 = layer.weight.grad[idx2]
        elif isinstance(layer, LifeConv2d):
            g1 = layer.weight.grad[idx1]
            g2 = layer.weight.grad[idx2]
        else:
            return 0.0
        
        g1_flat = g1.flatten()
        g2_flat = g2.flatten()
        
        # 梯度余弦相似度
        cos_sim = F.cosine_similarity(g1_flat.unsqueeze(0), g2_flat.unsqueeze(0), dim=1)
        grad_div = 1.0 - cos_sim.item()
        
        return float(grad_div)
    
    @torch.no_grad()
    def compute_dhi(
        self,
        layer: nn.Module,
        idx1: int,
        idx2: int
    ) -> float:
        """
        计算分化健康指数（DHI）
        
        DHI = α(1 - |CosSim|) + β(1 - CKA) + γ·GradDiv
        
        Args:
            layer: Life 层
            idx1, idx2: 神经元对索引
        
        Returns:
            float: DHI 值 [0, ~1]
        """
        # 1. 余弦相似度
        cos_sim = self.compute_cosine_similarity(layer, idx1, idx2)
        cos_term = 1.0 - abs(cos_sim)
        
        # 2. CKA（如果有激活值缓存）
        cka_term = 0.0
        if self.enable_activation_cache and id(layer) in self.activation_cache:
            activations = self.activation_cache[id(layer)]
            # Check if dimensions are valid (activations might be smaller if layer was pruned recently but cache is old?)
            # Actually cache is refreshed every step, so it should match current forward pass.
            if activations.shape[1] > max(idx1, idx2):
                act1 = activations[:, idx1]
                act2 = activations[:, idx2]
                cka = self.compute_cka(act1, act2)
                cka_term = 1.0 - cka
        
        # 3. 梯度分化度
        grad_div = self.compute_gradient_divergence(layer, idx1, idx2)
        
        # 综合评分
        dhi = self.alpha * cos_term + self.beta * cka_term + self.gamma * grad_div
        
        return float(dhi)

    def compute_edhi(
        self,
        layer: nn.Module,
        idx1: int,
        idx2: int,
        fisher_score: Optional[torch.Tensor] = None,
        warmup_steps: int = 500
    ) -> Tuple[float, float, float]:
        """
        计算 EDHI (Effective Differentiation Health Index)
        
        EDHI = DHI * UtilityGate
        
        Returns:
            (dhi, utility_gate, edhi)
        """
        # 1. 计算基础 DHI
        dhi = self.compute_dhi(layer, idx1, idx2)
        
        # 2. 计算 Utility Gate
        # 如果提供了 Fisher Score (需要与 DHI 计算同一时刻的)
        utility_gate = 1.0
        
        if fisher_score is not None and fisher_score.numel() > max(idx1, idx2):
            # 获取层平均 Fisher 作为 Baseline
            baseline = fisher_score.mean().item() + 1e-8
            
            # 获取子神经元 (idx2) 的 Fisher Score
            # 注意: idx2 通常是 Child (Extension)，但我们也可以看 Pair 的平均
            child_score = fisher_score[idx2].item()
            
            # 获取当前 Pair 的年龄
            pair_id = None
            # 反向查找 pair_id (性能稍差，但设计上更干净的是传入 age)
            # 这里简化，假设外部逻辑处理了 Warmup
            
            # Sigmoid Gate:
            # x = (child_score - 0.5 * baseline) / (0.5 * baseline)
            # 当 child_score = 0.5 * baseline 时，x = 0, sigmoid = 0.5
            # 当 child_score = baseline 时，x = 1, sigmoid = 0.73
            # 当 child_score = 0 时，x = -1, sigmoid = 0.26
            
            relative_score = (child_score - 0.5 * baseline) / (0.5 * baseline)
            utility_gate = 1 / (1 + np.exp(-2.0 * relative_score))
            
        # 3. 最终 EDHI
        edhi = dhi * utility_gate
        
        return dhi, utility_gate, edhi

    def update(
        self,
        model: nn.Module,
        life_layers: List[nn.Module],
        layer_evaluators: Optional[Dict[nn.Module, object]] = None
    ):
        """
        更新所有分裂对的 DHI 和 EDHI
        
        Args:
            model: 模型
            life_layers: Life 层列表
            layer_evaluators: 层对应的 FisherImportanceEvaluator 字典
        """
        self.current_step += 1
        
        pairs_to_remove = []
        
        for pair_id, birth_step in self.pairs.items():
            age = self.current_step - birth_step
            
            # 超过追踪时长，停止追踪
            if age > self.track_duration:
                pairs_to_remove.append(pair_id)
                continue
            
            # 跳过已判定的对
            if self.pair_status[pair_id] != 'tracking':
                continue
            
            layer_idx, idx1, idx2 = pair_id
            
            if layer_idx >= len(life_layers):
                continue
            
            layer = life_layers[layer_idx]
            
            # Check indices validity
            current_size = layer.out_features if hasattr(layer, 'out_features') else layer.out_channels
            if idx1 >= current_size or idx2 >= current_size:
                pairs_to_remove.append(pair_id)
                self.pair_status[pair_id] = 'pruned'
                continue
            
            # 获取 Fisher Score
            fisher_score = None
            if layer_evaluators and layer in layer_evaluators:
                fisher_score = layer_evaluators[layer].get_score()
            
            # 计算 EDHI
            # Warmup 保护: 前 100 步 Utility 强制为 1.0
            is_warmup = age < 100
            
            dhi, utility, edhi = self.compute_edhi(
                layer, idx1, idx2, 
                fisher_score=fisher_score if not is_warmup else None
            )
            
            self.dhi_history[pair_id].append(edhi)
            
            # 判定状态
            if age >= 50:
                # 使用最近 20 步的 EDHI 平均值
                avg_edhi = np.mean(self.dhi_history[pair_id][-20:])
                
                if avg_edhi >= self.dhi_threshold_success:
                    self.pair_status[pair_id] = 'success'
                    print(f"[MitosisTracker] Pair {pair_id} SUCCESS (EDHI={avg_edhi:.3f}, DHI={dhi:.3f}, Util={utility:.3f})")
                
                elif avg_edhi < self.dhi_threshold_fail and not is_warmup:
                    # 只有过了 Warmup 且分数依然低，才判死刑
                    self.pair_status[pair_id] = 'failed'
                    self.low_dhi_neurons.add((layer_idx, idx1))
                    self.low_dhi_neurons.add((layer_idx, idx2))
                    print(f"[MitosisTracker] Pair {pair_id} FAILED (EDHI={avg_edhi:.3f}, DHI={dhi:.3f}, Util={utility:.3f})")
        
        for pair_id in pairs_to_remove:
            del self.pairs[pair_id]
        
        self.activation_cache.clear()
    
    def get_low_dhi_neurons(self) -> set:
        """获取失败分化的神经元黑名单"""
        return self.low_dhi_neurons
    
    def is_neuron_blacklisted(self, layer_idx: int, neuron_idx: int) -> bool:
        """检查神经元是否在黑名单中"""
        return (layer_idx, neuron_idx) in self.low_dhi_neurons
    
    def get_summary(self) -> Dict:
        """获取追踪摘要"""
        status_count = defaultdict(int)
        for status in self.pair_status.values():
            status_count[status] += 1
        
        summary = {
            'total_pairs_tracked': len(self.pairs) + len([s for s in self.pair_status.values() if s != 'tracking']),
            'currently_tracking': status_count['tracking'],
            'successful': status_count['success'],
            'failed': status_count['failed'],
            'blacklisted_neurons': len(self.low_dhi_neurons),
            'current_step': self.current_step
        }
        
        return summary
    
    def print_report(self):
        """打印追踪报告"""
        summary = self.get_summary()
        
        print("\n" + "="*60)
        print("神经元分化追踪报告 (Mitosis Tracker Report)")
        print("="*60)
        print(f"当前步数: {summary['current_step']}")
        print(f"总追踪对数: {summary['total_pairs_tracked']}")
        print(f"  正在追踪: {summary['currently_tracking']}")
        print(f"  ✅ 分化成功: {summary['successful']}")
        print(f"  ❌ 分化失败: {summary['failed']}")
        print(f"黑名单神经元数: {summary['blacklisted_neurons']}")
        
        if summary['failed'] > 0:
            print(f"\n建议: 在下次剪枝时优先剪除黑名单中的 {summary['blacklisted_neurons']} 个神经元")
        
        print("="*60 + "\n")
    
    def reset(self):
        """重置追踪器"""
        self.pairs.clear()
        self.dhi_history.clear()
        self.pair_status.clear()
        self.low_dhi_neurons.clear()
        self.activation_cache.clear()
        self.current_step = 0

