import torch
import torch.nn as nn
from typing import Optional, Dict

class FisherImportanceEvaluator:
    """
    基于 Fisher 信息量 (Taylor 二阶近似) 的神经元重要性评估器。
    
    原理:
        Importance_i \approx (z_i * g_i)^2
        其中 z_i 是激活值，g_i 是激活值的梯度 dL/dz_i。
        
    特性:
        1. 使用 EMA (指数移动平均) 累积统计量，减少 Batch 噪声。
        2. 支持 Hook 机制的动态插拔。
    """
    
    def __init__(self, layer: nn.Module, beta: float = 0.99):
        """
        Args:
            layer: 需要监控的目标层 (LifeLinear)
            beta: EMA 平滑系数 (0.9 ~ 0.999)。越接近 1，历史权重越高。
        """
        self.layer = layer
        self.beta = beta
        
        # 存储状态
        self.raw_score: Optional[torch.Tensor] = None # 当前 Batch 的分数
        self.accumulated_score: Optional[torch.Tensor] = None # EMA 平滑后的分数
        
        # Hook Handles
        self.forward_handle = None
        self.backward_handle = None
        self.hook_handle = None # Compatibility alias
        
        # 临时存储 Forward 的激活值，供 Backward 使用
        self._activation: Optional[torch.Tensor] = None

    def attach(self):
        """注册 Hooks 开始监听。"""
        if self.forward_handle is not None:
            return # 已经 attach 了
            
        # Hook 1: Capture Activation (z)
        self.forward_handle = self.layer.register_forward_hook(self._forward_hook)
        self.hook_handle = self.forward_handle # Sync alias
        
        # Hook 2: Capture Gradient (g)
        self.backward_handle = self.layer.register_full_backward_hook(self._backward_hook)

    def detach(self):
        """移除 Hooks 停止监听，释放显存。"""
        if self.forward_handle:
            self.forward_handle.remove()
            self.forward_handle = None
            self.hook_handle = None
            
        if self.backward_handle:
            self.backward_handle.remove()
            self.backward_handle = None
            
        # 清理临时 Tensor
        self._activation = None

    def reset(self):
        """清空累积的分数。在每次结构变化(Surgery)后必须调用。"""
        self.accumulated_score = None
        self.raw_score = None
        self._activation = None

    def get_score(self) -> torch.Tensor:
        """获取当前的重要性分数向量。"""
        if self.accumulated_score is None:
            # 如果还没跑过数据，返回全 1 (避免除以 0 或误删)
            if hasattr(self.layer, 'out_features'):
                return torch.ones(self.layer.out_features, device=self.layer.weight.device)
            elif hasattr(self.layer, 'out_channels'):
                return torch.ones(self.layer.out_channels, device=self.layer.weight.device)
            else:
                return torch.ones(self.layer.weight.shape[0], device=self.layer.weight.device)
        
        return self.accumulated_score

    def _forward_hook(self, module, input, output):
        # 保存激活值。
        # 注意：为了节省显存，我们可以在计算完分数后立即释放它，但必须等到 backward。
        # 这里直接保存 output (z)。
        self._activation = output

    def _backward_hook(self, module, grad_input, grad_output):
        # grad_output 是 dL/dz (z 是本层的输出)
        # grad_output[0] 对应 output
        
        if self._activation is None:
            return
            
        grad = grad_output[0]
        act = self._activation
        
        # 确保形状匹配
        if grad.shape != act.shape:
            # 这种通常发生在 Broadcasting 或特殊层，LifeLinear 应该匹配
            self._activation = None
            return

        # 计算 Taylor Score: (z * g)^2
        # 我们需要在 Batch 维度上聚合。
        # Sum 或 Mean 都可以，Mean 更稳定。
        # Shape: [Batch, Out] -> [Out]
        
        # 1. Element-wise product
        product = act * grad
        
        # 2. Square (Fisher approx)
        score = product.pow(2)
        
        # 3. Reduce over Batch dimension (dim 0)
        # 对于 Linear: [B, N] -> [N]
        # 对于 Conv2d: [B, C, H, W] -> [C] (需要对 dim 0, 2, 3 求平均)
        if score.dim() == 2: # Linear
            batch_score = score.mean(dim=0)
        elif score.dim() == 4: # Conv2d
            batch_score = score.mean(dim=[0, 2, 3])
        else:
            batch_score = score.mean(dim=0)

        # 4. Update EMA
        if self.accumulated_score is None:
            self.accumulated_score = batch_score
        else:
            # Resize if mismatch (safety check)
            if self.accumulated_score.shape != batch_score.shape:
                self.accumulated_score = batch_score
            else:
                self.accumulated_score = self.beta * self.accumulated_score + (1 - self.beta) * batch_score
            
        self.raw_score = batch_score
        
        # 5. Cleanup
        self._activation = None

def compute_fisher_score_for_model(model: nn.Module, inputs: torch.Tensor, targets: torch.Tensor, criterion: nn.Module) -> Dict[nn.Module, torch.Tensor]:
    """
    为整个模型计算一次 Fisher Score (Single Pass).
    用于手术前的快照评估。
    """
    model.eval()
    model.zero_grad()
    
    # Temporarily attach hooks if not already managed by Wrapper
    # In our design, wrapper manages hooks. So we assume hooks are attached if needed.
    # But usually this function is called specifically when we want a fresh snapshot.
    
    # We will rely on existing evaluators attached to the model layers.
    # But wait, this function is standalone. It needs access to evaluators.
    # Or, it calculates gradients and lets the hooks doing their job.
    
    # Forward
    outputs = model(inputs)
    loss = criterion(outputs, targets)
    
    # Backward
    loss.backward()
    
    # The hooks in FisherImportanceEvaluator will capture the gradients and update scores.
    # So we don't need to return anything actually, because the state is inside evaluators.
    # BUT, if we want to return a snapshot:
    
    scores = {}
    for module in model.modules():
        if hasattr(module, 'evaluator') and isinstance(module.evaluator, FisherImportanceEvaluator):
            scores[module] = module.evaluator.get_score()
            
    return scores