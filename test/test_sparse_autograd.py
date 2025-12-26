"""
Phase 1.1: PyTorch 稀疏张量 Autograd 正确性验证
==============================================

验证目标：
1. torch.sparse.mm 的梯度是否正确传播到 values
2. 梯度形状是否正确 (1D tensor)
3. 梯度数值是否与 dense 实现一致
4. CUDA 下的行为是否正确
5. 多次前向/反向是否稳定

创建日期: 2025-12-16
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Tuple, Dict, Any
import time

# 测试配置
ATOL = 1e-5  # 绝对误差容限
RTOL = 1e-4  # 相对误差容限


def create_sparse_weight(out_features: int, in_features: int, 
                         sparsity: float = 0.0, 
                         device: str = 'cpu') -> Tuple[torch.Tensor, torch.Tensor, torch.Size]:
    """
    创建稀疏权重矩阵
    
    Args:
        out_features: 输出维度
        in_features: 输入维度
        sparsity: 稀疏度 (0.0 = 全连接, 0.9 = 90%连接被删除)
        device: 设备
    
    Returns:
        indices: [2, nnz] 索引张量
        values: [nnz] 值张量 (requires_grad=True)
        size: 矩阵尺寸
    """
    total_elements = out_features * in_features
    nnz = int(total_elements * (1 - sparsity))
    
    if nnz == total_elements:
        # 全连接情况
        row_indices = torch.arange(out_features).repeat_interleave(in_features)
        col_indices = torch.arange(in_features).repeat(out_features)
    else:
        # 随机稀疏
        flat_indices = torch.randperm(total_elements)[:nnz]
        row_indices = flat_indices // in_features
        col_indices = flat_indices % in_features
    
    indices = torch.stack([row_indices, col_indices]).to(device)
    values = torch.randn(nnz, device=device, requires_grad=True)
    size = torch.Size([out_features, in_features])
    
    return indices, values, size


def test_basic_gradient_propagation():
    """
    测试 1: 基本梯度传播
    验证 torch.sparse.mm 是否将梯度正确传播到 values
    """
    print("\n" + "="*60)
    print("测试 1: 基本梯度传播")
    print("="*60)
    
    # 创建小型稀疏矩阵 (全连接，便于验证)
    indices = torch.tensor([[0, 0, 1, 1], [0, 1, 0, 1]])
    values = torch.randn(4, requires_grad=True)
    size = (2, 2)
    
    # 构建稀疏张量
    sparse_w = torch.sparse_coo_tensor(indices, values, size)
    
    # 输入
    x = torch.randn(3, 2, requires_grad=True)
    
    # 前向传播: sparse_w @ x.T -> [2, 3]
    output = torch.sparse.mm(sparse_w, x.T).T  # [3, 2]
    
    # 计算损失
    loss = output.sum()
    
    # 反向传播
    loss.backward()
    
    # 验证
    results = {
        "values.grad 存在": values.grad is not None,
        "values.grad 形状正确": values.grad.shape == values.shape if values.grad is not None else False,
        "values.grad 非零": values.grad.abs().sum().item() > 0 if values.grad is not None else False,
        "x.grad 存在": x.grad is not None,
    }
    
    for check, passed in results.items():
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"  {check}: {status}")
    
    if values.grad is not None:
        print(f"\n  values.grad = {values.grad}")
        print(f"  values.grad.shape = {values.grad.shape}")
    
    return all(results.values())


def test_gradient_numerical_consistency():
    """
    测试 2: 梯度数值一致性
    对比稀疏实现与稠密实现的梯度值
    """
    print("\n" + "="*60)
    print("测试 2: 梯度数值一致性 (Sparse vs Dense)")
    print("="*60)
    
    # 创建稀疏权重
    indices = torch.tensor([[0, 0, 1, 1, 2, 2], [0, 1, 0, 1, 0, 1]])
    values_sparse = torch.randn(6, requires_grad=True)
    size = (3, 2)
    
    # 构建稀疏张量
    sparse_w = torch.sparse_coo_tensor(indices, values_sparse, size)
    
    # 构建等效的稠密张量
    dense_w = sparse_w.to_dense().detach().requires_grad_(True)
    
    # 相同的输入
    x = torch.randn(4, 2)
    
    # === 稀疏前向 ===
    sparse_output = torch.sparse.mm(sparse_w, x.T).T
    sparse_loss = sparse_output.pow(2).sum()  # 使用 L2 损失增加梯度复杂度
    sparse_loss.backward()
    
    # === 稠密前向 ===
    dense_output = (dense_w @ x.T).T
    dense_loss = dense_output.pow(2).sum()
    dense_loss.backward()
    
    # 提取稠密矩阵中对应位置的梯度
    dense_grad_at_indices = dense_w.grad[indices[0], indices[1]]
    
    # 数值比较
    grad_diff = (values_sparse.grad - dense_grad_at_indices).abs()
    max_diff = grad_diff.max().item()
    mean_diff = grad_diff.mean().item()
    
    is_close = torch.allclose(values_sparse.grad, dense_grad_at_indices, atol=ATOL, rtol=RTOL)
    
    results = {
        "输出值一致": torch.allclose(sparse_output, dense_output, atol=ATOL),
        "损失值一致": abs(sparse_loss.item() - dense_loss.item()) < ATOL,
        "梯度数值一致": is_close,
    }
    
    for check, passed in results.items():
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"  {check}: {status}")
    
    print(f"\n  梯度最大差异: {max_diff:.2e}")
    print(f"  梯度平均差异: {mean_diff:.2e}")
    print(f"\n  Sparse grad: {values_sparse.grad}")
    print(f"  Dense grad:  {dense_grad_at_indices}")
    
    return all(results.values())


def test_sparse_linear_layer_simulation():
    """
    测试 3: 模拟 SparseLifeLinear 的前向传播
    验证完整的层模拟是否工作
    """
    print("\n" + "="*60)
    print("测试 3: SparseLifeLinear 模拟")
    print("="*60)
    
    class SimpleSparseLinear(nn.Module):
        """简化的稀疏线性层"""
        def __init__(self, in_features, out_features, sparsity=0.0):
            super().__init__()
            self.in_features = in_features
            self.out_features = out_features
            
            # 创建稀疏权重
            indices, values, size = create_sparse_weight(
                out_features, in_features, sparsity
            )
            
            self.register_buffer('edge_indices', indices)
            self.weight_values = nn.Parameter(values)
            self.bias = nn.Parameter(torch.zeros(out_features))
        
        def forward(self, x):
            # 构建稀疏权重
            sparse_w = torch.sparse_coo_tensor(
                self.edge_indices,
                self.weight_values,
                (self.out_features, self.in_features),
                device=x.device
            ).coalesce()
            
            # 稀疏矩阵乘法
            output = torch.sparse.mm(sparse_w, x.T).T
            return output + self.bias
    
    # 创建层
    layer = SimpleSparseLinear(8, 4, sparsity=0.5)
    
    # 输入
    x = torch.randn(16, 8)  # batch=16, in=8
    
    # 前向
    output = layer(x)
    
    # 损失和反向
    loss = output.pow(2).mean()
    loss.backward()
    
    results = {
        "输出形状正确": output.shape == (16, 4),
        "weight_values.grad 存在": layer.weight_values.grad is not None,
        "weight_values.grad 形状正确": (
            layer.weight_values.grad.shape == layer.weight_values.shape 
            if layer.weight_values.grad is not None else False
        ),
        "bias.grad 存在": layer.bias.grad is not None,
        "梯度非零": (
            layer.weight_values.grad.abs().sum().item() > 0 
            if layer.weight_values.grad is not None else False
        ),
    }
    
    for check, passed in results.items():
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"  {check}: {status}")
    
    print(f"\n  输出形状: {output.shape}")
    print(f"  权重参数数量: {layer.weight_values.numel()}")
    print(f"  稀疏度: {1 - layer.weight_values.numel() / (8*4):.1%}")
    
    return all(results.values())


def test_multiple_backward_passes():
    """
    测试 4: 多次反向传播稳定性
    验证多次前向/反向是否会累积错误
    """
    print("\n" + "="*60)
    print("测试 4: 多次反向传播稳定性")
    print("="*60)
    
    indices, values, size = create_sparse_weight(4, 4, sparsity=0.0)
    
    grad_history = []
    
    for i in range(5):
        # 每次创建新的计算图
        sparse_w = torch.sparse_coo_tensor(indices, values, size)
        x = torch.randn(8, 4)
        
        output = torch.sparse.mm(sparse_w, x.T).T
        loss = output.sum()
        
        # 清除旧梯度
        if values.grad is not None:
            values.grad.zero_()
        
        loss.backward()
        grad_history.append(values.grad.clone())
    
    # 检查梯度是否合理变化（不是 NaN 或 Inf）
    all_finite = all(torch.isfinite(g).all().item() for g in grad_history)
    
    results = {
        "所有梯度有限": all_finite,
        "梯度无 NaN": all(not torch.isnan(g).any().item() for g in grad_history),
        "梯度无 Inf": all(not torch.isinf(g).any().item() for g in grad_history),
    }
    
    for check, passed in results.items():
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"  {check}: {status}")
    
    return all(results.values())


def test_cuda_consistency():
    """
    测试 5: CUDA 一致性
    验证 CPU 和 GPU 结果是否一致
    """
    print("\n" + "="*60)
    print("测试 5: CUDA 一致性")
    print("="*60)
    
    if not torch.cuda.is_available():
        print("  ⚠️ CUDA 不可用，跳过此测试")
        return True
    
    # 在 CPU 上创建数据，然后复制到 GPU（确保数值完全一致）
    indices_cpu = torch.tensor([[0, 0, 1, 1, 2, 2, 3, 3], 
                                 [0, 1, 2, 3, 0, 1, 2, 3]])
    values_cpu_data = torch.randn(8)
    values_cpu = values_cpu_data.clone().requires_grad_(True)
    values_gpu = values_cpu_data.clone().cuda().requires_grad_(True)
    size = (4, 4)
    
    # 相同输入
    x_cpu_data = torch.randn(8, 4)
    x_cpu = x_cpu_data.clone()
    x_gpu = x_cpu_data.clone().cuda()
    
    # CPU 前向/反向
    sparse_cpu = torch.sparse_coo_tensor(indices_cpu, values_cpu, size)
    output_cpu = torch.sparse.mm(sparse_cpu, x_cpu.T).T
    loss_cpu = output_cpu.sum()
    loss_cpu.backward()
    
    # GPU 前向/反向
    indices_gpu = indices_cpu.cuda()
    sparse_gpu = torch.sparse_coo_tensor(indices_gpu, values_gpu, size)
    output_gpu = torch.sparse.mm(sparse_gpu, x_gpu.T).T
    loss_gpu = output_gpu.sum()
    loss_gpu.backward()
    
    # 比较
    output_match = torch.allclose(output_cpu, output_gpu.cpu(), atol=ATOL)
    grad_match = torch.allclose(values_cpu.grad, values_gpu.grad.cpu(), atol=ATOL)
    
    results = {
        "输出 CPU/GPU 一致": output_match,
        "梯度 CPU/GPU 一致": grad_match,
    }
    
    for check, passed in results.items():
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"  {check}: {status}")
    
    if not output_match:
        diff = (output_cpu - output_gpu.cpu()).abs().max().item()
        print(f"  输出最大差异: {diff:.2e}")
    
    if not grad_match:
        diff = (values_cpu.grad - values_gpu.grad.cpu()).abs().max().item()
        print(f"  梯度最大差异: {diff:.2e}")
    
    return all(results.values())


def test_different_sparsity_levels():
    """
    测试 6: 不同稀疏度下的梯度正确性
    """
    print("\n" + "="*60)
    print("测试 6: 不同稀疏度下的梯度正确性")
    print("="*60)
    
    sparsities = [0.0, 0.3, 0.5, 0.7, 0.9]
    results = {}
    
    for sparsity in sparsities:
        # 创建稀疏权重
        indices, values, size = create_sparse_weight(8, 8, sparsity=sparsity)
        
        # 创建等效稠密矩阵
        sparse_w = torch.sparse_coo_tensor(indices, values, size)
        dense_w = sparse_w.to_dense().detach().requires_grad_(True)
        
        # 输入
        x = torch.randn(4, 8)
        
        # 稀疏前向/反向
        sparse_out = torch.sparse.mm(sparse_w, x.T).T
        sparse_loss = sparse_out.pow(2).sum()
        sparse_loss.backward()
        
        # 稠密前向/反向
        dense_out = (dense_w @ x.T).T
        dense_loss = dense_out.pow(2).sum()
        dense_loss.backward()
        
        # 比较
        dense_grad_at_indices = dense_w.grad[indices[0], indices[1]]
        is_close = torch.allclose(values.grad, dense_grad_at_indices, atol=ATOL, rtol=RTOL)
        
        results[f"稀疏度 {sparsity:.0%}"] = is_close
        
        status = "✅ PASS" if is_close else "❌ FAIL"
        nnz = values.numel()
        print(f"  稀疏度 {sparsity:.0%} (nnz={nnz:3d}): {status}")
    
    return all(results.values())


def test_gradient_accumulation():
    """
    测试 7: 梯度累积
    验证 retain_graph=True 时梯度是否正确累积
    """
    print("\n" + "="*60)
    print("测试 7: 梯度累积 (Gradient Accumulation)")
    print("="*60)
    
    indices, values, size = create_sparse_weight(4, 4, sparsity=0.0)
    
    sparse_w = torch.sparse_coo_tensor(indices, values, size)
    x1 = torch.randn(4, 4)
    x2 = torch.randn(4, 4)
    
    # 第一次前向/反向
    out1 = torch.sparse.mm(sparse_w, x1.T).T
    loss1 = out1.sum()
    loss1.backward(retain_graph=True)
    grad_after_first = values.grad.clone()
    
    # 第二次前向/反向 (不清零梯度)
    out2 = torch.sparse.mm(sparse_w, x2.T).T
    loss2 = out2.sum()
    loss2.backward()
    grad_after_second = values.grad.clone()
    
    # 验证梯度已累积
    grad_increased = (grad_after_second.abs() > grad_after_first.abs()).any().item() or \
                     not torch.allclose(grad_after_first, grad_after_second)
    
    results = {
        "第一次梯度非零": grad_after_first.abs().sum().item() > 0,
        "梯度已累积": grad_increased,
        "累积后梯度有限": torch.isfinite(grad_after_second).all().item(),
    }
    
    for check, passed in results.items():
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"  {check}: {status}")
    
    return all(results.values())


def test_coalesce_effect():
    """
    测试 8: coalesce() 对梯度的影响
    验证 coalesce() 是否影响梯度计算
    """
    print("\n" + "="*60)
    print("测试 8: coalesce() 对梯度的影响")
    print("="*60)
    
    # 创建带重复索引的稀疏张量（未 coalesce）
    indices = torch.tensor([[0, 0, 0, 1], [0, 0, 1, 0]])  # (0,0) 重复
    values1 = torch.tensor([1.0, 2.0, 3.0, 4.0], requires_grad=True)
    size = (2, 2)
    
    # 不 coalesce
    sparse_raw = torch.sparse_coo_tensor(indices, values1, size)
    
    # coalesce
    values2 = torch.tensor([1.0, 2.0, 3.0, 4.0], requires_grad=True)
    sparse_coalesced = torch.sparse_coo_tensor(indices, values2, size).coalesce()
    
    x = torch.randn(4, 2)
    
    # 前向
    out_raw = torch.sparse.mm(sparse_raw, x.T).T
    out_coalesced = torch.sparse.mm(sparse_coalesced, x.T).T
    
    # 输出应该相同（coalesce 合并了重复索引）
    outputs_match = torch.allclose(out_raw, out_coalesced, atol=ATOL)
    
    # 反向
    out_raw.sum().backward()
    out_coalesced.sum().backward()
    
    # 梯度维度可能不同（coalesce 后索引数量变化）
    raw_grad_shape = values1.grad.shape if values1.grad is not None else None
    coalesced_grad_shape = values2.grad.shape if values2.grad is not None else None
    
    results = {
        "输出数值一致": outputs_match,
        "raw 梯度存在": values1.grad is not None,
        "coalesced 梯度存在": values2.grad is not None,
    }
    
    for check, passed in results.items():
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"  {check}: {status}")
    
    print(f"\n  ⚠️ 注意: coalesce 前后梯度形状可能不同")
    print(f"  raw grad shape: {raw_grad_shape}")
    print(f"  coalesced grad shape: {coalesced_grad_shape}")
    print(f"  raw values: {values1.data}")
    print(f"  coalesced 后的 values: {sparse_coalesced.values()}")
    
    return all(results.values())


def run_performance_benchmark():
    """
    性能基准测试: Sparse vs Dense
    """
    print("\n" + "="*60)
    print("性能基准测试: Sparse vs Dense 前向+反向")
    print("="*60)
    
    configs = [
        (128, 784, 0.5),
        (128, 784, 0.9),
        (256, 1024, 0.5),
        (256, 1024, 0.9),
    ]
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"  设备: {device}")
    
    results = []
    
    for out_f, in_f, sparsity in configs:
        # 创建数据 (indices 作为 buffer，values 作为可训练参数)
        indices, values_data, size = create_sparse_weight(out_f, in_f, sparsity, device)
        indices = indices.detach()  # indices 不需要梯度
        
        # 创建稠密权重用于对比
        dense_w_data = torch.sparse_coo_tensor(indices, values_data.detach(), size).to_dense()
        
        x = torch.randn(32, in_f, device=device)
        
        # 预热 (每次创建新的 values 张量)
        for _ in range(5):
            values = values_data.detach().clone().requires_grad_(True)
            sparse_w = torch.sparse_coo_tensor(indices, values, size)
            out = torch.sparse.mm(sparse_w, x.T).T
            out.sum().backward()
        
        if device == 'cuda':
            torch.cuda.synchronize()
        
        # 稀疏计时 (每次迭代创建新的计算图)
        n_iters = 50
        start = time.time()
        for _ in range(n_iters):
            values = values_data.detach().clone().requires_grad_(True)
            sparse_w = torch.sparse_coo_tensor(indices, values, size)
            out = torch.sparse.mm(sparse_w, x.T).T
            out.sum().backward()
        if device == 'cuda':
            torch.cuda.synchronize()
        sparse_time = (time.time() - start) / n_iters * 1000
        
        # 稠密计时
        start = time.time()
        for _ in range(n_iters):
            dense_w = dense_w_data.detach().clone().requires_grad_(True)
            out = (dense_w @ x.T).T
            out.sum().backward()
        if device == 'cuda':
            torch.cuda.synchronize()
        dense_time = (time.time() - start) / n_iters * 1000
        
        speedup = dense_time / sparse_time
        nnz = values_data.numel()
        
        results.append({
            'size': f'{out_f}x{in_f}',
            'sparsity': sparsity,
            'nnz': nnz,
            'sparse_ms': sparse_time,
            'dense_ms': dense_time,
            'speedup': speedup,
        })
        
        print(f"  {out_f}x{in_f}, 稀疏度={sparsity:.0%}: "
              f"sparse={sparse_time:.3f}ms, dense={dense_time:.3f}ms, "
              f"加速比={speedup:.2f}x")
    
    return results


def main():
    """运行所有测试"""
    print("\n" + "#"*60)
    print("#  PyTorch 稀疏张量 Autograd 验证测试套件")
    print("#  Phase 1.1 - LNN 连接级物理剪枝方案")
    print("#"*60)
    
    all_passed = True
    test_results = {}
    
    # 运行所有测试
    tests = [
        ("基本梯度传播", test_basic_gradient_propagation),
        ("梯度数值一致性", test_gradient_numerical_consistency),
        ("SparseLifeLinear 模拟", test_sparse_linear_layer_simulation),
        ("多次反向传播稳定性", test_multiple_backward_passes),
        ("CUDA 一致性", test_cuda_consistency),
        ("不同稀疏度", test_different_sparsity_levels),
        ("梯度累积", test_gradient_accumulation),
        ("coalesce 效果", test_coalesce_effect),
    ]
    
    for name, test_fn in tests:
        try:
            passed = test_fn()
            test_results[name] = passed
            all_passed = all_passed and passed
        except Exception as e:
            print(f"  ❌ 测试异常: {e}")
            test_results[name] = False
            all_passed = False
    
    # 性能基准
    print("\n")
    run_performance_benchmark()
    
    # 总结
    print("\n" + "="*60)
    print("测试总结")
    print("="*60)
    
    for name, passed in test_results.items():
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"  {name}: {status}")
    
    print("\n" + "-"*60)
    if all_passed:
        print("🎉 所有测试通过！PyTorch 稀疏张量的 autograd 功能验证成功。")
        print("   可以继续进行 Phase 1.2 的性能基准测试。")
    else:
        print("⚠️ 部分测试未通过，请检查上述失败项。")
    print("-"*60)
    
    return all_passed


if __name__ == "__main__":
    main()

