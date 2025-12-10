"""
自适应进化调度器 (Adaptive Evolution Scheduler)

实现三阶段进化策略和熵门控机制。

参考文档：《LNN 高级优化策略 v2.4》第 3 章
"""

import math
import numpy as np
from typing import Dict, Optional, List


class AdaptiveEvolutionScheduler:
    """
    自适应进化调度器
    
    三阶段策略：
    1. 探索期（Exploration）：高手术率，频繁变动
    2. 收敛期（Convergence）：余弦退火至低手术率
    3. 精调期（Fine-tuning）：熵门控，极低频维护
    """
    
    def __init__(
        self,
        total_epochs: int,
        base_prune_rate: float = 0.1,
        base_grow_rate: float = 0.1,
        explore_phase_ratio: float = 0.3,
        finetune_phase_ratio: float = 0.8,
        min_rate: float = 0.05,
        finetune_rate: float = 0.03,
        entropy_gate_threshold: float = 1.2,
        base_surgery_interval: int = 100
    ):
        """
        Args:
            total_epochs: 总训练轮数
            base_prune_rate: 基础剪枝率
            base_grow_rate: 基础生长率
            explore_phase_ratio: 探索期占比
            finetune_phase_ratio: 精调期开始点
            min_rate: 收敛期的最小手术率
            finetune_rate: 精调期的手术率
            entropy_gate_threshold: 精调期熵门控阈值倍数
            base_surgery_interval: 基础手术间隔（步数）
        """
        self.total_epochs = total_epochs
        self.base_prune = base_prune_rate
        self.base_grow = base_grow_rate
        self.explore_end = int(explore_phase_ratio * total_epochs)
        self.converge_end = int(finetune_phase_ratio * total_epochs)
        self.min_rate = min_rate
        self.finetune_rate = finetune_rate
        self.entropy_threshold = entropy_gate_threshold
        self.base_interval = base_surgery_interval
        
        # 记录历史
        self.entropy_history: List[float] = []
        self.target_entropy: Optional[float] = None
        
        # 统计
        self.current_phase = 'exploration'
        self.phase_history: List[str] = []
    
    def get_rates(
        self, 
        epoch: int, 
        current_entropy: Optional[float] = None
    ) -> Dict[str, any]:
        """
        根据当前 epoch 和熵返回手术配置
        
        Args:
            epoch: 当前 epoch
            current_entropy: 当前 Fisher 信息熵
        
        Returns:
            Dict with keys: 'prune_rate', 'grow_rate', 'surgery_interval', 'phase'
        """
        # 记录熵历史
        if current_entropy is not None:
            self.entropy_history.append(current_entropy)
        
        # 阶段 1: 探索期
        if epoch < self.explore_end:
            self.current_phase = 'exploration'
            config = {
                'prune_rate': self.base_prune * 1.5,  # 高剪枝率
                'grow_rate': self.base_grow * 1.5,    # 高生长率
                'surgery_interval': self.base_interval,
                'phase': 'exploration',
                'description': '探索期 - 快速拓扑搜索'
            }
        
        # 阶段 2: 收敛期（余弦退火）
        elif epoch < self.converge_end:
            self.current_phase = 'convergence'
            
            # 归一化时间 t ∈ [0, 1]
            t_norm = (epoch - self.explore_end) / (self.converge_end - self.explore_end)
            
            # 余弦退火因子
            cosine_factor = 0.5 * (1 + math.cos(math.pi * t_norm))
            
            prune_rate = self.min_rate + (self.base_prune - self.min_rate) * cosine_factor
            grow_rate = self.min_rate + (self.base_grow - self.min_rate) * cosine_factor
            
            # 手术间隔也逐渐增加（降低频率）
            surgery_interval = int(self.base_interval + self.base_interval * (1 - cosine_factor))
            
            config = {
                'prune_rate': prune_rate,
                'grow_rate': grow_rate,
                'surgery_interval': surgery_interval,
                'phase': 'convergence',
                'cosine_factor': cosine_factor,
                'description': f'收敛期 - 余弦退火中 (因子={cosine_factor:.3f})'
            }
        
        # 阶段 3: 精调期（熵门控）
        else:
            self.current_phase = 'finetuning'
            
            # 第一次进入精调期时，设定目标熵
            if self.target_entropy is None and len(self.entropy_history) >= 10:
                self.target_entropy = np.mean(self.entropy_history[-10:])
                print(f"[Scheduler] Entering fine-tuning phase. Target entropy: {self.target_entropy:.4f}")
            
            # 熵门控逻辑
            should_prune = False
            if current_entropy is not None and self.target_entropy is not None:
                if current_entropy > self.entropy_threshold * self.target_entropy:
                    should_prune = True
            
            if should_prune:
                config = {
                    'prune_rate': self.finetune_rate,
                    'grow_rate': 0.0,  # 禁止生长
                    'surgery_interval': 500,  # 极低频
                    'phase': 'finetuning_active',
                    'entropy_status': f'高 ({current_entropy:.4f} > {self.entropy_threshold * self.target_entropy:.4f})',
                    'description': '精调期 - 熵过高，触发维护性剪枝'
                }
            else:
                config = {
                    'prune_rate': 0.0,
                    'grow_rate': 0.0,
                    'surgery_interval': float('inf'),  # 事实上停止手术
                    'phase': 'finetuning_frozen',
                    'entropy_status': '健康' if current_entropy else 'N/A',
                    'description': '精调期 - 拓扑已优化，停止手术'
                }
        
        self.phase_history.append(self.current_phase)
        return config
    
    def get_phase_statistics(self) -> Dict[str, any]:
        """
        获取各阶段统计信息
        
        Returns:
            Dict with keys: 'current_phase', 'phase_distribution', 'entropy_stats'
        """
        from collections import Counter
        
        phase_counts = Counter(self.phase_history)
        total = len(self.phase_history)
        
        stats = {
            'current_phase': self.current_phase,
            'total_updates': total,
            'phase_distribution': {
                phase: count / total if total > 0 else 0.0
                for phase, count in phase_counts.items()
            }
        }
        
        if self.entropy_history:
            stats['entropy_stats'] = {
                'current': self.entropy_history[-1] if self.entropy_history else 0.0,
                'mean': np.mean(self.entropy_history),
                'std': np.std(self.entropy_history),
                'min': np.min(self.entropy_history),
                'max': np.max(self.entropy_history),
                'target': self.target_entropy
            }
        
        return stats
    
    def plot_schedule(self, save_path: Optional[str] = None):
        """
        可视化衰减策略
        
        Args:
            save_path: 保存路径（如果提供）
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            print("Warning: matplotlib not installed. Cannot plot schedule.")
            return
        
        epochs = np.arange(self.total_epochs)
        prune_rates = []
        grow_rates = []
        
        # 模拟整个训练过程
        dummy_entropy = 5.0  # 假设熵值
        for epoch in epochs:
            config = self.get_rates(epoch, dummy_entropy)
            prune_rates.append(config['prune_rate'])
            grow_rates.append(config['grow_rate'])
        
        # 恢复状态
        self.entropy_history = self.entropy_history[-self.total_epochs:] if self.entropy_history else []
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
        
        # 上图：剪枝率和生长率
        ax1.plot(epochs, prune_rates, label='Prune Rate', linewidth=2, color='red')
        ax1.plot(epochs, grow_rates, label='Grow Rate', linewidth=2, color='green')
        
        # 标记阶段分界线
        ax1.axvline(self.explore_end, color='gray', linestyle='--', alpha=0.5, label='Exploration End')
        ax1.axvline(self.converge_end, color='gray', linestyle='-.', alpha=0.5, label='Convergence End')
        
        # 添加阶段标注
        ax1.text(self.explore_end / 2, ax1.get_ylim()[1] * 0.9, 
                'Exploration', ha='center', fontsize=10, alpha=0.7)
        ax1.text((self.explore_end + self.converge_end) / 2, ax1.get_ylim()[1] * 0.9,
                'Convergence\n(Cosine Annealing)', ha='center', fontsize=10, alpha=0.7)
        ax1.text((self.converge_end + self.total_epochs) / 2, ax1.get_ylim()[1] * 0.9,
                'Fine-tuning\n(Entropy Gating)', ha='center', fontsize=10, alpha=0.7)
        
        ax1.set_ylabel('Surgery Rate')
        ax1.set_title('Adaptive Evolution Schedule - Three-Phase Strategy')
        ax1.legend(loc='upper right')
        ax1.grid(True, alpha=0.3)
        
        # 下图：熵演化（如果有历史数据）
        if self.entropy_history:
            ax2.plot(self.entropy_history, linewidth=2, color='blue', label='Fisher Entropy')
            if self.target_entropy is not None:
                ax2.axhline(self.target_entropy, color='orange', linestyle='--', 
                          label=f'Target Entropy ({self.target_entropy:.2f})')
                ax2.axhline(self.entropy_threshold * self.target_entropy, 
                          color='red', linestyle=':', alpha=0.5,
                          label=f'Gate Threshold ({self.entropy_threshold}x)')
            ax2.set_ylabel('Entropy')
            ax2.set_xlabel('Epoch')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
        else:
            ax2.text(0.5, 0.5, 'No entropy history available', 
                    transform=ax2.transAxes, ha='center', va='center',
                    fontsize=12, alpha=0.5)
            ax2.set_xlabel('Epoch')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Schedule plot saved to {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    def print_report(self):
        """打印调度器报告"""
        stats = self.get_phase_statistics()
        
        print("\n" + "="*60)
        print("自适应进化调度器报告 (Evolution Scheduler Report)")
        print("="*60)
        print(f"总训练轮数: {self.total_epochs}")
        print(f"当前阶段: {self.current_phase.upper()}")
        print(f"\n阶段划分:")
        print(f"  探索期: Epoch 0 - {self.explore_end}")
        print(f"  收敛期: Epoch {self.explore_end} - {self.converge_end}")
        print(f"  精调期: Epoch {self.converge_end} - {self.total_epochs}")
        
        if stats.get('entropy_stats'):
            e_stats = stats['entropy_stats']
            print(f"\n熵统计:")
            print(f"  当前值: {e_stats['current']:.4f}")
            print(f"  平均值: {e_stats['mean']:.4f}")
            print(f"  标准差: {e_stats['std']:.4f}")
            print(f"  范围: [{e_stats['min']:.4f}, {e_stats['max']:.4f}]")
            if e_stats['target']:
                print(f"  目标值: {e_stats['target']:.4f}")
        
        print("="*60 + "\n")
    
    def should_perform_surgery(self, step: int, config: Dict) -> bool:
        """
        判断当前步是否应该执行手术
        
        Args:
            step: 当前全局步数
            config: 从 get_rates() 获取的配置
        
        Returns:
            bool: 是否应该执行手术
        """
        interval = config.get('surgery_interval', self.base_interval)
        
        if interval == float('inf'):
            return False
        
        return (step % interval == 0) and (config['prune_rate'] > 0 or config['grow_rate'] > 0)

