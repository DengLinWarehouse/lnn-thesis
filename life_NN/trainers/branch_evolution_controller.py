"""
分支进化控制器(Branch Evolution Controller)

协调分支进化的完整流程：生长、死亡、主干接管。

核心职责：
1. 定期触发分支进化检查
2. 更新所有分支的生命值
3. 检测并执行分支死亡
4. 检测并执行分支生长
5. 检测并执行主干接管
6. 记录进化历史

作者：DengLinWarehouse
创建日期：2025-10-09
版本：1.0
技术依据：§7.2.3 分支进化机制
"""

import torch
import torch.nn as nn
import sys
import os
import uuid
from typing import Dict, Any, Optional, List, Tuple
from dataclasses import dataclass, field
from datetime import datetime

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from life_NN.models.branch_module import BranchModule, BranchConfig
from life_NN.utils.branch_manager import BranchManager
from life_NN.utils.branch_factory import BranchFactory, create_branch_from_config
from life_NN.utils.layer_health_monitor import LayerHealthMonitor
from life_NN.utils.network_metrics_collector import NetworkMetricsCollector


@dataclass
class EvolutionEvent:
    """进化事件记录"""
    step: int
    event_type: str  # 'growth', 'death', 'takeover'
    branch_id: str
    connection_layer_idx: Optional[int] = None
    reasons: List[str] = field(default_factory=list)
    timestamp: str = field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    extra_info: Dict[str, Any] = field(default_factory=dict)


class BranchEvolutionController:
    """
    分支进化控制器
    
    用法示例：
        >>> controller = BranchEvolutionController(
        ...     model=model,
        ...     branch_manager=manager,
        ...     evolution_params=evolution_params
        ... )
        >>> # 在训练循环中
        >>> if step % evolution_interval == 0:
        ...     controller.check_and_evolve(step, loss, accuracy)
    """
    
    def __init__(self,
                 model: nn.Module,
                 branch_manager: BranchManager,
                 branch_factory: BranchFactory,
                 evolution_params: Dict[str, Any],
                 optimizer: Optional[torch.optim.Optimizer] = None,
                 device: str = 'cpu'):
        """
        初始化控制器
        
        参数：
            model: 主网络模型（应该是BranchAwareLifeSequential或包含它）
            branch_manager: 分支管理器
            branch_factory: 分支工厂
            evolution_params: 进化参数（来自配置）
            optimizer: 优化器（用于注册新分支参数）
            device: 设备
        """
        self.model = model
        self.branch_manager = branch_manager
        self.branch_factory = branch_factory
        self.evolution_params = evolution_params
        self.optimizer = optimizer
        self.device = device
        
        # 初始化监控器
        self.layer_health_monitor = LayerHealthMonitor(
            model=model,
            window_size=10,
            gradient_vanishing_threshold=1e-5,
            gradient_exploding_threshold=10.0,
            bottleneck_threshold=0.3,
            saturation_threshold=0.95
        )
        self.network_metrics_collector = NetworkMetricsCollector(
            window_size=10,
            stagnation_threshold=1e-4,
            stagnation_steps=50  # 使用固定值，配置中没有这个字段
        )
        
        # 进化历史
        self.evolution_history: List[EvolutionEvent] = []
        self.last_check_step = 0
        
        # 统计信息
        self.stats = {
            'total_growths': 0,
            'total_deaths': 0,
            'total_takeovers': 0,
            'growth_failures': 0,
            'death_failures': 0,
        }
    
    def check_and_evolve(self, 
                        step: int, 
                        loss: float, 
                        accuracy: Optional[float] = None) -> Dict[str, Any]:
        """
        检查并执行分支进化
        
        这是主要的入口函数，协调整个进化流程。
        
        参数：
            step: 当前训练步数
            loss: 当前损失值
            accuracy: 当前准确率（可选）
        
        返回：
            Dict: 进化结果统计
                - evolved: 是否发生进化
                - events: 进化事件列表
                - stats: 更新后的统计信息
        """
        # 推进分支管理器步数
        self.branch_manager.step()
        
        # 更新网络指标
        self.network_metrics_collector.update(loss, accuracy)
        
        # 检查是否需要进化检查
        evolution_interval = self.evolution_params['evolution_interval']
        if step - self.last_check_step < evolution_interval:
            return {'evolved': False, 'events': [], 'stats': self.stats}
        
        print(f"\n[分支进化检查] Step {step}")
        print("=" * 60)
        
        self.last_check_step = step
        events = []
        
        # 1. 更新所有分支的生命值
        self._update_all_branch_life_values(step)
        
        # 2. 检查并执行分支死亡
        death_events = self._check_and_execute_deaths(step)
        events.extend(death_events)
        
        # 3. 检查并执行分支生长
        growth_events = self._check_and_execute_growths(step)
        events.extend(growth_events)
        
        # 4. 检查并执行主干接管
        takeover_events = self._check_and_execute_takeover(step)
        events.extend(takeover_events)
        
        # 5. 记录进化历史
        self.evolution_history.extend(events)
        
        print("=" * 60)
        print(f"[进化总结] 生长{len([e for e in events if e.event_type=='growth'])}个, "
              f"死亡{len([e for e in events if e.event_type=='death'])}个, "
              f"接管{len([e for e in events if e.event_type=='takeover'])}次")
        print("=" * 60)
        
        return {
            'evolved': len(events) > 0,
            'events': events,
            'stats': self.stats
        }
    
    def _update_all_branch_life_values(self, step: int) -> None:
        """
        更新所有分支的生命值
        
        参数：
            step: 当前步数
        """
        all_branches = self.branch_manager.get_all_branches()
        
        if not all_branches:
            return
        
        print(f"\n[生命值更新] 更新{len(all_branches)}个分支...")
        
        for branch in all_branches:
            if not branch.is_alive:
                continue
            
            # 获取竞争分支（同一层的其他分支）
            layer_idx = branch.connection_layer_idx
            competing_branches = [
                b for b in all_branches 
                if b.connection_layer_idx == layer_idx and b.branch_id != branch.branch_id
            ]
            
            # 更新生命值
            old_life = branch.life_value.item()
            new_life = branch.update_life_value(competing_branches, step)
            
            print(f"  - {branch.branch_id}: {old_life:.3f} -> {new_life:.3f}")
    
    def _check_and_execute_deaths(self, step: int) -> List[EvolutionEvent]:
        """
        检查并执行分支死亡
        
        参数：
            step: 当前步数
        
        返回：
            List[EvolutionEvent]: 死亡事件列表
        """
        death_triggers = self.evolution_params['death_triggers']
        
        # 检查死亡候选
        candidates = self.branch_manager.check_death_candidates()
        
        if not candidates:
            return []
        
        print(f"\n[死亡检查] 发现{len(candidates)}个死亡候选...")
        
        events = []
        
        for branch_id, reasons in candidates:
            # 注销分支
            success = self.branch_manager.unregister_branch(branch_id)
            
            if success:
                event = EvolutionEvent(
                    step=step,
                    event_type='death',
                    branch_id=branch_id,
                    reasons=reasons
                )
                events.append(event)
                self.stats['total_deaths'] += 1
                print(f"  ✓ 分支死亡: {branch_id}")
                print(f"    原因: {', '.join(reasons)}")
            else:
                self.stats['death_failures'] += 1
                print(f"  ✗ 分支注销失败: {branch_id}")
        
        return events
    
    def _check_and_execute_growths(self, step: int) -> List[EvolutionEvent]:
        """
        检查并执行分支生长
        
        参数：
            step: 当前步数
        
        返回：
            List[EvolutionEvent]: 生长事件列表
        """
        # 收集层健康信息
        layer_health = self.layer_health_monitor.get_layer_health_report()
        
        # 收集网络指标
        network_metrics = self.network_metrics_collector.get_network_metrics()
        
        # 检查生长机会
        opportunities = self.branch_manager.check_growth_opportunities(
            network_metrics, layer_health
        )
        
        if not opportunities:
            return []
        
        print(f"\n[生长检查] 发现{len(opportunities)}个生长机会...")
        
        events = []
        
        for opportunity in opportunities:
            try:
                # 获取连接层的输入形状
                layer_idx = opportunity['connection_layer_idx']
                input_shape = self._get_layer_input_shape(layer_idx)
                
                # 创建分支配置（每次创建新的配置副本）
                from life_NN.utils.branch_config_parser import load_branch_config_from_master
                from dataclasses import replace
                base_config = load_branch_config_from_master()
                
                # 为新分支生成唯一ID
                unique_branch_id = f"branch_{layer_idx}_{uuid.uuid4().hex[:8]}"
                branch_config = replace(base_config, branch_id=unique_branch_id)
                
                # 创建分支
                branch = self.branch_factory.create_branch_from_opportunity(
                    opportunity, input_shape, branch_config, self.device
                )
                
                # 注册分支
                success = self.branch_manager.register_branch(branch, layer_idx)
                
                if success:
                    # 将分支参数添加到优化器
                    if self.optimizer is not None:
                        self.optimizer.add_param_group({
                            'params': branch.parameters(),
                            'lr': self.optimizer.param_groups[0]['lr']
                        })
                    
                    event = EvolutionEvent(
                        step=step,
                        event_type='growth',
                        branch_id=branch.branch_id,
                        connection_layer_idx=layer_idx,
                        reasons=opportunity['reasons'],
                        extra_info={
                            'urgency': opportunity['urgency'],
                            'structure_type': opportunity['suggested_structure'].get('structure_type', 'auto')
                        }
                    )
                    events.append(event)
                    self.stats['total_growths'] += 1
                    print(f"  ✓ 分支生长: {branch.branch_id} @ Layer {layer_idx}")
                    print(f"    原因: {', '.join(opportunity['reasons'])}")
                    print(f"    紧急度: {opportunity['urgency']:.2f}")
                else:
                    self.stats['growth_failures'] += 1
                    print(f"  ✗ 分支注册失败 @ Layer {layer_idx}")
                    
            except Exception as e:
                self.stats['growth_failures'] += 1
                print(f"  ✗ 分支创建失败: {e}")
        
        return events
    
    def _check_and_execute_takeover(self, step: int) -> List[EvolutionEvent]:
        """
        检查并执行主干接管
        
        参数：
            step: 当前步数
        
        返回：
            List[EvolutionEvent]: 接管事件列表
        """
        takeover_config = self.evolution_params['takeover']
        
        if not takeover_config['enabled']:
            return []
        
        # 检查主干接管
        best_branch_id = self.branch_manager.check_mainnet_takeover()
        
        if best_branch_id is None:
            return []
        
        print(f"\n[主干接管] 分支 {best_branch_id} 准备接管主干...")
        
        # 执行接管
        success = self.branch_manager.execute_takeover(best_branch_id, self.optimizer)
        
        events = []
        
        if success:
            event = EvolutionEvent(
                step=step,
                event_type='takeover',
                branch_id=best_branch_id,
                reasons=['主干健康度低', '分支表现优秀']
            )
            events.append(event)
            self.stats['total_takeovers'] += 1
            print(f"  ✓ 主干接管成功: {best_branch_id}")
        else:
            print(f"  ✗ 主干接管失败: {best_branch_id}")
        
        return events
    
    def _get_layer_input_shape(self, layer_idx: int) -> Tuple[int, ...]:
        """
        获取指定层的输入形状
        
        参数：
            layer_idx: 层索引
        
        返回：
            Tuple: 输入形状（不包括batch维度）
        """
        # 这是一个简化的实现，实际可能需要根据模型结构动态获取
        # 这里假设模型有一个方法可以获取层信息
        
        try:
            # 尝试从model获取层信息
            if hasattr(self.model, 'get_layer_output_shape'):
                return self.model.get_layer_output_shape(layer_idx)
            
            # 否则使用默认值
            # 对于Conv层，假设是 (C, H, W)
            # 对于Linear层，假设是 (features,)
            
            # 这里需要根据实际模型结构实现
            # 暂时返回一个合理的默认值
            return (128, 16, 16)  # 假设是Conv层
            
        except Exception:
            # 默认返回一个合理的形状
            return (128, 16, 16)
    
    def get_evolution_summary(self) -> Dict[str, Any]:
        """
        获取进化历史总结
        
        返回：
            Dict: 总结信息
        """
        growth_events = [e for e in self.evolution_history if e.event_type == 'growth']
        death_events = [e for e in self.evolution_history if e.event_type == 'death']
        takeover_events = [e for e in self.evolution_history if e.event_type == 'takeover']
        
        return {
            'total_events': len(self.evolution_history),
            'growths': len(growth_events),
            'deaths': len(death_events),
            'takeovers': len(takeover_events),
            'growth_success_rate': self.stats['total_growths'] / max(1, self.stats['total_growths'] + self.stats['growth_failures']),
            'death_success_rate': self.stats['total_deaths'] / max(1, self.stats['total_deaths'] + self.stats['death_failures']),
            'current_branches': len(self.branch_manager.get_alive_branches()),
            'stats': self.stats,
            'recent_events': self.evolution_history[-10:] if len(self.evolution_history) > 10 else self.evolution_history,
        }
    
    def save_evolution_log(self, filepath: str) -> None:
        """
        保存进化日志到文件
        
        参数：
            filepath: 文件路径
        """
        import json
        
        log_data = {
            'summary': self.get_evolution_summary(),
            'events': [
                {
                    'step': e.step,
                    'type': e.event_type,
                    'branch_id': e.branch_id,
                    'connection_layer_idx': e.connection_layer_idx,
                    'reasons': e.reasons,
                    'timestamp': e.timestamp,
                    'extra_info': e.extra_info,
                }
                for e in self.evolution_history
            ]
        }
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(log_data, f, indent=2, ensure_ascii=False)
        
        print(f"进化日志已保存到: {filepath}")


if __name__ == "__main__":
    print("=" * 70)
    print("分支进化控制器 - 组件测试")
    print("=" * 70)
    print("\n此模块需要在完整的训练环境中测试。")
    print("请参考 train_with_branch_evolution.py 中的使用示例。")
    print("=" * 70)

