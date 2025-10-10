"""
分支管理器(BranchManager) - 生命神经网络分支生命周期管理核心

功能：
- 分支注册/注销管理
- 生长机会检测（信息瓶颈、梯度异常等）
- 死亡候选检测（生命值耗尽、冗余度过高等）
- 主干接管机制（最优分支替换主干）
- 优化器状态迁移
- 冷却期管理

作者：DengLinWarehouse
创建日期：2025-10-09
版本：1.0 - 基于生命神经网络技术文档3.0第7.2节
技术依据：§7.2.3-B 生长/死亡决策算法 + §7.2.3-D 主干接管机制
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple, Any
import gc
import copy
from life_NN.models.branch_module import BranchModule


class BranchManager:
    """
    分支生命周期管理器
    
    核心职责：
    1. 分支注册/注销
    2. 生长/死亡决策
    3. 主干接管机制
    4. 分支间竞争协调
    5. 状态持久化
    
    参数：
        max_branches (int): 最大分支数量，默认5
        growth_cooldown (int): 生长冷却期（步数），默认200
        death_cooldown (int): 死亡冷却期（步数），默认100
        enable_takeover (bool): 是否启用主干接管，默认True
        takeover_health_threshold (float): 主干健康度阈值，默认0.3
        takeover_advantage_margin (float): 接管优势边际，默认0.15
    
    属性：
        branches (Dict[str, BranchModule]): 分支注册表，key为branch_id
        connection_map (Dict[int, List[str]]): 连接点映射，key为层索引，value为分支ID列表
        current_step (int): 当前训练步数
        mainnet_module (Optional[nn.Module]): 主网络模块引用
    
    示例：
        >>> manager = BranchManager(max_branches=5)
        >>> branch = BranchModule(structure=..., connection_layer_idx=3, config=...)
        >>> manager.register_branch(branch, connection_layer_idx=3)
        >>> # 定期检查生长机会
        >>> opportunities = manager.check_growth_opportunities(network_metrics, layer_health)
        >>> # 定期检查死亡候选
        >>> death_candidates = manager.check_death_candidates()
        >>> # 定期更新生命值
        >>> for branch in manager.get_alive_branches():
        ...     branch.update_life_value(manager.get_all_branches(), manager.current_step)
        >>> # 推进时间步
        >>> manager.step()
    
    技术细节：
    - 冷却期机制：防止频繁结构变化导致训练不稳定
    - 内存管理：彻底删除死亡分支的所有引用
    - 优化器状态迁移：主干接管时保留优化器动量
    """
    
    def __init__(self,
                 max_branches: int = 5,
                 growth_cooldown: int = 200,
                 death_cooldown: int = 100,
                 enable_takeover: bool = True,
                 takeover_health_threshold: float = 0.3,
                 takeover_advantage_margin: float = 0.15):
        
        # 容量配置
        self.max_branches = max_branches
        self.growth_cooldown = growth_cooldown
        self.death_cooldown = death_cooldown
        
        # 接管配置
        self.enable_takeover = enable_takeover
        self.takeover_health_threshold = takeover_health_threshold
        self.takeover_advantage_margin = takeover_advantage_margin
        
        # 分支注册表
        self.branches: Dict[str, BranchModule] = {}
        self.mainnet_module: Optional[nn.Module] = None
        
        # 连接点映射：{layer_idx: [branch_id1, branch_id2, ...]}
        self.connection_map: Dict[int, List[str]] = {}
        
        # 生命周期控制
        self.current_step = 0
        self.last_growth_step = -growth_cooldown  # 初始化为可立即生长
        self.last_death_step = -death_cooldown    # 初始化为可立即死亡
        
        # 统计信息
        self.total_grown = 0
        self.total_died = 0
        self.total_takeovers = 0
        
        # 历史记录
        self.growth_history: List[Dict[str, Any]] = []
        self.death_history: List[Dict[str, Any]] = []
        self.takeover_history: List[Dict[str, Any]] = []
    
    def register_branch(self, branch: BranchModule, connection_layer_idx: int) -> bool:
        """
        注册新分支
        
        检查容量和冷却期，如果通过则注册分支并更新连接映射。
        
        参数：
            branch (BranchModule): 要注册的分支
            connection_layer_idx (int): 连接到主网络的层索引
        
        返回：
            bool: 注册成功返回True，否则返回False
        
        拒绝原因：
        - 分支数量已达上限
        - 生长冷却期未结束
        - 分支ID已存在（冲突）
        """
        # 检查容量
        if len(self.branches) >= self.max_branches:
            print(f"[BranchManager] 注册失败：分支数量已达上限({self.max_branches})")
            return False
        
        # 检查冷却期
        if self.current_step - self.last_growth_step < self.growth_cooldown:
            remaining = self.growth_cooldown - (self.current_step - self.last_growth_step)
            print(f"[BranchManager] 注册失败：生长冷却期未结束（剩余{remaining}步）")
            return False
        
        # 检查ID冲突
        if branch.branch_id in self.branches:
            print(f"[BranchManager] 注册失败：分支ID已存在({branch.branch_id})")
            return False
        
        # 注册分支
        self.branches[branch.branch_id] = branch
        
        # 更新连接映射
        if connection_layer_idx not in self.connection_map:
            self.connection_map[connection_layer_idx] = []
        self.connection_map[connection_layer_idx].append(branch.branch_id)
        
        # 设置出生步数
        branch.birth_step = torch.tensor(self.current_step, device=branch.birth_step.device)
        self.last_growth_step = self.current_step
        
        # 统计
        self.total_grown += 1
        self.growth_history.append({
            'step': self.current_step,
            'branch_id': branch.branch_id,
            'connection_layer': connection_layer_idx
        })
        
        print(f"[BranchManager] 分支生长成功：{branch.branch_id} -> Layer {connection_layer_idx}")
        return True
    
    def unregister_branch(self, branch_id: str, force: bool = False) -> bool:
        """
        注销分支（彻底删除）
        
        执行完整的清理流程：
        1. 检查冷却期（force=True时跳过）
        2. 从连接映射中移除
        3. 删除分支对象
        4. 强制垃圾回收
        5. 清理GPU内存
        
        参数：
            branch_id (str): 分支ID
            force (bool): 是否强制注销（跳过冷却期检查）
        
        返回：
            bool: 注销成功返回True，否则返回False
        """
        if branch_id not in self.branches:
            print(f"[BranchManager] 注销失败：分支不存在({branch_id})")
            return False
        
        # 检查冷却期（除非强制）
        if not force and self.current_step - self.last_death_step < self.death_cooldown:
            remaining = self.death_cooldown - (self.current_step - self.last_death_step)
            print(f"[BranchManager] 注销失败：死亡冷却期未结束（剩余{remaining}步）")
            return False
        
        branch = self.branches[branch_id]
        connection_layer = branch.connection_layer_idx
        
        # 从连接映射中移除
        if connection_layer in self.connection_map:
            if branch_id in self.connection_map[connection_layer]:
                self.connection_map[connection_layer].remove(branch_id)
            # 如果该层没有分支了，删除映射条目
            if len(self.connection_map[connection_layer]) == 0:
                del self.connection_map[connection_layer]
        
        # 彻底删除分支对象
        del self.branches[branch_id]
        del branch
        
        # 强制垃圾回收
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        # 更新统计
        self.last_death_step = self.current_step
        self.total_died += 1
        self.death_history.append({
            'step': self.current_step,
            'branch_id': branch_id,
            'connection_layer': connection_layer
        })
        
        print(f"[BranchManager] 分支死亡：{branch_id}")
        return True
    
    def check_growth_opportunities(self, 
                                   network_metrics: Dict[str, Any],
                                   layer_health: Dict[int, Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        检查分支生长机会（参见技术文档3.0 §7.2.3-B）
        
        检测各层的健康状况，识别需要分支辅助的位置。
        
        检测指标：
        1. 信息瓶颈：互信息下降 > 阈值
        2. 梯度异常：梯度消失/爆炸
        3. 损失停滞：连续N步无改善
        4. 容量饱和：神经元存活率 > 95%
        
        参数：
            network_metrics (Dict): 全局网络指标
                - loss_stagnation (bool): 损失是否停滞
                - recent_losses (List[float]): 最近的损失值
            layer_health (Dict[int, Dict]): 各层健康信息
                - information_bottleneck (bool): 是否存在信息瓶颈
                - gradient_health (float): 梯度健康度 [0, 1]
                - neuron_survival_rate (float): 神经元存活率
        
        返回：
            List[Dict]: 生长机会列表，按紧急度排序
                - connection_layer_idx (int): 建议连接层索引
                - reasons (List[str]): 生长原因
                - urgency (float): 紧急度评分 [0, 1]
                - suggested_structure (Dict): 建议的分支结构参数
        """
        opportunities = []
        
        # 遍历所有层，检测瓶颈
        for layer_idx, health_info in layer_health.items():
            reasons = []
            urgency = 0.0
            
            # 1. 信息瓶颈检测
            if health_info.get('information_bottleneck', False):
                reasons.append('信息瓶颈')
                urgency += 0.4
            
            # 2. 梯度异常检测
            grad_health = health_info.get('gradient_health', 1.0)
            if grad_health < 0.3:
                if grad_health < 0.1:
                    reasons.append('严重梯度消失')
                    urgency += 0.5
                else:
                    reasons.append('梯度异常')
                    urgency += 0.3
            
            # 3. 容量饱和检测
            survival_rate = health_info.get('neuron_survival_rate', 0.5)
            if survival_rate > 0.95:
                reasons.append('容量饱和')
                urgency += 0.25
            
            # 4. 损失停滞检测（全局指标）
            if network_metrics.get('loss_stagnation', False):
                reasons.append('损失停滞')
                urgency += 0.2
            
            # 如果有生长理由且紧急度足够（降低阈值以捕获更多机会）
            if reasons and urgency > 0.2:
                # 建议的分支结构（基于层类型）
                layer_type = health_info.get('layer_type', 'unknown')
                suggested_structure = self._suggest_branch_structure(
                    layer_idx, layer_type, health_info
                )
                
                opportunities.append({
                    'connection_layer_idx': layer_idx,
                    'reasons': reasons,
                    'urgency': min(1.0, urgency),
                    'suggested_structure': suggested_structure
                })
        
        # 按紧急度排序（降序）
        opportunities.sort(key=lambda x: x['urgency'], reverse=True)
        
        return opportunities
    
    def _suggest_branch_structure(self, 
                                 layer_idx: int,
                                 layer_type: str,
                                 health_info: Dict) -> Dict[str, Any]:
        """
        根据层类型和健康信息建议分支结构
        
        参数：
            layer_idx: 层索引
            layer_type: 层类型（'conv' | 'linear' | 'attention' | ...）
            health_info: 层健康信息
        
        返回：
            Dict: 建议的结构参数
                - structure_type: 结构类型
                - hidden_dim_ratio: 隐藏层维度比例
                - depth: 深度（层数）
                - activation: 激活函数
        """
        # 根据层类型建议默认结构
        if layer_type == 'conv':
            return {
                'structure_type': 'conv_branch',
                'hidden_dim_ratio': 0.5,  # 隐藏层通道数为主干的50%
                'depth': 2,  # 2层卷积
                'activation': 'relu'
            }
        elif layer_type == 'linear':
            return {
                'structure_type': 'mlp_branch',
                'hidden_dim_ratio': 0.5,
                'depth': 2,
                'activation': 'relu'
            }
        else:
            # 默认MLP分支
            return {
                'structure_type': 'mlp_branch',
                'hidden_dim_ratio': 0.5,
                'depth': 2,
                'activation': 'relu'
            }
    
    def check_death_candidates(self) -> List[Tuple[str, List[str]]]:
        """
        检查死亡候选分支（参见技术文档3.0 §7.2.3-B）
        
        检查所有分支，识别需要死亡的分支。
        
        死亡条件（满足任一即触发）：
        1. 生命值耗尽：life_value < death_threshold
        2. 重要性过低：importance < 0.1 且持续N步
        3. 冗余度过高：与主干或其他分支冗余度 > 0.9
        
        返回：
            List[Tuple[str, List[str]]]: 死亡候选列表
                - 元组第一项：branch_id
                - 元组第二项：死亡原因列表
        """
        candidates = []
        
        for branch_id, branch in self.branches.items():
            should_die = False
            reasons = []
            
            # 1. 生命值耗尽
            if branch.life_value.item() < branch.config.death_threshold:
                should_die = True
                reasons.append(f'生命值耗尽({branch.life_value.item():.3f})')
            
            # 2. 重要性过低
            importance = branch.compute_importance()
            if importance < 0.1:
                should_die = True
                reasons.append(f'重要性过低({importance:.3f})')
            
            # 3. 冗余度过高（与其他分支比较）
            for other_id, other_branch in self.branches.items():
                if other_id != branch_id and other_branch.is_alive:
                    redundancy = branch._estimate_redundancy(other_branch, self.current_step)
                    if redundancy > branch.config.redundancy_threshold:
                        should_die = True
                        reasons.append(f'与{other_id}冗余度过高({redundancy:.3f})')
                        break  # 找到一个就足够了
            
            if should_die:
                candidates.append((branch_id, reasons))
        
        return candidates
    
    def check_mainnet_takeover(self) -> Optional[str]:
        """
        检查是否需要分支接管主干（参见技术文档3.0 §7.2.3-D）
        
        主干接管条件：
        1. 主干健康度 < takeover_health_threshold
        2. 存在分支综合得分显著优于主干（超过advantage_margin）
        
        综合得分 = 0.5 * importance + 0.3 * (life_value / 10) + 0.2 * shadow_accuracy
        
        返回：
            Optional[str]: 最优分支ID，如果不需要接管则返回None
        """
        if not self.enable_takeover:
            return None
        
        # 评估主干健康度
        mainnet_health = self._evaluate_mainnet_health()
        
        # 主干健康度低于阈值才考虑接管
        if mainnet_health >= self.takeover_health_threshold:
            return None
        
        # 找到最优分支
        best_branch_id = None
        best_score = mainnet_health
        
        for branch_id, branch in self.branches.items():
            if not branch.is_alive:
                continue
            
            # 计算分支综合得分
            importance = branch.compute_importance()
            life_ratio = branch.life_value.item() / 10.0
            
            # 影子准确率（如果有记录）
            shadow_accuracy = self._estimate_branch_accuracy(branch)
            
            branch_score = (
                0.5 * importance +
                0.3 * life_ratio +
                0.2 * shadow_accuracy
            )
            
            # 需要显著优于当前最佳（或主干）
            if branch_score > best_score + self.takeover_advantage_margin:
                best_score = branch_score
                best_branch_id = branch_id
        
        if best_branch_id:
            print(f"[BranchManager] 主干健康度低({mainnet_health:.3f})，"
                  f"分支{best_branch_id}综合得分更优({best_score:.3f})")
        
        return best_branch_id
    
    def _evaluate_mainnet_health(self) -> float:
        """
        评估主干网络健康度
        
        健康度指标：
        - 梯度流动性
        - 损失收敛性
        - 准确率趋势
        
        返回：
            float: 健康度 [0, 1]，1表示完全健康
        
        注意：这是一个简化实现，实际应从训练器获取更详细的指标
        """
        # TODO: 从训练器获取实际指标
        # 当前简化实现：假设主干健康度为中等
        return 0.5
    
    def _estimate_branch_accuracy(self, branch: BranchModule) -> float:
        """
        估计分支的独立准确率（基于影子输出）
        
        参数：
            branch: 分支模块
        
        返回：
            float: 估计准确率 [0, 1]
        """
        if len(branch.shadow_outputs) == 0:
            return 0.5  # 没有数据，返回中等值
        
        try:
            # 取最近的影子输出计算准确率
            outputs = torch.cat(branch.shadow_outputs[-10:], dim=0)
            targets = torch.cat(branch.shadow_targets[-10:], dim=0)
            
            # 假设是分类任务
            _, predicted = outputs.max(1)
            correct = predicted.eq(targets).sum().item()
            accuracy = correct / targets.size(0)
            
            return accuracy
        except Exception as e:
            # 如果计算失败，返回中等值
            print(f"[BranchManager] 估计分支准确率失败：{e}")
            return 0.5
    
    def execute_takeover(self, 
                        takeover_branch_id: str,
                        optimizer: Optional[torch.optim.Optimizer] = None) -> bool:
        """
        执行主干接管（参见技术文档3.0 §7.2.3-D）
        
        接管流程：
        1. 备份当前主干状态（用于回滚）
        2. 将分支结构提升为主干
        3. 迁移优化器状态（保留动量）
        4. 重建连接映射
        5. 删除旧主干
        
        参数：
            takeover_branch_id (str): 接管的分支ID
            optimizer (Optional[Optimizer]): 优化器实例（用于状态迁移）
        
        返回：
            bool: 接管成功返回True，否则返回False
        
        注意：
            - 这是一个高风险操作，应谨慎使用
            - 建议在主干健康度极低时才触发
            - 实际实现需要与训练器深度集成
        """
        if takeover_branch_id not in self.branches:
            print(f"[BranchManager] 接管失败：分支不存在({takeover_branch_id})")
            return False
        
        takeover_branch = self.branches[takeover_branch_id]
        
        if not takeover_branch.is_alive:
            print(f"[BranchManager] 接管失败：分支已死亡({takeover_branch_id})")
            return False
        
        print(f"[BranchManager] 开始执行主干接管：{takeover_branch_id}")
        
        # 1. 备份当前主干状态（简化实现，实际应保存完整状态字典）
        old_mainnet_backup = copy.deepcopy(self.mainnet_module) if self.mainnet_module else None
        
        # 2. 将分支结构提升为新主干
        # 注意：这里只是概念性示例，实际需要根据网络架构深度定制
        new_mainnet = takeover_branch.structure
        
        # 3. 优化器状态迁移
        if optimizer is not None:
            self._migrate_optimizer_states(optimizer, takeover_branch)
        
        # 4. 更新主干引用
        self.mainnet_module = new_mainnet
        
        # 5. 重建连接映射（分支变主干后，其他分支可能需要调整连接）
        self._rebuild_connection_map_after_takeover(takeover_branch_id)
        
        # 6. 从分支注册表中移除（已提升为主干）
        del self.branches[takeover_branch_id]
        
        # 统计
        self.total_takeovers += 1
        self.takeover_history.append({
            'step': self.current_step,
            'old_mainnet': 'original',
            'new_mainnet': takeover_branch_id
        })
        
        print(f"[BranchManager] 主干接管成功：{takeover_branch_id} 成为新主干")
        return True
    
    def _migrate_optimizer_states(self, 
                                  optimizer: torch.optim.Optimizer,
                                  new_main_branch: BranchModule) -> None:
        """
        迁移优化器状态（保留Adam动量等）
        
        参数：
            optimizer: 优化器实例
            new_main_branch: 新主干（从分支提升）
        
        技术细节：
        - Adam优化器有exp_avg和exp_avg_sq两个状态
        - 需要根据参数ID映射状态
        - 新参数初始化为零状态
        """
        # 简化实现：重置优化器状态
        # 完整实现需要参数ID映射和状态字典操作
        print("[BranchManager] 优化器状态迁移（简化实现：重置）")
        optimizer.state = {}
    
    def _rebuild_connection_map_after_takeover(self, promoted_branch_id: str) -> None:
        """
        主干接管后重建连接映射
        
        参数：
            promoted_branch_id: 被提升为主干的分支ID
        """
        # 从连接映射中移除该分支
        for layer_idx, branch_list in list(self.connection_map.items()):
            if promoted_branch_id in branch_list:
                branch_list.remove(promoted_branch_id)
            if len(branch_list) == 0:
                del self.connection_map[layer_idx]
    
    def step(self) -> None:
        """
        推进时间步
        
        每个训练步调用一次，负责：
        1. 增加current_step计数器
        2. 定期触发生长/死亡检查（由外部控制）
        3. 更新统计信息
        """
        self.current_step += 1

    def get_alive_branches(self) -> List[BranchModule]:
        """获取所有存活的分支"""
        return [b for b in self.branches.values() if b.is_alive]

    def get_all_branches(self) -> List[BranchModule]:
        """获取所有分支（包括死亡的）"""
        return list(self.branches.values())

    def get_branch(self, branch_id: str) -> Optional[BranchModule]:
        """根据ID获取分支"""
        return self.branches.get(branch_id)
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        获取管理器统计信息
        
        返回：
            Dict包含：
            - current_step：当前步数
            - num_branches：当前分支数量
            - num_alive：存活分支数量
            - total_grown：累计生长数
            - total_died：累计死亡数
            - total_takeovers：累计接管次数
            - connection_map：连接映射
        """
        return {
            'current_step': self.current_step,
            'num_branches': len(self.branches),
            'num_alive': len([b for b in self.branches.values() if b.is_alive]),
            'total_grown': self.total_grown,
            'total_died': self.total_died,
            'total_takeovers': self.total_takeovers,
            'connection_map': {k: len(v) for k, v in self.connection_map.items()},
            'last_growth_step': self.last_growth_step,
            'last_death_step': self.last_death_step
        }
    
    def __repr__(self) -> str:
        """字符串表示"""
        alive_count = len([b for b in self.branches.values() if b.is_alive])
        return (f"BranchManager(branches={len(self.branches)}, "
                f"alive={alive_count}, "
                f"step={self.current_step})")


__all__ = ['BranchManager']
