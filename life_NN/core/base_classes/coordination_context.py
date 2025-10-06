"""
协调上下文

定义协调器间数据传递的统一上下文，解决协调器功能重叠问题。

作者: DengLinWarehouse
版本: 1.0
日期: 2025年9月22日
"""

from typing import Dict, Any, List, Optional
import torch.nn as nn
from dataclasses import dataclass, field
from enum import Enum

# 导入统一的协调类型
from ..interfaces.coordinator_interface import CoordinationType


class CoordinationPriority(Enum):
    """协调优先级"""
    LOW = 1
    MEDIUM = 2
    HIGH = 3
    CRITICAL = 4


@dataclass
class CoordinationAction:
    """协调动作"""
    action_type: str
    parameters: Dict[str, Any]
    priority: CoordinationPriority = CoordinationPriority.MEDIUM
    description: str = ""
    
    def __post_init__(self):
        if not self.description:
            self.description = f"执行 {self.action_type} 操作"


@dataclass
class CoordinationResult:
    """协调结果"""
    success: bool
    message: str
    data: Dict[str, Any] = field(default_factory=dict)
    actions_taken: List[CoordinationAction] = field(default_factory=list)
    
    def add_action(self, action: CoordinationAction) -> None:
        """添加执行的动作"""
        self.actions_taken.append(action)


class CoordinationContext:
    """协调上下文 - 统一协调器间的数据传递"""
    
    def __init__(self, 
                 coordination_type: CoordinationType,
                 model: Optional[nn.Module] = None,
                 config: Optional[Dict[str, Any]] = None,
                 metrics: Optional[Dict[str, Any]] = None,
                 current_epoch: int = 0,
                 global_step: int = 0,
                 device: Optional[str] = None):
        """
        初始化协调上下文
        
        Args:
            coordination_type: 协调类型
            model: 神经网络模型（可选）
            config: 配置信息（可选）
            metrics: 性能指标（可选）
            current_epoch: 当前训练轮次
            global_step: 全局步数
            device: 设备信息
        """
        self.coordination_type = coordination_type
        self.model = model
        self.config = config or {}
        self.metrics = metrics or {}
        self.current_epoch = current_epoch
        self.global_step = global_step
        self.device = device
        
        # 协调状态
        self.actions: List[CoordinationAction] = []
        self.results: List[CoordinationResult] = []
        self.context_data: Dict[str, Any] = {}
        
        # 协调历史
        self.coordination_history: List[Dict[str, Any]] = []
        
        # 标志位
        self.should_continue = True
        self.emergency_stop = False
    
    def add_action(self, action_type: str, parameters: Dict[str, Any], 
                   priority: CoordinationPriority = CoordinationPriority.MEDIUM,
                   description: str = "") -> None:
        """
        添加协调动作
        
        Args:
            action_type: 动作类型
            parameters: 动作参数
            priority: 优先级
            description: 描述
        """
        action = CoordinationAction(
            action_type=action_type,
            parameters=parameters,
            priority=priority,
            description=description
        )
        self.actions.append(action)
    
    def add_result(self, result: CoordinationResult) -> None:
        """
        添加协调结果
        
        Args:
            result: 协调结果
        """
        self.results.append(result)
    
    def set_context_data(self, key: str, value: Any) -> None:
        """
        设置上下文数据
        
        Args:
            key: 数据键
            value: 数据值
        """
        self.context_data[key] = value
    
    def get_context_data(self, key: str, default: Any = None) -> Any:
        """
        获取上下文数据
        
        Args:
            key: 数据键
            default: 默认值
            
        Returns:
            Any: 数据值
        """
        return self.context_data.get(key, default)
    
    def get_pending_actions(self) -> List[CoordinationAction]:
        """获取待执行的动作"""
        return [action for action in self.actions 
                if not any(action in result.actions_taken for result in self.results)]
    
    def get_high_priority_actions(self) -> List[CoordinationAction]:
        """获取高优先级动作"""
        return [action for action in self.get_pending_actions() 
                if action.priority in [CoordinationPriority.HIGH, CoordinationPriority.CRITICAL]]
    
    def mark_emergency_stop(self, reason: str) -> None:
        """
        标记紧急停止
        
        Args:
            reason: 停止原因
        """
        self.emergency_stop = True
        self.should_continue = False
        self.set_context_data("emergency_stop_reason", reason)
    
    def can_continue(self) -> bool:
        """检查是否可以继续协调"""
        return self.should_continue and not self.emergency_stop
    
    def get_metric(self, key: str, default: Any = None) -> Any:
        """
        获取指标值
        
        Args:
            key: 指标键
            default: 默认值
            
        Returns:
            指标值
        """
        return self.metrics.get(key, default)
    
    def update_metric(self, key: str, value: Any) -> None:
        """
        更新指标值
        
        Args:
            key: 指标键
            value: 指标值
        """
        self.metrics[key] = value
    
    def set_status(self, status: str) -> None:
        """
        设置协调状态
        
        Args:
            status: 状态值
        """
        self.set_context_data("status", status)
    
    @property
    def status(self) -> str:
        """获取当前状态"""
        return self.get_context_data("status", "active")

    def get_summary(self) -> Dict[str, Any]:
        """获取协调摘要"""
        return {
            'coordination_type': self.coordination_type.value,
            'total_actions': len(self.actions),
            'pending_actions': len(self.get_pending_actions()),
            'high_priority_actions': len(self.get_high_priority_actions()),
            'results_count': len(self.results),
            'emergency_stop': self.emergency_stop,
            'can_continue': self.can_continue(),
            'context_data_keys': list(self.context_data.keys())
        }
    
    def add_to_history(self, coordinator_name: str, operation: str, result: Dict[str, Any]) -> None:
        """
        添加协调历史记录
        
        Args:
            coordinator_name: 协调器名称
            operation: 操作名称
            result: 操作结果
        """
        history_entry = {
            'coordinator': coordinator_name,
            'operation': operation,
            'result': result,
            'timestamp': self._get_timestamp()
        }
        self.coordination_history.append(history_entry)
    
    def _get_timestamp(self) -> str:
        """获取时间戳"""
        import datetime
        return datetime.datetime.now().isoformat()
    
    def __repr__(self) -> str:
        return (f"CoordinationContext(type={self.coordination_type.value}, "
                f"actions={len(self.actions)}, results={len(self.results)}, "
                f"emergency_stop={self.emergency_stop})")
