#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
训练日志优化器
- 提供简洁高效的日志输出格式
- 减少无关信息，突出关键训练指标
- 支持自定义日志级别和频率控制
"""

import time
from typing import Dict, List, Optional, Any
from collections import defaultdict, deque


class TrainingLogger:
    """优化的训练日志记录器"""
    
    def __init__(self, 
                 show_detailed_surgery: bool = False,
                 surgery_log_interval: int = 10,  # 每10次手术显示一次摘要
                 epoch_progress_interval: int = 5):  # 每5个epoch显示一次详细进度
        """
        初始化训练日志记录器
        
        参数:
            show_detailed_surgery: 是否显示详细的手术日志
            surgery_log_interval: 手术日志显示间隔
            epoch_progress_interval: epoch进度显示间隔
        """
        self.show_detailed_surgery = show_detailed_surgery
        self.surgery_log_interval = surgery_log_interval
        self.epoch_progress_interval = epoch_progress_interval
        
        # 统计信息
        self.surgery_count = 0
        self.successful_surgeries = 0
        self.epoch_times = deque(maxlen=10)  # 保留最近10个epoch的时间
        self.best_metrics = {}
        
        # 抑制重复日志
        self._last_surgery_log_time = 0
        self._repeated_messages = defaultdict(int)
    
    def log_epoch_start(self, epoch: int, total_epochs: int):
        """记录epoch开始"""
        print(f"Epoch {epoch+1}/{total_epochs}")
    
    def log_epoch_end(self, epoch: int, train_metrics: Dict[str, float], 
                     val_metrics: Dict[str, float], epoch_time: float,
                     is_best: bool = False, model_saved: bool = False):
        """记录epoch结束的简洁日志"""
        self.epoch_times.append(epoch_time)
        avg_time = sum(self.epoch_times) / len(self.epoch_times)
        
        # 更新最佳指标
        if val_metrics:
            for key, value in val_metrics.items():
                if key not in self.best_metrics or value > self.best_metrics[key]:
                    self.best_metrics[key] = value
        
        # 构建简洁的日志行
        log_parts = [f"epoch={epoch+1}"]
        
        # 添加主要指标
        if 'accuracy' in val_metrics:
            log_parts.append(f"val_acc={val_metrics['accuracy']:.2f}%")
        elif 'val_top1' in val_metrics:
            log_parts.append(f"val_top1={val_metrics['val_top1']:.2f}%")
        elif 'auc' in val_metrics:
            log_parts.append(f"val_auc={val_metrics['auc']:.4f}")
        
        if 'loss' in val_metrics:
            log_parts.append(f"val_loss={val_metrics['loss']:.4f}")
        
        # 添加时间信息
        log_parts.append(f"time={epoch_time:.1f}s")
        
        # 特殊标记
        status_parts = []
        if is_best:
            status_parts.append("NEW_BEST")
        if model_saved:
            status_parts.append("SAVED")
        
        # 输出主日志行
        main_log = " ".join(log_parts)
        if status_parts:
            main_log += f" ({' '.join(status_parts)})"
        
        print(main_log)
        
        # 每隔几个epoch显示详细统计
        if (epoch + 1) % self.epoch_progress_interval == 0:
            self._show_progress_summary(epoch + 1, avg_time)
    
    def log_surgery_attempt(self, attempt_num: int, reasons: List[str], success: bool = False):
        """记录手术尝试的简洁日志"""
        self.surgery_count += 1
        if success:
            self.successful_surgeries += 1
        
        current_time = time.time()
        
        # 只在特定条件下显示日志
        should_log = (
            self.show_detailed_surgery or 
            (self.surgery_count % self.surgery_log_interval == 0) or
            (success and current_time - self._last_surgery_log_time > 10)  # 成功时10秒内最多显示一次
        )
        
        if should_log:
            success_rate = (self.successful_surgeries / self.surgery_count) * 100
            reason_summary = '/'.join(set(reasons))
            
            if success:
                print(f"🔧 手术成功 #{attempt_num} ({reason_summary}) [总成功率: {success_rate:.1f}%]")
                self._last_surgery_log_time = current_time
            else:
                # 只在达到间隔时显示失败信息
                if self.surgery_count % self.surgery_log_interval == 0:
                    print(f"⚠️ 手术统计: {self.surgery_count}次尝试, {success_rate:.1f}%成功率")
    
    def log_network_growth(self, old_depth: int, new_depth: int, growth_type: str = "depth"):
        """记录网络增长的简洁日志"""
        if growth_type == "depth":
            print(f"📊 网络深度增长: {old_depth}→{new_depth}层")
        else:
            print(f"📊 网络{growth_type}变化: {old_depth}→{new_depth}")
    
    def log_training_complete(self, total_epochs: int, best_metric_name: str, best_metric_value: float):
        """记录训练完成"""
        total_time = sum(self.epoch_times) if self.epoch_times else 0
        surgery_success_rate = (self.successful_surgeries / max(1, self.surgery_count)) * 100
        
        print(f"\n🎉 训练完成!")
        print(f"   📈 {best_metric_name}: {best_metric_value:.4f}")
        print(f"   ⏱️ 总用时: {total_time:.1f}s")
        print(f"   🔧 手术成功率: {surgery_success_rate:.1f}% ({self.successful_surgeries}/{self.surgery_count})")
    
    def suppress_repetitive_message(self, message: str, max_occurrences: int = 3) -> bool:
        """抑制重复消息，返回是否应该显示"""
        self._repeated_messages[message] += 1
        return self._repeated_messages[message] <= max_occurrences
    
    def _show_progress_summary(self, current_epoch: int, avg_epoch_time: float):
        """显示训练进度摘要"""
        if self.best_metrics:
            best_str = ", ".join([f"{k}={v:.4f}" for k, v in self.best_metrics.items()])
            print(f"Progress Summary: Epoch {current_epoch}, avg time {avg_epoch_time:.1f}s/epoch, best metrics: {best_str}")
    
    @staticmethod
    def format_time(seconds: float) -> str:
        """格式化时间显示"""
        if seconds < 60:
            return f"{seconds:.1f}s"
        elif seconds < 3600:
            minutes = seconds // 60
            remaining_seconds = seconds % 60
            return f"{int(minutes)}m{remaining_seconds:.0f}s"
        else:
            hours = seconds // 3600
            remaining_minutes = (seconds % 3600) // 60
            return f"{int(hours)}h{int(remaining_minutes)}m"


class LogSuppressor:
    """日志抑制器 - 防止重复消息泛滥"""
    
    def __init__(self):
        self.message_counts = {}
        self.last_show_time = {}
        self.suppression_rules = {
            "网络深度已达最大限制": {"max_count": 1, "time_interval": 60},
            "层级动态变化验证失败": {"max_count": 1, "time_interval": 120},
            "未找到插入位置": {"max_count": 3, "time_interval": 30},
            "连续失败": {"max_count": 5, "time_interval": 60}
        }
    
    def should_show_message(self, message: str) -> bool:
        """判断是否应该显示消息"""
        import time
        current_time = time.time()
        
        # 检查是否有匹配的抑制规则
        for rule_key, rule_config in self.suppression_rules.items():
            if rule_key in message:
                # 获取当前消息的计数和上次显示时间
                count = self.message_counts.get(message, 0)
                last_time = self.last_show_time.get(message, 0)
                
                # 如果超过时间间隔，重置计数
                if current_time - last_time > rule_config["time_interval"]:
                    count = 0
                
                # 检查是否超过最大显示次数
                if count >= rule_config["max_count"]:
                    return False
                
                # 更新计数和时间
                self.message_counts[message] = count + 1
                self.last_show_time[message] = current_time
                return True
        
        # 没有匹配的抑制规则，正常显示
        return True


class SurgeryLogOptimizer:
    """手术日志优化器"""
    
    def __init__(self):
        self.insertion_attempts = 0
        self.successful_insertions = 0
        self.depth_limit_hits = 0
        self.last_summary_time = 0
        self.summary_interval = 60  # 60秒显示一次摘要
    
    def log_insertion_attempt(self, success: bool, depth: int, max_depth: int, reasons: List[str]):
        """记录插入尝试"""
        self.insertion_attempts += 1
        
        if success:
            self.successful_insertions += 1
        
        if depth >= max_depth:
            self.depth_limit_hits += 1
        
        # 定期显示摘要而不是每次详细日志
        current_time = time.time()
        if current_time - self.last_summary_time > self.summary_interval:
            self._show_surgery_summary()
            self.last_summary_time = current_time
    
    def _show_surgery_summary(self):
        """显示手术摘要"""
        if self.insertion_attempts == 0:
            return
        
        success_rate = (self.successful_insertions / self.insertion_attempts) * 100
        depth_limit_rate = (self.depth_limit_hits / self.insertion_attempts) * 100
        
        print(f"🔧 手术摘要: {self.insertion_attempts}次尝试, "
              f"{success_rate:.1f}%成功, {depth_limit_rate:.1f}%触及深度限制")


# 全局实例
training_logger = TrainingLogger()
surgery_log_optimizer = SurgeryLogOptimizer()
log_suppressor = LogSuppressor()

# 智能print函数 - 自动抑制重复消息
def smart_print(message: str, force: bool = False):
    """智能print函数，自动抑制重复消息"""
    if force or log_suppressor.should_show_message(message):
        print(message)
