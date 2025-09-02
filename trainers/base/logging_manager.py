"""
训练日志管理器

负责训练过程中的日志记录和保存：
- 结构化日志记录
- JSON格式保存
- 实时指标监控
- 日志文件管理
"""
import json
import time
from pathlib import Path
from typing import Dict, Any, List, Optional
from datetime import datetime


class LoggingManager:
    """训练日志管理器"""
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化日志管理器
        
        参数:
            config: 训练配置
        """
        self.config = config
        
        # 日志目录设置
        experiment_dir = Path(config.get('experiment_dir', 'experiments'))
        task_name = config.get('dataset', {}).get('name', 'unknown')
        self.log_dir = experiment_dir / task_name / 'logs'
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # 日志文件
        seed = config.get('seed', 0)
        self.log_file = self.log_dir / f'training_data_{seed}.json'
        
        # 日志缓存
        self.log_buffer: List[Dict[str, Any]] = []
        self.buffer_size = config.get('train', {}).get('log_buffer_size', 10)
        
        # 实时监控
        self.console_log_interval = config.get('train', {}).get('console_log_interval', 10)
        self.last_console_log_step = 0
        
        print(f"训练日志将保存到: {self.log_file}")
    
    def setup(self) -> None:
        """设置日志管理器"""
        # 如果日志文件已存在，创建备份
        if self.log_file.exists():
            backup_path = self.create_backup()
            print(f"已存在的日志文件备份到: {backup_path}")
        
        # 初始化日志文件
        self.log_buffer = []
        
        # 记录训练开始信息
        start_info = {
            'training_start': datetime.now().isoformat(),
            'config_snapshot': self.config.copy(),
            'log_format_version': '2.0',
        }
        
        self.add_log_entry('training_start', start_info)
        print("日志管理器设置完成")
    
    def add_log_entry(self, entry_type: str, data: Dict[str, Any]) -> None:
        """
        添加日志条目
        
        参数:
            entry_type: 条目类型
            data: 日志数据
        """
        log_entry = {
            'timestamp': datetime.now().isoformat(),
            'type': entry_type,
            'data': data
        }
        
        self.log_buffer.append(log_entry)
        
        # 缓冲区满时自动刷新
        if len(self.log_buffer) >= self.buffer_size:
            self.flush_buffer()
    
    def log_epoch(self, epoch: int, train_metrics: Dict[str, float], 
                  val_metrics: Dict[str, float], additional_data: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        记录epoch日志
        
        参数:
            epoch: epoch编号
            train_metrics: 训练指标
            val_metrics: 验证指标
            additional_data: 额外数据
        
        返回:
            完整的日志条目
        """
        log_entry = {
            'epoch': epoch,
            'train_metrics': train_metrics,
            'val_metrics': val_metrics,
            'timestamp': time.time(),
        }
        
        if additional_data:
            log_entry.update(additional_data)
        
        # 添加到缓冲区
        self.add_log_entry('epoch_end', log_entry)
        
        # 控制台输出
        self.print_epoch_summary(epoch, train_metrics, val_metrics)
        
        return log_entry
    
    def log_step(self, step: int, loss: float, metrics: Dict[str, Any] = None) -> None:
        """
        记录训练步骤日志
        
        参数:
            step: 步骤编号
            loss: 损失值
            metrics: 额外指标
        """
        step_data = {
            'step': step,
            'loss': loss,
            'timestamp': time.time(),
        }
        
        if metrics:
            step_data.update(metrics)
        
        # 只记录关键步骤到文件
        log_interval = self.config.get('train', {}).get('log_interval_steps', 100)
        if step % log_interval == 0:
            self.add_log_entry('training_step', step_data)
        
        # 控制台输出
        if step - self.last_console_log_step >= self.console_log_interval:
            self.print_step_info(step, loss, metrics)
            self.last_console_log_step = step
    
    def log_validation(self, epoch: int, val_metrics: Dict[str, float]) -> None:
        """
        记录验证日志
        
        参数:
            epoch: epoch编号
            val_metrics: 验证指标
        """
        val_data = {
            'epoch': epoch,
            'validation_metrics': val_metrics,
            'timestamp': time.time(),
        }
        
        self.add_log_entry('validation', val_data)
        print(f"验证完成 - Epoch {epoch}: {self.format_metrics(val_metrics)}")
    
    def log_checkpoint(self, epoch: int, checkpoint_path: str, is_best: bool = False) -> None:
        """
        记录检查点保存日志
        
        参数:
            epoch: epoch编号
            checkpoint_path: 检查点路径
            is_best: 是否为最佳模型
        """
        checkpoint_data = {
            'epoch': epoch,
            'checkpoint_path': checkpoint_path,
            'is_best': is_best,
            'timestamp': time.time(),
        }
        
        self.add_log_entry('checkpoint_saved', checkpoint_data)
    
    def log_error(self, error_type: str, error_message: str, context: Dict[str, Any] = None) -> None:
        """
        记录错误日志
        
        参数:
            error_type: 错误类型
            error_message: 错误消息
            context: 错误上下文
        """
        error_data = {
            'error_type': error_type,
            'error_message': error_message,
            'context': context or {},
            'timestamp': time.time(),
        }
        
        self.add_log_entry('error', error_data)
        print(f"❌ 错误 [{error_type}]: {error_message}")
    
    def save_final_logs(self, training_logs: List[Dict[str, Any]]) -> None:
        """
        保存最终的训练日志
        
        参数:
            training_logs: 完整的训练日志列表
        """
        try:
            # 刷新缓冲区
            self.flush_buffer()
            
            # 保存主要的训练日志（兼容原格式）
            with open(self.log_file, 'w', encoding='utf-8') as f:
                json.dump(training_logs, f, indent=2, ensure_ascii=False)
            
            # 保存详细日志（新格式）
            detailed_log_file = self.log_file.with_name(f'detailed_{self.log_file.name}')
            with open(detailed_log_file, 'w', encoding='utf-8') as f:
                json.dump(self.log_buffer, f, indent=2, ensure_ascii=False)
            
            print(f"训练日志已保存: {self.log_file}")
            print(f"详细日志已保存: {detailed_log_file}")
            
        except Exception as e:
            print(f"保存日志失败: {e}")
            # 尝试保存到备用位置
            self.save_emergency_logs(training_logs)
    
    def flush_buffer(self) -> None:
        """刷新日志缓冲区到文件"""
        if not self.log_buffer:
            return
        
        try:
            # 追加写入缓冲区内容
            buffer_file = self.log_file.with_name(f'buffer_{self.log_file.name}')
            
            existing_data = []
            if buffer_file.exists():
                with open(buffer_file, 'r', encoding='utf-8') as f:
                    existing_data = json.load(f)
            
            # 合并数据
            existing_data.extend(self.log_buffer)
            
            # 写回文件
            with open(buffer_file, 'w', encoding='utf-8') as f:
                json.dump(existing_data, f, indent=2, ensure_ascii=False)
            
            # 清空缓冲区
            self.log_buffer = []
            
        except Exception as e:
            print(f"刷新日志缓冲区失败: {e}")
    
    def create_backup(self) -> Path:
        """
        创建现有日志文件的备份
        
        返回:
            备份文件路径
        """
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        backup_name = f'{self.log_file.stem}_backup_{timestamp}{self.log_file.suffix}'
        backup_path = self.log_file.parent / backup_name
        
        try:
            import shutil
            shutil.copy2(self.log_file, backup_path)
            return backup_path
        except Exception as e:
            print(f"创建日志备份失败: {e}")
            return backup_path
    
    def save_emergency_logs(self, training_logs: List[Dict[str, Any]]) -> None:
        """
        紧急保存日志（当正常保存失败时）
        
        参数:
            training_logs: 训练日志
        """
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        emergency_file = self.log_dir / f'emergency_log_{timestamp}.json'
        
        try:
            with open(emergency_file, 'w', encoding='utf-8') as f:
                json.dump({
                    'training_logs': training_logs,
                    'buffer_logs': self.log_buffer,
                    'save_time': datetime.now().isoformat(),
                }, f, indent=2, ensure_ascii=False)
            
            print(f"紧急日志已保存: {emergency_file}")
        except Exception as e:
            print(f"紧急保存也失败: {e}")
    
    def print_epoch_summary(self, epoch: int, train_metrics: Dict[str, float], 
                           val_metrics: Dict[str, float]) -> None:
        """
        打印epoch摘要
        
        参数:
            epoch: epoch编号
            train_metrics: 训练指标
            val_metrics: 验证指标
        """
        train_str = self.format_metrics(train_metrics)
        val_str = self.format_metrics(val_metrics) if val_metrics else "无验证"
        
        print(f"Epoch {epoch + 1} 完成 - 训练: {train_str} | 验证: {val_str}")
    
    def print_step_info(self, step: int, loss: float, metrics: Dict[str, Any] = None) -> None:
        """
        打印步骤信息
        
        参数:
            step: 步骤编号
            loss: 损失值
            metrics: 额外指标
        """
        info_parts = [f"Step {step}", f"loss={loss:.4f}"]
        
        if metrics:
            for key, value in metrics.items():
                if isinstance(value, (int, float)) and key.endswith(('_ms', '_gb', '_percent')):
                    if 'time' in key:
                        info_parts.append(f"{key}={value:.1f}")
                    elif 'memory' in key:
                        info_parts.append(f"{key}={value:.2f}")
                    else:
                        info_parts.append(f"{key}={value:.2f}")
        
        print(" | ".join(info_parts))
    
    def format_metrics(self, metrics: Dict[str, float]) -> str:
        """
        格式化指标显示
        
        参数:
            metrics: 指标字典
        
        返回:
            格式化的字符串
        """
        if not metrics:
            return "无"
        
        formatted_parts = []
        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                if 'accuracy' in key or 'auc' in key:
                    formatted_parts.append(f"{key}={value:.1%}")
                elif 'loss' in key or 'perplexity' in key:
                    formatted_parts.append(f"{key}={value:.4f}")
                elif 'time' in key:
                    formatted_parts.append(f"{key}={value:.1f}")
                else:
                    formatted_parts.append(f"{key}={value:.3f}")
        
        return ", ".join(formatted_parts[:3])  # 限制显示前3个指标
    
    def get_log_summary(self) -> Dict[str, Any]:
        """
        获取日志摘要信息
        
        返回:
            日志摘要
        """
        summary = {
            'log_file': str(self.log_file),
            'log_dir': str(self.log_dir),
            'buffer_size': len(self.log_buffer),
            'file_exists': self.log_file.exists(),
        }
        
        if self.log_file.exists():
            stat = self.log_file.stat()
            summary.update({
                'file_size_mb': stat.st_size / (1024 * 1024),
                'last_modified': datetime.fromtimestamp(stat.st_mtime).isoformat(),
            })
        
        return summary
