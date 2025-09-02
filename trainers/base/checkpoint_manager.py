"""
检查点管理器

负责训练过程中的模型检查点保存和加载：
- 定期保存检查点
- 保存最佳模型
- 支持训练恢复
- 自动清理旧检查点
"""
import torch
import shutil
from pathlib import Path
from typing import Dict, Any, Optional
from datetime import datetime


class CheckpointManager:
    """检查点管理器"""
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化检查点管理器
        
        参数:
            config: 训练配置
        """
        self.config = config
        
        # 检查点目录
        experiment_dir = Path(config.get('experiment_dir', 'experiments'))
        task_name = config.get('dataset', {}).get('name', 'unknown')
        self.checkpoint_dir = experiment_dir / task_name / 'checkpoints'
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # 保留的检查点数量
        self.max_checkpoints = config.get('train', {}).get('max_checkpoints', 5)
        
        print(f"检查点将保存到: {self.checkpoint_dir}")
    
    def save_checkpoint(self, checkpoint_data: Dict[str, Any], 
                       is_best: bool = False, is_final: bool = False) -> Path:
        """
        保存检查点
        
        参数:
            checkpoint_data: 检查点数据
            is_best: 是否为最佳模型
            is_final: 是否为最终检查点
        
        返回:
            保存的文件路径
        """
        epoch = checkpoint_data.get('epoch', 0)
        
        # 确定文件名
        if is_best:
            filename = 'best_model.pth'
        elif is_final:
            filename = 'final_model.pth'
        else:
            filename = f'epoch_{epoch:03d}.pth'
        
        checkpoint_path = self.checkpoint_dir / filename
        
        try:
            # 保存检查点
            torch.save(checkpoint_data, checkpoint_path)
            print(f"检查点已保存: {checkpoint_path}")
            
            # 同时保存最新检查点
            if not is_best:
                latest_path = self.checkpoint_dir / 'latest.pth'
                shutil.copy2(checkpoint_path, latest_path)
            
            # 清理旧检查点
            if not (is_best or is_final):
                self.cleanup_old_checkpoints()
            
            return checkpoint_path
            
        except Exception as e:
            print(f"保存检查点失败: {e}")
            # 尝试保存到备份位置
            backup_path = self.save_backup_checkpoint(checkpoint_data, epoch)
            return backup_path
    
    def load_checkpoint(self, checkpoint_path: str) -> Optional[Dict[str, Any]]:
        """
        加载检查点
        
        参数:
            checkpoint_path: 检查点文件路径
        
        返回:
            检查点数据，失败时返回None
        """
        try:
            # 支持相对路径和绝对路径
            if not Path(checkpoint_path).is_absolute():
                checkpoint_path = self.checkpoint_dir / checkpoint_path
            
            checkpoint_data = torch.load(checkpoint_path, map_location='cpu')
            print(f"检查点加载成功: {checkpoint_path}")
            return checkpoint_data
            
        except FileNotFoundError:
            print(f"检查点文件不存在: {checkpoint_path}")
            return None
        except Exception as e:
            print(f"加载检查点失败: {e}")
            return None
    
    def find_latest_checkpoint(self) -> Optional[Path]:
        """
        查找最新的检查点
        
        返回:
            最新检查点路径，没有则返回None
        """
        latest_path = self.checkpoint_dir / 'latest.pth'
        if latest_path.exists():
            return latest_path
        
        # 查找数字最大的epoch检查点
        epoch_checkpoints = list(self.checkpoint_dir.glob('epoch_*.pth'))
        if epoch_checkpoints:
            # 按epoch数字排序
            epoch_checkpoints.sort(key=lambda x: int(x.stem.split('_')[1]))
            return epoch_checkpoints[-1]
        
        return None
    
    def find_best_checkpoint(self) -> Optional[Path]:
        """
        查找最佳模型检查点
        
        返回:
            最佳模型路径，没有则返回None
        """
        best_path = self.checkpoint_dir / 'best_model.pth'
        return best_path if best_path.exists() else None
    
    def cleanup_old_checkpoints(self) -> None:
        """清理旧的检查点文件"""
        # 获取所有epoch检查点
        epoch_checkpoints = list(self.checkpoint_dir.glob('epoch_*.pth'))
        
        if len(epoch_checkpoints) <= self.max_checkpoints:
            return
        
        # 按修改时间排序，删除最旧的
        epoch_checkpoints.sort(key=lambda x: x.stat().st_mtime)
        checkpoints_to_delete = epoch_checkpoints[:-self.max_checkpoints]
        
        for checkpoint in checkpoints_to_delete:
            try:
                checkpoint.unlink()
                print(f"删除旧检查点: {checkpoint}")
            except Exception as e:
                print(f"删除检查点失败 {checkpoint}: {e}")
    
    def save_backup_checkpoint(self, checkpoint_data: Dict[str, Any], epoch: int) -> Path:
        """
        保存备份检查点（当主保存失败时）
        
        参数:
            checkpoint_data: 检查点数据
            epoch: 当前epoch
        
        返回:
            备份文件路径
        """
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        backup_filename = f'backup_epoch_{epoch:03d}_{timestamp}.pth'
        backup_path = self.checkpoint_dir / backup_filename
        
        try:
            torch.save(checkpoint_data, backup_path)
            print(f"备份检查点已保存: {backup_path}")
            return backup_path
        except Exception as e:
            print(f"保存备份检查点也失败: {e}")
            raise
    
    def create_checkpoint_backup(self) -> Optional[Path]:
        """
        创建检查点目录的完整备份
        
        返回:
            备份目录路径
        """
        if not self.checkpoint_dir.exists():
            return None
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        backup_dir = self.checkpoint_dir.parent / f'checkpoints_backup_{timestamp}'
        
        try:
            shutil.copytree(self.checkpoint_dir, backup_dir)
            print(f"检查点目录备份已创建: {backup_dir}")
            return backup_dir
        except Exception as e:
            print(f"创建检查点备份失败: {e}")
            return None
    
    def get_checkpoint_info(self) -> Dict[str, Any]:
        """
        获取检查点目录信息
        
        返回:
            检查点信息字典
        """
        if not self.checkpoint_dir.exists():
            return {'exists': False}
        
        # 统计文件
        all_checkpoints = list(self.checkpoint_dir.glob('*.pth'))
        epoch_checkpoints = list(self.checkpoint_dir.glob('epoch_*.pth'))
        
        info = {
            'exists': True,
            'directory': str(self.checkpoint_dir),
            'total_checkpoints': len(all_checkpoints),
            'epoch_checkpoints': len(epoch_checkpoints),
            'has_best': (self.checkpoint_dir / 'best_model.pth').exists(),
            'has_latest': (self.checkpoint_dir / 'latest.pth').exists(),
            'has_final': (self.checkpoint_dir / 'final_model.pth').exists(),
        }
        
        # 添加大小信息
        total_size = sum(f.stat().st_size for f in all_checkpoints)
        info['total_size_mb'] = total_size / (1024 * 1024)
        
        # 最新检查点时间
        if all_checkpoints:
            latest_time = max(f.stat().st_mtime for f in all_checkpoints)
            info['latest_modified'] = datetime.fromtimestamp(latest_time).strftime('%Y-%m-%d %H:%M:%S')
        
        return info
    
    def validate_checkpoint(self, checkpoint_path: Path) -> bool:
        """
        验证检查点文件的完整性
        
        参数:
            checkpoint_path: 检查点文件路径
        
        返回:
            验证是否通过
        """
        try:
            # 尝试加载检查点
            checkpoint_data = torch.load(checkpoint_path, map_location='cpu')
            
            # 检查必需的键
            required_keys = ['epoch', 'model_state_dict']
            for key in required_keys:
                if key not in checkpoint_data:
                    print(f"检查点缺少必需字段: {key}")
                    return False
            
            # 检查模型状态字典
            model_state = checkpoint_data['model_state_dict']
            if not isinstance(model_state, dict) or len(model_state) == 0:
                print("模型状态字典无效")
                return False
            
            print(f"检查点验证通过: {checkpoint_path}")
            return True
            
        except Exception as e:
            print(f"检查点验证失败: {e}")
            return False
