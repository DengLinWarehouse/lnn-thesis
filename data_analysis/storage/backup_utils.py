"""
备份和容错处理模块

提供文件备份、恢复和容错处理功能，确保数据安全。
"""
import shutil
from datetime import datetime
from pathlib import Path
from typing import Optional


def create_backup(file_path: Path, backup_suffix: str = None) -> Path:
    """
    创建文件备份
    
    参数:
        file_path: 要备份的文件路径
        backup_suffix: 备份文件后缀，默认使用时间戳
    
    返回:
        备份文件路径
    """
    if not file_path.exists():
        raise FileNotFoundError(f"要备份的文件不存在: {file_path}")
    
    # 生成备份文件名
    if backup_suffix is None:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        backup_suffix = f"bak_{timestamp}"
    
    backup_path = file_path.with_suffix(f'.{backup_suffix}{file_path.suffix}')
    
    # 确保备份目录存在
    backup_path.parent.mkdir(parents=True, exist_ok=True)
    
    # 创建备份
    shutil.copy2(file_path, backup_path)
    
    return backup_path


def create_incremental_backup(file_path: Path, backup_dir: Path = None) -> Path:
    """
    创建增量备份（如果内容有变化）
    
    参数:
        file_path: 源文件路径
        backup_dir: 备份目录，默认为源文件目录下的backups子目录
    
    返回:
        备份文件路径，如果无需备份则返回None
    """
    if not file_path.exists():
        raise FileNotFoundError(f"源文件不存在: {file_path}")
    
    # 设置备份目录
    if backup_dir is None:
        backup_dir = file_path.parent / "backups"
    
    backup_dir.mkdir(parents=True, exist_ok=True)
    
    # 查找最新的备份文件
    backup_pattern = f"{file_path.stem}.bak_*{file_path.suffix}"
    existing_backups = sorted(backup_dir.glob(backup_pattern))
    
    # 如果有现有备份，检查内容是否相同
    if existing_backups:
        latest_backup = existing_backups[-1]
        if files_are_identical(file_path, latest_backup):
            print(f"文件内容未变化，跳过备份: {file_path}")
            return latest_backup
    
    # 创建新备份
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    backup_path = backup_dir / f"{file_path.stem}.bak_{timestamp}{file_path.suffix}"
    
    shutil.copy2(file_path, backup_path)
    print(f"创建增量备份: {backup_path}")
    
    # 清理旧备份（保留最近5个）
    cleanup_old_backups(backup_dir, backup_pattern, keep_count=5)
    
    return backup_path


def restore_from_backup(backup_path: Path, target_path: Path = None) -> Path:
    """
    从备份恢复文件
    
    参数:
        backup_path: 备份文件路径
        target_path: 目标路径，默认为去除备份后缀的原路径
    
    返回:
        恢复后的文件路径
    """
    if not backup_path.exists():
        raise FileNotFoundError(f"备份文件不存在: {backup_path}")
    
    # 推断目标路径
    if target_path is None:
        # 去除备份后缀
        name_parts = backup_path.stem.split('.bak_')
        if len(name_parts) > 1:
            original_stem = name_parts[0]
            target_path = backup_path.parent / f"{original_stem}{backup_path.suffix}"
        else:
            raise ValueError(f"无法从备份文件名推断原文件名: {backup_path}")
    
    # 恢复文件
    shutil.copy2(backup_path, target_path)
    print(f"文件已从备份恢复: {backup_path} -> {target_path}")
    
    return target_path


def files_are_identical(file1: Path, file2: Path) -> bool:
    """
    检查两个文件是否相同
    
    参数:
        file1: 第一个文件路径
        file2: 第二个文件路径
    
    返回:
        文件是否相同
    """
    if not (file1.exists() and file2.exists()):
        return False
    
    # 首先检查文件大小
    if file1.stat().st_size != file2.stat().st_size:
        return False
    
    # 逐块比较文件内容
    chunk_size = 8192
    try:
        with open(file1, 'rb') as f1, open(file2, 'rb') as f2:
            while True:
                chunk1 = f1.read(chunk_size)
                chunk2 = f2.read(chunk_size)
                
                if chunk1 != chunk2:
                    return False
                
                if not chunk1:  # 到达文件末尾
                    break
        
        return True
        
    except Exception:
        return False


def cleanup_old_backups(backup_dir: Path, pattern: str, keep_count: int = 5) -> int:
    """
    清理旧备份文件，只保留最新的几个
    
    参数:
        backup_dir: 备份目录
        pattern: 文件匹配模式
        keep_count: 保留的备份数量
    
    返回:
        删除的文件数量
    """
    backup_files = sorted(backup_dir.glob(pattern))
    
    if len(backup_files) <= keep_count:
        return 0
    
    # 删除多余的旧备份
    files_to_delete = backup_files[:-keep_count]
    deleted_count = 0
    
    for file_path in files_to_delete:
        try:
            file_path.unlink()
            deleted_count += 1
        except Exception as e:
            print(f"删除旧备份失败 {file_path}: {e}")
    
    if deleted_count > 0:
        print(f"清理了 {deleted_count} 个旧备份文件")
    
    return deleted_count


def create_emergency_backup(file_path: Path) -> Optional[Path]:
    """
    创建紧急备份（出错时使用）
    
    参数:
        file_path: 要备份的文件路径
    
    返回:
        备份路径，失败时返回None
    """
    try:
        emergency_suffix = f"emergency_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        return create_backup(file_path, emergency_suffix)
    except Exception as e:
        print(f"创建紧急备份失败: {e}")
        return None


def get_backup_info(backup_dir: Path, original_file: Path) -> dict:
    """
    获取备份信息
    
    参数:
        backup_dir: 备份目录
        original_file: 原文件路径
    
    返回:
        备份信息字典
    """
    if not backup_dir.exists():
        return {'backup_count': 0, 'backups': []}
    
    pattern = f"{original_file.stem}.bak_*{original_file.suffix}"
    backup_files = sorted(backup_dir.glob(pattern))
    
    backup_info = []
    for backup_file in backup_files:
        try:
            stat = backup_file.stat()
            info = {
                'path': str(backup_file),
                'size': stat.st_size,
                'created': datetime.fromtimestamp(stat.st_ctime).strftime('%Y-%m-%d %H:%M:%S'),
                'modified': datetime.fromtimestamp(stat.st_mtime).strftime('%Y-%m-%d %H:%M:%S'),
            }
            backup_info.append(info)
        except Exception:
            continue
    
    return {
        'backup_count': len(backup_info),
        'backups': backup_info,
        'total_size': sum(info['size'] for info in backup_info),
    }
