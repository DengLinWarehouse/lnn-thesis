"""
日志数据加载和解析模块

负责从JSON格式的训练日志中加载和解析数据，提供统一的数据访问接口。
"""
import json
from pathlib import Path
from typing import List, Dict, Any, Optional


def load_log_data(filepath: str) -> Optional[List[Dict[str, Any]]]:
    """
    加载JSON格式的训练日志数据
    
    参数:
        filepath: 日志文件路径
    
    返回:
        日志数据列表，如果加载失败则返回None
    """
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        print(f"成功加载日志文件: {filepath}")
        print(f"数据条目数: {len(data)}")
        return data
    except FileNotFoundError:
        print(f"错误：文件未找到 - {filepath}")
        return None
    except json.JSONDecodeError:
        print(f"错误：无法解析JSON文件 - {filepath}")
        return None
    except Exception as e:
        print(f"错误：加载文件时发生异常 - {filepath}: {e}")
        return None


def load_multiple_log_files(file_patterns: List[str]) -> Dict[str, List[Dict[str, Any]]]:
    """
    批量加载多个日志文件
    
    参数:
        file_patterns: 文件路径模式列表
    
    返回:
        文件路径到日志数据的映射字典
    """
    results = {}
    
    for pattern in file_patterns:
        files = list(Path().glob(pattern))
        print(f"在模式 '{pattern}' 下找到 {len(files)} 个文件")
        
        for file_path in files:
            data = load_log_data(str(file_path))
            if data is not None:
                results[str(file_path)] = data
            else:
                print(f"跳过无效文件: {file_path}")
    
    return results


def validate_log_data(data: List[Dict[str, Any]]) -> bool:
    """
    验证日志数据的完整性和格式
    
    参数:
        data: 日志数据列表
    
    返回:
        验证是否通过
    """
    if not data:
        print("警告：日志数据为空")
        return False
    
    required_fields = ['epoch', 'loss']
    optional_fields = ['val_top1', 'val_ppl', 'val_auc', 'metrics', 'lnn_stats']
    
    for i, entry in enumerate(data):
        # 检查必需字段
        for field in required_fields:
            if field not in entry:
                print(f"错误：第{i}条记录缺少必需字段'{field}'")
                return False
        
        # 检查数据类型
        if not isinstance(entry['epoch'], (int, float)):
            print(f"错误：第{i}条记录的epoch字段类型错误")
            return False
        
        if not isinstance(entry['loss'], (int, float)):
            print(f"错误：第{i}条记录的loss字段类型错误")
            return False
    
    print(f"日志数据验证通过：{len(data)}条记录")
    return True


def extract_data_range(data: List[Dict[str, Any]], start_epoch: int = None, end_epoch: int = None) -> List[Dict[str, Any]]:
    """
    提取指定轮次范围的日志数据
    
    参数:
        data: 完整的日志数据
        start_epoch: 开始轮次（包含）
        end_epoch: 结束轮次（包含）
    
    返回:
        筛选后的日志数据
    """
    if not data:
        return []
    
    filtered_data = []
    
    for entry in data:
        epoch = entry.get('epoch', 0)
        
        # 检查轮次范围
        if start_epoch is not None and epoch < start_epoch:
            continue
        if end_epoch is not None and epoch > end_epoch:
            continue
            
        filtered_data.append(entry)
    
    print(f"提取数据范围 [epoch {start_epoch}-{end_epoch}]：{len(filtered_data)}条记录")
    return filtered_data


def get_log_statistics(data: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    获取日志数据的基本统计信息
    
    参数:
        data: 日志数据列表
    
    返回:
        统计信息字典
    """
    if not data:
        return {}
    
    epochs = [entry.get('epoch', 0) for entry in data]
    losses = [entry.get('loss', 0) for entry in data]
    
    stats = {
        'total_entries': len(data),
        'epoch_range': {
            'min': min(epochs),
            'max': max(epochs),
            'span': max(epochs) - min(epochs) + 1,
        },
        'loss_stats': {
            'min': min(losses),
            'max': max(losses),
            'avg': sum(losses) / len(losses),
        },
        'has_validation': any('val_top1' in entry or 'val_ppl' in entry or 'val_auc' in entry for entry in data),
        'has_lnn_stats': any('lnn_stats' in entry and entry['lnn_stats'] for entry in data),
        'has_efficiency_metrics': any('metrics' in entry and entry['metrics'] for entry in data),
    }
    
    return stats
