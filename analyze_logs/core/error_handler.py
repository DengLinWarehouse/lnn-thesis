#!/usr/bin/env python3
"""
新手友好的错误处理模块
提供清晰的错误信息和解决建议
"""

import traceback
from pathlib import Path
from typing import Optional, Dict, List, Any, Tuple
import json


class FriendlyErrorHandler:
    """新手友好的错误处理器"""
    
    def __init__(self):
        self.error_solutions = {
            "FileNotFoundError": {
                "title": "📁 文件未找到",
                "common_causes": [
                    "训练日志文件不存在",
                    "路径不正确",
                    "文件被移动或删除"
                ],
                "solutions": [
                    "检查文件路径是否正确",
                    "确认训练已完成并生成日志文件",
                    "使用'快速分析'模式自动搜索日志文件",
                    "检查是否在正确的项目目录下运行"
                ]
            },
            "JSONDecodeError": {
                "title": "📄 JSON文件格式错误",
                "common_causes": [
                    "训练日志文件损坏",
                    "训练过程中断导致文件不完整",
                    "文件格式不是有效的JSON"
                ],
                "solutions": [
                    "重新运行训练生成新的日志文件",
                    "检查训练是否正常完成",
                    "尝试使用文本编辑器查看文件内容",
                    "删除损坏的日志文件，重新训练"
                ]
            },
            "KeyError": {
                "title": "🔑 数据字段缺失",
                "common_causes": [
                    "日志文件版本过旧",
                    "训练配置与分析工具不匹配",
                    "日志文件内容不完整"
                ],
                "solutions": [
                    "更新分析工具到最新版本",
                    "使用较新版本的训练代码重新训练",
                    "检查训练配置是否启用了所需功能",
                    "联系技术支持获取帮助"
                ]
            },
            "ImportError": {
                "title": "📦 模块导入失败",
                "common_causes": [
                    "缺少必要的Python依赖包",
                    "Python环境配置不正确",
                    "包版本不兼容"
                ],
                "solutions": [
                    "运行: pip install -r requirements.txt",
                    "检查Python环境是否激活",
                    "更新相关依赖包到兼容版本",
                    "使用conda或virtualenv创建干净的环境"
                ]
            },
            "PermissionError": {
                "title": "🔒 权限错误",
                "common_causes": [
                    "没有文件读写权限",
                    "文件被其他程序占用",
                    "目录权限不足"
                ],
                "solutions": [
                    "使用管理员权限运行",
                    "关闭可能占用文件的其他程序",
                    "检查文件和目录的权限设置",
                    "更换到有写权限的目录"
                ]
            }
        }
    
    def handle_error(self, error: Exception, context: str = "", file_path: str = "") -> str:
        """
        处理错误并返回友好的错误信息
        
        参数:
            error: 异常对象
            context: 错误发生的上下文
            file_path: 相关文件路径
            
        返回:
            格式化的错误信息字符串
        """
        error_type = type(error).__name__
        error_message = str(error)
        
        # 获取预定义的解决方案
        solution_info = self.error_solutions.get(error_type, {
            "title": f"❌ {error_type}",
            "common_causes": ["未知错误类型"],
            "solutions": ["请联系技术支持", "提供完整的错误信息和操作步骤"]
        })
        
        # 构建友好的错误消息
        friendly_message = self._build_friendly_message(
            solution_info, error_message, context, file_path
        )
        
        # 记录详细错误信息
        self._log_detailed_error(error, context, file_path)
        
        return friendly_message
    
    def _build_friendly_message(self, solution_info: Dict, error_msg: str, 
                               context: str, file_path: str) -> str:
        """构建友好的错误消息"""
        lines = []
        
        # 错误标题
        lines.append("=" * 60)
        lines.append(f"🚨 {solution_info['title']}")
        lines.append("=" * 60)
        
        # 上下文信息
        if context:
            lines.append(f"📍 发生位置: {context}")
        if file_path:
            lines.append(f"📁 相关文件: {file_path}")
        
        # 错误详情
        lines.append(f"\n💬 错误详情: {error_msg}")
        
        # 可能原因
        lines.append(f"\n🤔 可能原因:")
        for cause in solution_info['common_causes']:
            lines.append(f"  • {cause}")
        
        # 解决方案
        lines.append(f"\n💡 解决方案:")
        for i, solution in enumerate(solution_info['solutions'], 1):
            lines.append(f"  {i}. {solution}")
        
        # 额外帮助
        lines.append(f"\n📞 需要帮助？")
        lines.append(f"  • 查看详细错误日志: error_log.txt")
        lines.append(f"  • 使用帮助功能: 选择菜单中的[4] 帮助文档")
        lines.append(f"  • 尝试示例模式: 选择菜单中的[5] 查看示例")
        
        lines.append("=" * 60)
        
        return "\n".join(lines)
    
    def _log_detailed_error(self, error: Exception, context: str, file_path: str):
        """记录详细的错误信息到日志文件"""
        try:
            error_log = {
                "error_type": type(error).__name__,
                "error_message": str(error),
                "context": context,
                "file_path": file_path,
                "traceback": traceback.format_exc(),
                "timestamp": str(Path().cwd())
            }
            
            log_file = Path("error_log.txt")
            
            # 追加错误信息
            with open(log_file, 'a', encoding='utf-8') as f:
                f.write(f"\n{'='*80}\n")
                f.write(f"错误时间: {error_log['timestamp']}\n")
                f.write(f"错误类型: {error_log['error_type']}\n")
                f.write(f"错误信息: {error_log['error_message']}\n")
                f.write(f"上下文: {error_log['context']}\n")
                f.write(f"文件路径: {error_log['file_path']}\n")
                f.write(f"详细堆栈:\n{error_log['traceback']}\n")
                
        except Exception:
            # 如果记录日志也失败，忽略错误
            pass
    
    def validate_environment(self) -> Dict[str, Any]:
        """验证运行环境并返回检查结果"""
        results = {
            "python_version": True,
            "required_packages": {},
            "project_structure": {},
            "permissions": {},
            "overall_status": True
        }
        
        # 检查Python版本
        import sys
        if sys.version_info < (3, 7):
            results["python_version"] = False
            results["overall_status"] = False
        
        # 检查必要包
        required_packages = ["pandas", "matplotlib", "numpy", "pathlib"]
        for package in required_packages:
            try:
                __import__(package)
                results["required_packages"][package] = True
            except ImportError:
                results["required_packages"][package] = False
                results["overall_status"] = False
        
        # 检查项目结构
        required_dirs = ["life_NN", "analyze_logs", "historical_data_analysis"]
        for dir_name in required_dirs:
            dir_path = Path(dir_name)
            results["project_structure"][dir_name] = dir_path.exists()
            if not dir_path.exists():
                results["overall_status"] = False
        
        # 检查写权限
        try:
            test_file = Path("test_write_permission.tmp")
            test_file.write_text("test")
            test_file.unlink()
            results["permissions"]["write_access"] = True
        except Exception:
            results["permissions"]["write_access"] = False
            results["overall_status"] = False
        
        return results
    
    def print_environment_report(self, results: Dict[str, Any]):
        """打印环境检查报告"""
        print("\n🔍 环境检查报告")
        print("=" * 50)
        
        # Python版本
        status = "✅" if results["python_version"] else "❌"
        print(f"{status} Python版本检查")
        
        # 必要包
        print(f"\n📦 Python包检查:")
        for package, available in results["required_packages"].items():
            status = "✅" if available else "❌"
            print(f"  {status} {package}")
        
        # 项目结构
        print(f"\n📁 项目结构检查:")
        for dir_name, exists in results["project_structure"].items():
            status = "✅" if exists else "❌"
            print(f"  {status} {dir_name}/")
        
        # 权限
        print(f"\n🔒 权限检查:")
        for perm, available in results["permissions"].items():
            status = "✅" if available else "❌"
            print(f"  {status} {perm}")
        
        # 总体状态
        if results["overall_status"]:
            print(f"\n🎉 环境检查通过！可以正常使用分析工具。")
        else:
            print(f"\n⚠️ 环境存在问题，可能影响工具正常运行。")
            print(f"💡 请根据上述检查结果安装缺失的依赖或修复问题。")


# 全局错误处理器实例
error_handler = FriendlyErrorHandler()


def safe_execute(func, *args, context="", file_path="", **kwargs):
    """
    安全执行函数，自动处理错误
    
    参数:
        func: 要执行的函数
        *args: 函数参数
        context: 执行上下文
        file_path: 相关文件路径
        **kwargs: 函数关键字参数
        
    返回:
        (success: bool, result: Any, error_msg: str)
    """
    try:
        result = func(*args, **kwargs)
        return True, result, ""
    except Exception as e:
        error_msg = error_handler.handle_error(e, context, file_path)
        return False, None, error_msg


def check_file_exists(file_path: str) -> Tuple[bool, str]:
    """
    检查文件是否存在，提供友好的错误信息
    
    参数:
        file_path: 文件路径
        
    返回:
        (exists: bool, message: str)
    """
    path = Path(file_path)
    
    if not path.exists():
        return False, f"❌ 文件不存在: {file_path}\n💡 请检查路径或使用'快速分析'模式自动搜索"
    
    if not path.is_file():
        return False, f"❌ 路径不是文件: {file_path}\n💡 请确认路径指向正确的文件"
    
    try:
        with open(path, 'r') as f:
            f.read(1)  # 尝试读取一个字符
        return True, f"✅ 文件检查通过: {file_path}"
    except PermissionError:
        return False, f"❌ 无权限读取文件: {file_path}\n💡 请检查文件权限或使用管理员运行"
    except Exception as e:
        return False, f"❌ 文件访问错误: {str(e)}\n💡 文件可能损坏或被占用"
