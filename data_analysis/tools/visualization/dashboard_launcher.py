"""
启动交互式实验分析仪表板

使用方法:
    python historical_data_analysis/run_dashboard.py

或者直接使用streamlit:
    streamlit run historical_data_analysis/interactive_dashboard.py

功能:
- 自动检查依赖包
- 启动Streamlit服务器
- 提供便捷的访问方式
"""
import subprocess
import sys
from pathlib import Path
import importlib.util


def check_dependencies():
    """检查必要的依赖包"""
    required_packages = [
        'streamlit',
        'plotly',
        'pandas',
        'numpy',
        'scipy',
        'seaborn',
        'matplotlib'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        if importlib.util.find_spec(package) is None:
            missing_packages.append(package)
    
    if missing_packages:
        print("❌ 缺少以下依赖包:")
        for package in missing_packages:
            print(f"   - {package}")
        print("\n请安装缺少的包:")
        print(f"   pip install {' '.join(missing_packages)}")
        return False
    
    print("✅ 所有依赖包已安装")
    return True


def main():
    """主函数"""
    print("🧠 生命神经网络实验分析仪表板启动器")
    print("=" * 50)
    
    # 检查依赖
    if not check_dependencies():
        sys.exit(1)
    
    # 获取脚本路径
    script_dir = Path(__file__).parent
    dashboard_script = script_dir / "interactive_dashboard.py"
    
    if not dashboard_script.exists():
        print(f"❌ 找不到仪表板脚本: {dashboard_script}")
        sys.exit(1)
    
    print(f"📊 启动仪表板: {dashboard_script}")
    print("🌐 浏览器将自动打开，如未打开请访问: http://localhost:7890")
    print("⏹️  按 Ctrl+C 停止服务器")
    print("-" * 50)
    
    try:
        # 启动Streamlit服务器
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", 
            str(dashboard_script),
            "--server.port", "7890",
            "--server.address", "localhost",
            "--browser.gatherUsageStats", "false"
        ], check=True)
    except KeyboardInterrupt:
        print("\n👋 仪表板已停止")
    except subprocess.CalledProcessError as e:
        print(f"❌ 启动失败: {e}")
        sys.exit(1)
    except FileNotFoundError:
        print("❌ 找不到streamlit命令，请确保已安装streamlit:")
        print("   pip install streamlit")
        sys.exit(1)


if __name__ == "__main__":
    main()
