@echo off
REM ==========================================================================
REM 生命神经网络全功能集成测试 - Windows启动脚本
REM ==========================================================================

echo.
echo ╔══════════════════════════════════════════════════════════════╗
echo ║  🧬 生命神经网络全功能集成测试                              ║
echo ╚══════════════════════════════════════════════════════════════╝
echo.

REM 切换到项目根目录
cd /d "%~dp0"

REM 激活conda虚拟环境
echo 🔧 激活虚拟环境: life_nn
call conda activate life_nn
if %errorlevel% neq 0 (
    echo ❌ 虚拟环境激活失败，请确保已创建 life_nn 环境
    echo 💡 创建命令: conda create -n life_nn python=3.9
    pause
    exit /b 1
)

REM 检查Python环境
python --version > nul 2>&1
if %errorlevel% neq 0 (
    echo ❌ Python未安装或不在PATH中
    pause
    exit /b 1
)

echo ✅ Python环境检测完成
echo.

REM 运行集成测试
echo 🚀 启动集成测试...
echo.
python run_full_integration_test.py

REM 检查退出码
if %errorlevel% equ 0 (
    echo.
    echo ✅ 集成测试完成！
) else (
    echo.
    echo ❌ 集成测试失败，请查看日志
)

echo.
echo 按任意键退出...
pause > nul

