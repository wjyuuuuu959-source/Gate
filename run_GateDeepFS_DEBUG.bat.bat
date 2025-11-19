@echo off
title GateDeepFS - Debug Mode
echo ============================================
echo 🧠 GateDeepFS 一键运行 (调试模式)
echo ============================================

:: 设置项目路径（必须改成你的）
set "PROJECT_DIR=C:\Users\25985\Desktop\GateDeepFS_Project"

:: Conda 环境名
set "ENV_NAME=GateDeepFS"
:: Python 版本
set "PY_VER=3.10.10"

:: Step 1. 检查项目路径是否存在
if not exist "%PROJECT_DIR%" (
    echo ❌ 项目路径不存在: %PROJECT_DIR%
    pause
    exit /b
)

cd /d "%PROJECT_DIR%"
echo ✅ 当前目录: %cd%

:: Step 2. 检查 conda 是否可用
where conda >nul 2>nul
if errorlevel 1 (
    echo ❌ 未找到 conda，请检查 Anaconda 是否安装。
    echo 👉 建议在“Anaconda Prompt”中重新运行本脚本。
    pause
    exit /b
)
echo ✅ 已检测到 conda。

:: Step 3. 检查并创建环境
echo.
echo 🔍 检查环境 "%ENV_NAME%" 是否存在...
conda env list | findstr /C:"%ENV_NAME%" >nul
if errorlevel 1 (
    echo ⚙️ 未检测到环境，正在创建...
    call conda create -y -n %ENV_NAME% python=%PY_VER%
) else (
    echo ✅ 环境已存在，跳过创建。
)

:: Step 4. 激活环境
echo.
echo 🚀 激活环境中...
call conda activate %ENV_NAME%
if errorlevel 1 (
    echo ❌ 激活失败！可能原因：
    echo    1. 当前不是 Anaconda Prompt 终端
    echo    2. Conda 未正确初始化
    echo 👉 解决：请在“Anaconda Prompt”中运行此脚本。
    pause
    exit /b
)

:: Step 5. 安装依赖
if exist "%PROJECT_DIR%\requirements.txt" (
    echo 📦 安装 requirements.txt 依赖...
    pip install -r requirements.txt
) else (
    echo 📦 未检测到 requirements.txt，安装基础依赖...
    pip install numpy pandas scikit-learn torch torchvision matplotlib seaborn tqdm
)

:: Step 6. 运行主程序
echo.
echo ============================================
echo ▶️ 运行 main.py ...
echo 💡 解决 OpenMP 初始化冲突...
set KMP_DUPLICATE_LIB_OK=TRUE
echo ============================================
python "%PROJECT_DIR%\main.py"  :: 使用绝对路径并加引号更健壮
                                :: 请确保您的 main.py 就在 PROJECT_DIR 目录下

if errorlevel 1 (
    echo ❌ main.py 执行失败！
) else (
    echo ✅ main.py 执行完成！
)

echo ============================================
echo ✅ 调试结束，窗口保留。
echo ============================================
pause

