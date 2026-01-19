@echo off
REM 多视角RobustGoICP配准运行脚本

cd /d "%~dp0"

REM 检查可执行文件
if not exist "build\Release\MultiviewGoICP.exe" (
    echo Error: MultiviewGoICP.exe not found!
    echo Please build the project first:
    echo   cd build
    echo   cmake ..
    echo   cmake --build . --config Release
    pause
    exit /b 1
)

REM 设置参数
set DATA_FOLDER=.\teacher
set FILE_PATTERN=3D_pcd%%d.pcd
set NUM_VIEWS=7
set OUTPUT_DIR=multiview_output
set CONFIG_FILE=config_multiview.txt
set VERBOSE_FLAG=
REM 如需详细输出，取消下一行注释：
REM set VERBOSE_FLAG=-v

echo ========================================
echo Multi-view Registration using RobustGoICP
echo ========================================
echo.
echo Data folder: %DATA_FOLDER%
echo File pattern: %FILE_PATTERN%
echo Number of views: %NUM_VIEWS%
echo Output dir: %OUTPUT_DIR%
echo.

REM 运行配准
build\Release\MultiviewGoICP.exe ^
    -d "%DATA_FOLDER%" ^
    -p "%FILE_PATTERN%" ^
    -n %NUM_VIEWS% ^
    -o "%OUTPUT_DIR%" ^
    -c "%CONFIG_FILE%" %VERBOSE_FLAG%

echo.
echo ========================================
echo Done! Results saved to: %OUTPUT_DIR%
echo ========================================

pause
