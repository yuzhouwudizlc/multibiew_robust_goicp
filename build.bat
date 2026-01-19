@echo off
REM 编译多视角RobustGoICP

cd /d "%~dp0"

echo ========================================
echo Building MultiviewRobustGoICP
echo ========================================

REM 创建build目录
if not exist "build" mkdir build
cd build

REM 运行CMake配置
echo Running CMake...
cmake .. -G "Visual Studio 17 2022" -A x64

if %ERRORLEVEL% NEQ 0 (
    echo CMake configuration failed!
    pause
    exit /b 1
)

REM 编译Release版本
echo.
echo Building Release...
cmake --build . --config Release

if %ERRORLEVEL% NEQ 0 (
    echo Build failed!
    pause
    exit /b 1
)

echo.
echo ========================================
echo Build successful!
echo Executable: build\Release\MultiviewGoICP.exe
echo ========================================

cd ..
pause
