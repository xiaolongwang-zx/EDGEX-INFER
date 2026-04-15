@echo off
REM EdgeX-Infer Windows build script
REM Requires: CMake, Visual Studio 2019+, OpenCV

setlocal

set SCRIPT_DIR=%~dp0
set PLATFORM_DIR=%SCRIPT_DIR%..
set BUILD_DIR=%PLATFORM_DIR%\build

set BUILD_TYPE=Release
set OPENCV_DIR=
set ENABLE_NVIDIA=OFF
set ENABLE_OPENVINO=OFF
set GENERATOR=Visual Studio 17 2022

:parse_args
if "%~1"=="" goto :build
if "%~1"=="--opencv"   (set OPENCV_DIR=%~2& shift & shift & goto :parse_args)
if "%~1"=="--nvidia"   (set ENABLE_NVIDIA=ON& shift & goto :parse_args)
if "%~1"=="--openvino" (set ENABLE_OPENVINO=ON& shift & goto :parse_args)
if "%~1"=="--debug"    (set BUILD_TYPE=Debug& shift & goto :parse_args)
if "%~1"=="--vs2019"   (set GENERATOR=Visual Studio 16 2019& shift & goto :parse_args)
if "%~1"=="--help" goto :usage
if "%~1"=="-h"     goto :usage
echo Unknown argument: %~1
goto :usage

:usage
echo Usage: build.bat [options]
echo.
echo Options:
echo   --opencv ^<path^>   OpenCV install path
echo   --nvidia           Enable NVIDIA CUDA backend
echo   --openvino         Enable OpenVINO backend
echo   --debug            Build Debug instead of Release
echo   --vs2019           Use Visual Studio 2019 generator
echo.
echo Examples:
echo   build.bat --opencv C:\opencv\build
echo   build.bat --opencv C:\opencv\build --nvidia
echo   build.bat --opencv C:\opencv\build --openvino
exit /b 1

:build
if not exist "%BUILD_DIR%" mkdir "%BUILD_DIR%"
cd /d "%BUILD_DIR%"

set CMAKE_ARGS=-G "%GENERATOR%" -A x64
set CMAKE_ARGS=%CMAKE_ARGS% -DEDGEX_BACKEND_NVIDIA=%ENABLE_NVIDIA%
set CMAKE_ARGS=%CMAKE_ARGS% -DEDGEX_BACKEND_OPENVINO=%ENABLE_OPENVINO%
if not "%OPENCV_DIR%"=="" set CMAKE_ARGS=%CMAKE_ARGS% -DOpenCV_DIR=%OPENCV_DIR%

echo [EdgeX-Windows] Configuring...
cmake "%PLATFORM_DIR%" %CMAKE_ARGS%

echo [EdgeX-Windows] Building %BUILD_TYPE%...
cmake --build . --config %BUILD_TYPE%

echo [EdgeX-Windows] Build complete: %BUILD_DIR%\%BUILD_TYPE%
echo   edgex.dll: %BUILD_DIR%\%BUILD_TYPE%\edgex.dll
