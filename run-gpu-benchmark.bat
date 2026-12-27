@echo off
setlocal

where wsl.exe >nul 2>nul
if errorlevel 1 (
    echo Windows Subsystem for Linux is not installed.
    echo Install WSL and an Ubuntu distribution, then open this file again.
    pause
    exit /b 1
)

for /f "delims=" %%I in ('wsl.exe --exec wslpath -u "%~dp0." 2^>nul') do set "REPO_WSL=%%I"
if not defined REPO_WSL (
    echo Could not translate this folder into a WSL path.
    echo Make sure WSL is installed and this project is on a mounted Windows drive.
    pause
    exit /b 1
)

wsl.exe --cd "%REPO_WSL%" -- bash ./run-gpu-benchmark.sh %*
if errorlevel 1 (
    echo.
    echo The GPU benchmark did not complete. Read the messages above.
    pause
    exit /b 1
)
