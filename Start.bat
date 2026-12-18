@echo off
rem Arabic Lecture Transcriber - Made by Ahmad Shams - itcmahmad@gmail.com
chcp 65001 >nul
title Arabic Lecture Transcriber
cd /d "%~dp0"

if not exist "%~dp0.setup-complete" (
    powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup\bootstrap.ps1"
    if errorlevel 1 (
        echo.
        echo Setup did not finish. Check your internet connection and run Start.bat again:
        echo it continues from where it stopped.
        pause
        exit /b 1
    )
)

"%~dp0python\python.exe" "%~dp0app\server.py"
if errorlevel 1 pause
