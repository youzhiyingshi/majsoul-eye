@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
cd /d "%~dp0.."
echo Starting diagnostic advisor...
echo Minimize this console window so it does not cover the game.
".venv\Scripts\python.exe" "%~dp0run_diag.py" --self-check %*
echo.
echo Diagnostic process ended.
pause
