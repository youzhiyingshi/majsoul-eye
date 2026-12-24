@echo off
setlocal
set "PY=%MAJSOUL_EYE_PY312%"
if "%PY%"=="" set "PY=%~dp0..\.vendor\python312\python.exe"
if not exist "%PY%" (
  echo Python 3.12 runtime not found: %PY% 1>&2
  exit /b 2
)
"%PY%" "%~dp0mortal_local_bot.py" %*
exit /b %ERRORLEVEL%
