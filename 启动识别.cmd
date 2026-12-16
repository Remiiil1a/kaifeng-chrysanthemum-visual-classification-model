@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" (
  echo Missing project virtual environment: .venv
  echo Create it and install code\requirements.txt first.
  pause
  exit /b 1
)
if exist "code\gui.py" goto :launch
echo Missing code\gui.py
pause
exit /b 1

:launch
start "" ".venv\Scripts\pythonw.exe" "code\gui.py" %*
exit /b 0
