@echo off
setlocal
cd /d "%~dp0"
if not exist "venv\demo\Scripts\python.exe" (
    where py >nul 2>&1
    if errorlevel 1 (
        python -m venv "venv\demo"
    ) else (
        py -3 -m venv "venv\demo"
    )
    if errorlevel 1 goto failed
)
"venv\demo\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements-demo.txt
if errorlevel 1 goto failed
"venv\demo\Scripts\python.exe" scripts\quick_demo.py
if errorlevel 1 goto failed
exit /b 0
:failed
echo Demo could not start. Check Python installation and network, then try again.
pause
exit /b 1
