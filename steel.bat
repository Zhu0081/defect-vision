@echo off
cd /d "%~dp0"
python -m scripts.steel_console
if errorlevel 1 pause
