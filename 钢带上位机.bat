@echo off
setlocal
cd /d "%~dp0"
set "UI=src\csharp\DefectVision.UI"
set "DLL=%UI%\bin\SteelSix\net8.0-windows\DefectVision.UI.dll"
if not exist "%DLL%" (
  dotnet build "%UI%\DefectVision.UI.csproj" -c SteelSix -p:Optimize=true -p:NuGetAudit=false -p:UseSharedCompilation=false
  if errorlevel 1 goto failed
)
python -B -c "import cv2,numpy;from src.service.steel import load_model,texture_model;load_model();texture_model();texture_model('regions6.onnx');texture_model('fine6.onnx')"
if errorlevel 1 goto failed
dotnet "%DLL%" --steel
if not errorlevel 1 exit /b 0
:failed
echo Check Python dependencies and .NET 8 Desktop Runtime.
pause
exit /b 1

