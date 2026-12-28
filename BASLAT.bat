@echo off
cd /d "%~dp0"
chcp 65001 >nul
title SiriuS Secp256k1 Puzzle Hunter v235
echo =======================================================
echo    SiriuS Secp256k1 Puzzle Hunter (v235)
echo =======================================================
echo.
echo [1/2] Yerel Native OpenCL GPU Koprusu + HTTP Sunucusu Baslatiliyor (127.0.0.1:8000)...
start "" cmd /c "timeout /t 2 /nobreak >nul && start "" http://localhost:8000/"
echo [2/2] Tarayici Aciliyor: http://localhost:8000/
echo.
echo Kapatmak icin bu pencereyi kapatabilirsiniz.
echo -------------------------------------------------------
python -B sirius_opencl_bridge.py 8000
pause
