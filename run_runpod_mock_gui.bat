@echo off
chcp 65001 > nul
title E.S.I.S Plan A: Mock GUI Mode (Uji Coba Webcam / Simulasi)
cls

echo ===============================================================================
echo   E.S.I.S (Electronic Smoking Identification System)
echo   PLAN A: VERSI GUI MONITOR - MODE MOCK (UJI COBA WEBCAM / SIMULASI)
echo ===============================================================================
echo.
echo  Mode ini menggunakan Webcam Laptop (Kamera 1) ^& Standby Mock (Kamera 2).
echo  Cocok untuk pengujian pipeline Plan A (Gated Inference + Auto-Sleep) di rumah.
echo.
echo  Kontrol Keyboard di Monitor GUI:
echo   [0] : Split 2 Kamera  ^|  [1]/[2] : Fokus Kamera 1/2  ^|  [V] : Cycle View
echo   [M] : Toggle Mock/Live  ^|  [S] : Wake Auto-Sleep  ^|  [R] : Reload DB Wajah
echo   [T] : Picu simulasi pelanggaran manual  ^|  [Q] : Keluar
echo ===============================================================================
echo.

cd /d "%~dp0"
python main_runpod_gui.py --mock --cigar-model v2_onnx --person-model yolov8s --api-port 8001 --no-pinggy %*

pause
