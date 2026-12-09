@echo off
chcp 65001 > nul
title E.S.I.S Plan A: CLI Terminal Mode (2 Kamera Serentak)
cls

echo ===============================================================================
echo   E.S.I.S (Electronic Smoking Identification System)
echo   PLAN A: RunPod / GPU Inference - VERSI CLI TERMINAL (2 Kamera Serentak)
echo ===============================================================================
echo.
echo  Target Kamera : 2 Kamera (Lab Sistem Digital ^& Lab Riset Lt 5)
echo  Model Rokok   : New Era Grey v2 ONNX (Model_Rokok_Esis_New_Era_Grey_v2.onnx)
echo  Stream Source : Pinggy Pro HLS Port 8888 (fdxuqgcmfo.a.pinggy.link)
echo  Gated AI      : AI Rokok ^& Wajah HANYA jalan jika terdeteksi manusia
echo  Auto-Sleep    : Jika nihil manusia 10 detik -^> AI Rokok/Wajah tidur 1 menit
echo  API Server    : http://localhost:8001/
echo  Stream MJPEG  : http://localhost:8001/stream
echo.
echo  Tekan Ctrl+C di terminal untuk berhenti kapan saja.
echo ===============================================================================
echo.

cd /d "%~dp0"
python main_runpod_cli.py --cigar-model v2_onnx --person-model yolov8s --channel 101 --api-port 8001 --no-pinggy %*

pause
