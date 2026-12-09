@echo off
chcp 65001 > nul
title E.S.I.S Plan A: GUI Monitor (2 Kamera Serentak)
cls

echo ===============================================================================
echo   E.S.I.S (Electronic Smoking Identification System)
echo   PLAN A: RunPod / GPU Inference - VERSI GUI MONITOR (2 Kamera Serentak)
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
echo  Kontrol Keyboard di Monitor GUI:
echo   [0] : Tampilan Split 2 Kamera
echo   [1] : Fokus Kamera 1 (Lab Sistem Digital)
echo   [2] : Fokus Kamera 2 (Lab Riset Lantai 5)
echo   [V] : Ganti tampilan (Split -^> Cam 1 -^> Cam 2)
echo   [M] : Alihkan antara Stream Live dan Mock Webcam
echo   [C] : Ganti Channel (101 HD ^<^-^> 102 Substream)
echo   [S] : Bangunkan kamera dari mode Auto-Sleep
echo   [R] : Muat ulang database wajah mahasiswa (.npz)
echo   [T] : Picu simulasi tes pelanggaran manual
echo   [Q] : Keluar dari program
echo ===============================================================================
echo.

cd /d "%~dp0"
python main_runpod_gui.py --cigar-model v2_onnx --person-model yolov8s --channel 101 --api-port 8001 --no-pinggy %*

pause
