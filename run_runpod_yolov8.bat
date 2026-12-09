@echo off
chcp 65001 > nul
title E.S.I.S Plan A: YOLOv8s (RunPod Terminal Patrol)
cls

echo ===============================================================================
echo   E.S.I.S (Electronic Smoking Identification System)
echo   PLAN A: RunPod Terminal Patrol - Versi YOLOv8s (New Era Grey v2 ONNX)
echo ===============================================================================
echo.
echo  Target Kamera : 2 Kamera (Lab Sisdig & Lab Riset Lt 5)
echo  Model Rokok   : YOLOv8s (Model_Rokok_YOLOv8_Grey_v2.onnx)
echo  Human Gate    : Aktif (Gated Inference + Auto-Sleep 1 Menit)
echo  API Server    : http://localhost:8001/
echo  Stream MJPEG  : http://localhost:8001/stream
echo.
echo  Catatan: Pastikan model YOLOv8 telah dilatih via notebook RunPod.
echo           Jika belum ada, sistem akan otomatis melakukan fallback aman.
echo ===============================================================================
echo.

cd /d "%~dp0"
python main_runpod.py --cigar-model yolov8_v2 --person-model yolov8s --channel 101 --api-port 8001 --no-pinggy %*

pause
