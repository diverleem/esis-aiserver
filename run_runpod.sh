#!/usr/bin/env bash
# ===============================================================================
# E.S.I.S Plan A - RunPod Cloud GPU Launcher (Terminal Mode)
# Menjalankan Patroli 2 Kamera Serentak + Gated Inference + API Server + Pinggy
# ===============================================================================

set -e

echo "==============================================================================="
echo "   E.S.I.S (Electronic Smoking Identification System)"
echo "   PLAN A: RunPod Cloud GPU Terminal Runner (2 Kamera Serentak)"
echo "==============================================================================="

# Pindah ke direktori skrip ini
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# 1. Cek & Install Requirements
echo ""
echo "[1/3] Memeriksa dependensi Python (requirements.txt)..."
python3 -c "import ultralytics, onnxruntime, cv2, boto3, requests" 2>/dev/null || {
    echo "      Menginstall pustaka dari requirements.txt..."
    pip install --upgrade pip
    pip install -r requirements.txt
}

which ssh >/dev/null 2>&1 || {
    echo "      Menginstall openssh-client untuk Pinggy..."
    apt-get update && apt-get install -y openssh-client
}

# 2. Cek Akselerasi GPU CUDA
echo ""
echo "[2/3] Memeriksa ketersediaan GPU NVIDIA CUDA..."
python3 -c "
import torch
if torch.cuda.is_available():
    print(f'      [CUDA GPU OK] {torch.cuda.get_device_name(0)}')
else:
    print('      [INFO] CUDA GPU tidak terdeteksi, berjalan pada CPU mode.')
"

# 3. Jalankan Patroli Headless Plan A (New Era Grey v2 ONNX)
echo ""
echo "[3/3] Memulai Patroli E.S.I.S Plan A..."
echo "      * Target Kamera : 2 Kamera (Lab Sistem Digital & Lab Riset Lt 5)"
echo "      * Streaming     : Pinggy Pro Port 8888 (fdxuqgcmfo.a.pinggy.link)"
echo "      * Model Rokok   : Model_Rokok_Esis_New_Era_Grey_v2.onnx (v2_onnx)"
echo "      * Gated AI      : Deteksi manusia aktif; AI rokok & wajah hanya jika ada orang"
echo "      * Auto-Sleep    : Jika nihil manusia 10s -> AI rokok & wajah tidur 1 menit"
echo "      * Video Wall    : http://localhost:8001/stream (MJPEG)"
echo "      * API Port      : 8001"
echo "      * Tekan Ctrl+C untuk keluar kapan saja."
echo "==============================================================================="
echo ""

python3 main_runpod.py --cigar-model v2_onnx --person-model yolov8s --channel 101 --api-port 8001 --headless "$@"
