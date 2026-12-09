#!/usr/bin/env bash
# ===============================================================================
# E.S.I.S Plan A - Versi GUI Monitor Launcher (Linux Desktop / X11)
# Menjalankan Patroli 2 Kamera Serentak + Display Window GUI Interaktif
# ===============================================================================

set -e

echo "==============================================================================="
echo "   E.S.I.S (Electronic Smoking Identification System)"
echo "   PLAN A: VERSI GUI MONITOR (2 Kamera Serentak)"
echo "==============================================================================="

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [ -z "${DISPLAY:-}" ]; then
    echo "[PERINGATAN] Variabel DISPLAY tidak terdeteksi. Mode GUI memerlukan X11/desktop aktif."
    echo "             Untuk server RunPod tanpa monitor, gunakan: bash run_runpod_cli.sh"
fi

echo "[*] Memulai E.S.I.S Plan A (Versi GUI)..."
echo "    Kontrol Keyboard: [0] Split | [1/2] Fokus Cam | [V] Cycle | [M] Mock | [C] Ch | [S] Wake | [R] Reload | [T] Test | [Q] Quit"
echo ""

python3 main_runpod_gui.py --cigar-model v2_onnx --person-model yolov8s --channel 101 --api-port 8001 "$@"
