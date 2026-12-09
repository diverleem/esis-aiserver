#!/usr/bin/env bash
# ===============================================================================
# E.S.I.S Plan A - Launcher Khusus YOLOv8 (Cloud GPU RunPod)
# Default: YOLOv8s - Grey v2 (ONNX).
# Opsi v3 via: bash run_runpod_yolov8.sh --v3
# ===============================================================================
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

MODEL="yolov8_v2"
PASSTHROUGH_ARGS=()
for arg in "$@"; do
    if [[ "$arg" == "--v2" ]]; then
        MODEL="yolov8_v2"
    elif [[ "$arg" == "--v3" ]]; then
        MODEL="yolov8_v3"
    else
        PASSTHROUGH_ARGS+=("$arg")
    fi
done

echo "==============================================================================="
echo "   E.S.I.S Plan A: Menjalankan Model Rokok YOLOv8s ($MODEL)"
echo "==============================================================================="

exec bash run_runpod.sh --cigar-model "$MODEL" "${PASSTHROUGH_ARGS[@]}"
