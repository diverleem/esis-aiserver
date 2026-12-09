#!/usr/bin/env bash
# ===============================================================================
# E.S.I.S Plan A - Versi CLI / Headless Launcher (RunPod Cloud GPU)
# Menjalankan Patroli 2 Kamera Serentak tanpa GUI + API Server + Pinggy
# ===============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

exec bash run_runpod.sh "$@"
