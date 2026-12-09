# E.S.I.S Plan A - RunPod Cloud GPU (Pure ONNX Pipeline - 2 Kamera Serentak)

Paket mandiri (*self-contained*) untuk inferensi Cloud GPU di RunPod menggunakan **arsitektur ONNX Runtime** dengan akselerasi NVIDIA TensorRT / CUDAExecutionProvider, mendukung pemantauan **2 kamera serentak (Lab Sistem Digital & Lab Riset Lantai 5)** dengan mekanisme **Gated Inference** hemat daya.

---

## 1. Arsitektur Model Pipeline

1. **Human Detection & Tracking**: `yolov8s.onnx` (atau `yolov8n.onnx`) dengan IoU & Centroid Tracker.
2. **Cigarette Detection**: `Model_Rokok_Esis_New_Era_Grey_v2.onnx` (`v2_onnx`, default) atau `.pt` (`v2`).
3. **Face Detection**: `face_detection_yunet_2023mar.onnx` (YuNet ONNX).
4. **Face Embedding**: `facenet.onnx` (512-dim embedding) dicocokkan dengan basis data 38 mahasiswa (`data_wajah_facenet_mtcnn.npz`).

---

## 2. Target 2 Kamera Pemantauan Serentak

1. **Lab Sistem Digital** (ID: 40, path: `cam_lab_sistem_digital`)
2. **Lab Riset Lantai 5** (ID: 38, path: `cam_lab_riset_lt_5`)

URL Stream Utama: HLS Port 8888 via Pinggy Pro `https://fdxuqgcmfo.a.pinggy.link/` (sinkron otomatis dari tabel Supabase `streaming`).

---

## 3. Logika Pintar Gated Inference & Auto-Sleep

- **Human Gated Inference**: Model AI Rokok dan Wajah **HANYA** dijalankan jika model deteksi manusia mendeteksi kehadiran orang pada kamera tersebut.
- **Auto-Sleep 1 Menit**: Jika pada suatu kamera tidak terdeteksi manusia selama **10 detik kontinu**, model AI Rokok dan Wajah pada kamera tersebut **dimatikan selama 1 menit (60 detik)** untuk menghemat daya komputasi GPU/CPU.
- **Verifikasi Pelanggaran**:
  - Durasi rokok terverifikasi kontinu minimal 3,0 detik.
  - Wajah tidak terdaftar setelah buffer 3 detik dibatalkan secara otomatis (hanya mahasiswa terdaftar yang dilaporkan).
  - Jeda / Cooldown 1 jam per mahasiswa pelanggar.
  - NIM (`student_id`), Jurusan, dan Email mahasiswa terisi otomatis dari basis data Supabase.

---

## 4. Cara Menjalankan Plan A (Versi GUI & CLI)

### A. Versi GUI (Monitor Display Interaktif - Windows / Linux Desktop):
- **Windows (Live Stream)**: Dobel-klik `run_runpod_gui.bat` (atau jalankan `python main_runpod_gui.py`).
- **Windows (Mock Webcam Uji Coba)**: Dobel-klik `run_runpod_mock_gui.bat` (atau jalankan `python main_runpod_gui.py --mock`).
- **Linux Desktop**: `bash run_runpod_gui.sh`
- *Catatan*: Mode GUI membutuhkan paket `opencv-python` (non-headless). Jika di laptop sebelumnya terpasang `opencv-python-headless`, jalankan `pip install opencv-python`.

**Kontrol Keyboard pada Window GUI Plan A:**
- `[0]`: Tampilan Split 2 Kamera (Default)
- `[1]` / `[2]`: Fokus Kamera 1 (Lab Sisdig) / Kamera 2 (Lab Riset Lt 5)
- `[V]` / `[N]` / `[P]`: Cycle tampilan (Split ↔ Kamera 1 ↔ Kamera 2)
- `[M]`: Toggle antara Stream Live (Pinggy/RTSP) dan Mock Webcam
- `[C]`: Ganti Channel stream (`101` HD ↔ `102` Substream)
- `[S]`: Bangunkan kamera dari mode Auto-Sleep
- `[R]`: Muat ulang database wajah mahasiswa (`.npz`) & cache Supabase
- `[T]`: Picu simulasi pelanggaran manual langsung
- `[Q]` / `[ESC]`: Keluar dari program dengan aman

### B. Versi CLI (Terminal Headless - RunPod Cloud GPU / Windows Terminal):
- **Di RunPod Linux (Cloud GPU)**:
  ```bash
  bash run_runpod_cli.sh
  # atau: bash run_runpod.sh
  ```
- **Di Terminal Windows**:
  - Dobel-klik `run_runpod_cli.bat` atau `run_runpod_terminal.bat` (tambahkan `--mock` jika ingin simulasi).
  - Atau langsung via Python: `python main_runpod_cli.py --no-pinggy`

---

### C. Parameter Command Line (`main_runpod.py` / `main_runpod_gui.py` / `main_runpod_cli.py`)

| Parameter | Opsi / Nilai | Penjelasan |
| :--- | :--- | :--- |
| `--gui` / `--cli` / `--headless` | flag | Memilih mode GUI Monitor atau CLI Terminal Headless (default `main_runpod.py`: CLI) |
| `--cigar-model` | `v2_onnx` (default), `v2`, `v3_onnx`, `v3`, `v1`, atau path file `.onnx` / `.pt` | Memilih model deteksi rokok |
| `--person-model` | `yolov8s` (default), `yolov8n` | Model deteksi manusia |
| `--conf-smoke` | `0.25` (default) | Ambang batas deteksi rokok |
| `--conf-person` | `0.20` (default) | Ambang batas deteksi manusia |
| `--smoke-sec` | `3.0` (default) | Durasi rokok kontinu verifikasi pelanggaran |
| `--mock` | flag | Mengaktifkan mode simulasi (webcam laptop + kamera mock) |
| `--test-sim-sec` | `0` (default) | Picu simulasi pelanggaran otomatis setelah N detik |

---

### D. Monitor Video Wall (MJPEG Stream)
Buka di browser saat server aktif:
- Stream MJPEG 2 Kamera: `http://localhost:8001/stream`
- Status API: `http://localhost:8001/status`
- Snapshot: `http://localhost:8001/snapshot`
- Telemetri Real-time: `http://localhost:8001/telemetry`
