# EOG Frontier — Rural Telehealth Biopotential Monitoring System

> **IEC 60601-1 Safety Notice:** Per Texas Instruments documentation, the **ADS1299EEGFE-PDK + MMB0 Rev D** stack is an engineering evaluation kit, **not** a certified medical device. See [docs/IEC_60601_SAFETY_BOUNDARIES.md](docs/IEC_60601_SAFETY_BOUNDARIES.md) and [docs/SIGNAL_ACQUISITION_AND_UI_GUIDE.md](docs/SIGNAL_ACQUISITION_AND_UI_GUIDE.md) for isolation, Type BF leakage, single-fault, skin-prep, and human-subject safety boundaries.

Full-stack prototype-evaluation telehealth platform built around locked **250 SPS** 2-channel differential EOG (`CH1 = H-EOG`, `CH2 = V-EOG`, `CH3–CH8 = 0x81` powered down).

## Key Documentation
- **[docs/SIGNAL_ACQUISITION_AND_UI_GUIDE.md](docs/SIGNAL_ACQUISITION_AND_UI_GUIDE.md)** — Complete operator SOP: pre-acquisition self-test, IEC 60601-1 safety, skin prep, 5-electrode placement, and every page/button/export across all 4 UI routes.
- **[docs/hardware_wiring_visual.html](docs/hardware_wiring_visual.html)** — Offline interactive photo wiring guide for `ESP32-S3-DevKitC-1 v1.1 (MCN8R8)` ↔ `TI ADS1299EEG FE Rev A + MMB0 Rev D` (`J3.4 DGND`, `J3.8 RESET`, separate `DC_IN 6V` + `UART` USB benchtop rules, and `J6/JP25` face placement).
- [docs/IEC_60601_SAFETY_BOUNDARIES.md](docs/IEC_60601_SAFETY_BOUNDARIES.md) & [docs/IEC_60601_PHYSICAL_TEST_AND_HIL_RUNBOOK.md](docs/IEC_60601_PHYSICAL_TEST_AND_HIL_RUNBOOK.md)
- [docs/PRD.md](docs/PRD.md) · [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) · [docs/API.md](docs/API.md)

## Repository Layout

| Path | Role |
| :--- | :--- |
| `docs/` | Operator guide, interactive wiring HTML, blueprint specs, and IEC 60601-1 / HIL runbooks |
| `firmware/esp32s3_ads1299/` | PlatformIO dual-mode `ESP32-S3-DevKitC-1 v1.1 (MCN8R8, 8 MB Flash + 8 MB OPI PSRAM)` + ADS1299 firmware (`CONFIG1=0x96`, locked **250 SPS**) + optional CLI Mode 1 bridge (`tools/serial_socketio_bridge.py`) |
| `backend/` | FastAPI + `python-socketio` ASGI server, direct USB serial manager & Mode 2 Wi-Fi coordinator (UDP `4210` LAN auto-discovery), timed recording (`30s–4 min`) with zero-filter pre-roll warm-up discard, **local SQLite (WAL + FK cascades)** portable plaintext UTF-8 JSON storage, causal `0.5–40 Hz` + period-aligned `50/60 Hz` notch pre-filter, `TwoStageDenoiser`, full-window EOG feature extractor, 4-branch ONNX Runtime / PyTorch inference, and A4 PDF report export (`matplotlib PdfPages`) |
| `training/` | Offline ML training, dataset adapters, MS synthetic biomarker synthesis, and ONNX export (strictly isolated from `backend/app/ml/`) |
| `frontend/` | Next.js 16 + React 19 + TypeScript strict + Tailwind v4 + Redux Toolkit workbench with **4 routes only** (`/`, `/patients`, `/analysis`, `/reports`), Protocol v2 full-screen oculomotor visual stimulus overlay, `10 s` default oscilloscope with scroll/pinch isolation & crosshair cursor, and **zero demo/mock data** |
| `artifacts/models/` | Pre-trained production weights committed for immediate clone-and-run (`manifest.json`, `.pt`, `.onnx`, ~3 MB total) |
| `backend/data/eog_frontier.db` | Pre-migrated portable SQLite database with plaintext UTF-8 JSON EOG waveforms (~22 MB; no encryption key required) |

## Required Environment Variables (`backend/.env` or shell)

Copy `backend/.env.example` to `backend/.env` (never commit secrets):

| Variable | Default / Example | Purpose |
| :--- | :--- | :--- |
| `DATABASE_URL` | `sqlite+aiosqlite:///./data/eog_frontier.db` | Local SQLite (WAL + FK cascades) default; supports `postgresql+asyncpg://...` |
| `MODEL_WEIGHTS_DIR` | `../artifacts/models` | Directory with `manifest.json` + SHA-256-verified `.pt` checkpoints. Without it, backend runs untrained scaffolds. |
| `EOG_PREFILTER_ENABLED` | `true` | Enables causal `0.5–40 Hz` Butterworth bandpass + notch strictly before `TwoStageDenoiser` |
| `EOG_NOTCH_HZ` | `50` | Selectable mains notch: `50` (India/EU/UK/Asia) or `60` (Americas) |
| `DEFAULT_SAMPLE_RATE_SPS` | `250` | Locked production sampling rate (`250` SPS only) |
| `ALLOW_BENCH_500SPS` | `false` | Optional non-production bench flag |
| `CORS_ORIGINS` | `http://localhost:3000,http://127.0.0.1:3000` | Allowed origins for FastAPI + Socket.IO |
| `PRIVACY_PSEUDONYM_SALT` | `change-me-in-production` | Optional HMAC salt used for non-reversible audit pseudonymization receipts |

*(Stored EOG signal payloads in `biopotential_epochs.raw_payload_ref` use portable plaintext UTF-8 JSON inside SQLite — no key file or external KMS is required to start the backend or read `backend/data/eog_frontier.db`.)*

## Run Commands

### 1. Database / Environment Setup
**Windows PowerShell (primary):**
```powershell
cd backend
Copy-Item .env.example .env
# Edit .env to uncomment MODEL_WEIGHTS_DIR=../artifacts/models and set EOG_NOTCH_HZ=50 (or 60)
```
**Optional PostgreSQL 16 via Docker Compose:**
```powershell
docker compose --profile postgres up --build
```
*(Zero-infrastructure SQLite creates `backend/data/eog_frontier.db` automatically on backend startup — no dummy rows are seeded.)*

### 2. Backend (FastAPI + Socket.IO + Trained Models)
**Windows PowerShell:**
```powershell
cd backend
$env:MODEL_WEIGHTS_DIR = "..\artifacts\models"
$env:EOG_NOTCH_HZ = "50"
uvicorn app.main:asgi_app --host 0.0.0.0 --port 8000 --reload
```
**Bash / macOS / Linux:**
```bash
cd backend
MODEL_WEIGHTS_DIR=../artifacts/models EOG_NOTCH_HZ=50 \
  uvicorn app.main:asgi_app --host 0.0.0.0 --port 8000 --reload
```
Verify health at `http://localhost:8000/api/v1/health` (confirm `is_untrained_scaffold: false`, `encrypted_at_rest: false`, `prefilter_config.notch_hz: 50`, and branch statuses `PD`/`AD`: `public_proxy_cv_trained`, `MS`: `synthetic_biomarker_baseline`, `ALS`: `experimental_low_sample`).

### 3. Frontend Clinician Workbench (4 Routes Only)
**Development (Windows PowerShell or Bash):**
```powershell
cd frontend
npm install
npm run dev
```
**Production build & start:**
```powershell
cd frontend
npm run build
npm run start
```
Open `http://localhost:3000`. **No 3rd terminal is required for USB Mode 1.** Routes (strictly 4):
- **`/` (Dashboard):** Switch between **Mode 1 USB (2× MOPP)** (inline COM port picker + `Connect USB` / `Disconnect`) and **Mode 2 Battery Wi-Fi** (auto-detected LAN WebSocket URL + UDP `4210` discovery badge). Starts in **Standby** by default (`Preview` toggle optional). Default `10 s` scrolling oscilloscope with per-channel dynamic Y-axis auto-range and `cursor-crosshair`. Includes **Protocol v2 Guided Eye Stimulus (Full-Screen)** (`30s` compact cycle; `1/2/3/4` repeating `60 s` cycles with Fixation, Horizontal/Vertical Pro-Saccades, Smooth Pursuit, Anti-Saccade, and Cool-Down) with `4.0 s` countdown synced directly to backend `warmup_sec=4` pre-roll discard (`warmup_sec=3` automatic settle discard when Stimulus is OFF).
- **`/patients` (Patients & Recording Library):** Register/manage patients, click **`Waveform`** on any recording to open the full-window interactive waveform viewer (`10 s` default, `Full` toggle, denoised-first, non-passive scroll/pinch zoom & pan, horizontal+vertical crosshair), selective checkbox delete, and `Download ▾` export (CSV, NPZ, JSON).
- **`/analysis` (Full-Session Analysis):** Inspect the full-window interactive waveform (or upload external `.npz/.csv/.txt/.npy/.edf` recordings), click **`Analyze full session & save report`** to run period-aligned causal filtering → `TwoStageDenoiser` → full-window blink/saccade feature extraction → 4 binary classifiers (`PD`, `AD`, `MS`, `ALS`), and save one clean `SessionReport`.
- **`/reports` (Clinical Summary Reports):** View one clean report per analyzed session with 4-disease table, confidence, provenance, extracted EOG features, clinician review notes, **`Download PDF`** (`application/pdf`), and **`Print report`**.

When disconnected or empty, the UI shows honest empty states — zero simulated waveforms or dummy patients.

### 4. Optional CLI Mode 1 USB Bridge Fallback (`115200` baud)
> **Safety:** Insert a certified `2× MOPP` USB isolator (`4000 VAC`, `~8 mm` creepage) between ESP32-S3 and PC before any human electrode contact.

*(Normally unnecessary — connect directly from the Dashboard COM port selector in Mode 1. Use this script only as an optional CLI fallback.)*

**Windows PowerShell** (replace `COM8` with your port from `pio device list`):
```powershell
python firmware/esp32s3_ads1299/tools/serial_socketio_bridge.py `
  --port COM8 --baud 115200 `
  --backend http://127.0.0.1:8000 `
  --session-id live-eog-01
```
**Bash:**
```bash
python firmware/esp32s3_ads1299/tools/serial_socketio_bridge.py \
  --port /dev/ttyUSB0 --baud 115200 \
  --backend http://127.0.0.1:8000 \
  --session-id live-eog-01
```
Offline parser check (no hardware needed):
```powershell
python firmware/esp32s3_ads1299/tools/serial_socketio_bridge.py --dry-run
```

### 5. ESP32-S3 Firmware Flash & 2.4 GHz Hotspot Wi-Fi Setup (`ESP32-S3-DevKitC-1 v1.1 · MCN8R8`)
Plug your micro-USB **data** cable into the left **`UART`** port (CP2102N). Install the Silicon Labs CP210x Universal Windows Driver if Device Manager shows a warning triangle.

**Phone Hotspot Wi-Fi Credentials (required once for `esp32s3_unified` / Mode 2):**
1. Copy `firmware/esp32s3_ads1299/include/wifi_secrets.h.example` to `firmware/esp32s3_ads1299/include/wifi_secrets.h` (git-ignored — never commit).
2. Set `EOG_WIFI_SSID` and `EOG_WIFI_PASSWORD` to your **2.4 GHz** phone hotspot credentials (ESP32-S3 does **not** support 5 GHz-only hotspots).
3. Leave `EOG_WS_HOST` empty — the ESP32-S3 automatically discovers your laptop backend on **UDP port `4210`** (no hardcoded IP needed; keep both laptop and ESP32-S3 on the same hotspot, and allow UDP `4210` + TCP `8000` through Windows Firewall if prompted).

```powershell
# 1. Detect COM port
pio device list

# 2. Create git-ignored Wi-Fi credentials header (2.4 GHz hotspot)
Copy-Item firmware/esp32s3_ads1299/include/wifi_secrets.h.example `
          firmware/esp32s3_ads1299/include/wifi_secrets.h

# 3. Pre-acquisition 1 Hz square-wave self-test (flash first, verify ID=0x3E & 1 Hz CSV)
pio run -d firmware/esp32s3_ads1299 -e esp32s3_selftest_1hz -t upload --upload-port COM8
pio device monitor -d firmware/esp32s3_ads1299 -e esp32s3_selftest_1hz --port COM8 -b 115200

# 4. Unified Real-Electrode Firmware (recommended: Mode 1 USB + Mode 2 Battery Wi-Fi in one flash)
pio run -d firmware/esp32s3_ads1299 -e esp32s3_unified -t upload --upload-port COM8
pio device monitor -d firmware/esp32s3_ads1299 -e esp32s3_unified --port COM8 -b 115200

# Optional single-mode targets:
# pio run -d firmware/esp32s3_ads1299 -e esp32s3_mode1_usb -t upload --upload-port COM8
# pio run -d firmware/esp32s3_ads1299 -e esp32s3_mode2_wifi -t upload --upload-port COM8
```
*(In Bash, use the same `pio` commands with `--upload-port /dev/ttyUSB0` or `/dev/ttyACM0`.)*

## Production Checks & Tests
```powershell
# Backend
cd backend
python -m mypy --strict app
python -m ruff check app tests
python -m pytest -v --tb=short

# Frontend
cd frontend
npm run lint
npm run typecheck
npm test
npm run build
```

## Production vs. Training Separation & Model Provenance
- `backend/app/ml/` has zero imports from `training/` or `data/` (enforced by automated AST test).
- `data/raw/`, `data/processed/`, `checkpoints/`, secrets (`wifi_secrets.h`, `.env`, `*.key`), SQLite backups/WAL (`*.bak*`, `*.db-wal`, `*.db-shm`), `journal_documentation/`, `gemini_work/`, `demo_video/`, and `.agents/` are excluded via `.gitignore`.
- `artifacts/models/` (~3 MB) and `backend/data/eog_frontier.db` (~22 MB) are tracked in this private repository so collaborators can clone and run immediately.
- Model provenance stamps in [artifacts/models/manifest.json](artifacts/models/manifest.json):
  - `PD` (`pd-bagged-v2.0`, `n=116` pos / `275` neg) & `AD` (`ad-bagged-v2.0`, `n=36` pos / `355` neg): **`public_proxy_cv_trained`**
  - `MS` (`ms-synth-bagged-v2.0`, `n=34` pos / `391` neg): **`synthetic_biomarker_baseline`** (real healthy EOG + biophysically synthesized MS features)
  - `ALS` (`als-low-sample-v2.0`, `n=6` pos / `385` neg): **`experimental_low_sample`**
- Physical IEC 60601-1 safety tests (`SAF-01`–`SAF-08`), ADS1299 HIL tests, and IRB-approved human data collection remain pending.
