# Tech Stack

## Principles
- Match the authoritative technical specification verbatim while verifying current stable releases (verified Dec 2026).
- Maintain strict separation between production inference (`backend/app/ml/`) and research/training (`training/`).
- Support zero-friction local verification without Docker/Postgres installed while keeping PostgreSQL 16 as the production database target.

## Decisions

| Layer | Choice | Version / Target | Rationale | Alternatives Considered |
| :--- | :--- | :--- | :--- | :--- |
| Hardware AFE | TI ADS1299EEGFE-PDK + MMB0 | 8-ch 24-bit ΔΣ, 2-ch EOG locked | Verified spec: ~1.0 µVpp noise (Gain 24), –110 dB CMRR, 121 dB SNR, ~1000 MΩ input Z, lead-off detection, internal 1 Hz test signal | ADS1298, discrete BioAmp modules (rejected per spec) |
| Edge MCU | ESP32-S3-N16R8 | 16 MB Flash, 8 MB Octal PSRAM | Verified spec: dual-mode USB bridge (2× MOPP) & battery-only Wi-Fi/BLE, offline lead-off & R-R > 1.2 s LED fail-safe | STM32, nRF52 (lack integrated Wi-Fi+BLE) |
| Firmware | PlatformIO (Arduino/ESP-IDF framework) | `esp32-s3-devkitc-1` | `pio` CLI already available on workstation; reproducible headers & build flags | Standalone `.ino` only (retained compatible `src/main.cpp`) |
| Backend API | Python FastAPI + Uvicorn | FastAPI `0.163.x`, Python `3.14` (prod `3.12+` compatible) | Async ingestion, Pydantic v2 validation, OpenAPI schema, required by spec | Django, Flask |
| Realtime | `python-socketio` (`AsyncServer`) | ASGI wrapper around FastAPI | Required by spec for low-latency bidirectional waveform & Gate 1/2 alert push | Raw WebSockets only (kept compatible framing spec) |
| Database | Local SQLite (WAL + FK cascades) via SQLAlchemy 2.x async | `aiosqlite` default (`postgresql+asyncpg` optional) | Zero-infrastructure local storage with WAL concurrency and strict `ON DELETE CASCADE`; Postgres 16 kept as optional compose profile | PostgreSQL-only (requires Docker/psql locally) |
| Signal Storage | Plaintext UTF-8 JSON in local SQLite (`app/core/privacy.py`) | `encrypted_at_rest: false`, no key required | Portable, directly sharable local SQLite database with contextual-integrity guardrails and audit logs (future KMS/TLS for clinical deployment) | Removed local AES-256-GCM envelope layer |
| ML Runtime | PyTorch + SciPy + NumPy + PyWavelets | `torch 2.15+` (`cuda`/`mps`/`cpu` auto) | Required for Stage 1 AutoEncoder, Stage 2 Wavelet NN, `EEGNet + BiLSTM + Attention` | Legacy sklearn/SVM (deprecated by spec) |
| Frontend Framework | Next.js + React + TypeScript | Next `16.5.3`, React `19.3.1`, TS strict | Required by spec; App Router, strong typing | Pages Router, Vite SPA |
| Styling & UI | Tailwind CSS v4 + shadcn/ui-style primitives | Tailwind `4.3.5`, `@tailwindcss/postcss`, Lucide icons | Required by spec; zero purple-slop design tokens via `@theme inline` | MUI, Chakra |
| State Management | Redux Toolkit + React-Redux | `@reduxjs/toolkit 2.16.0` | Required by spec for global telehealth telemetry, screening, and alert state | Zustand (spec mandates Redux Toolkit) |
| Transitions | GSAP | `3.15.1` | Required by spec for smooth Heart/ECG ↔ Muscle/EMG ↔ EOG view transitions | Framer Motion |
| Live Plots | Custom 2D HTML5 Canvas (Chords Web model) | `requestAnimationFrame` ring buffer | 60 fps simultaneous raw, denoised, and rectified biopotential plotting without DOM thrash | Recharts (too slow for 250 SPS multi-ch live traces) |
| Testing | `pytest` + `vitest` | `pytest 9.2.0`, `vitest 5.1.2` | Fast unit & integration verification for both Python and TypeScript | Jest, unittest |
| Lint / Format | `ruff` + `eslint` CLI | Next 16 `eslint .`, Python `ruff` | Fast, deterministic static checks | Flake8, deprecated `next lint` |

## Spec Reconciliation Notes
1. **Sampling Rate:** `Build_And_Learning_Guide_For_Beginners.md` line 158 lists `SAMPLING_RATE_SPS = 500` alongside the comment `250 SPS (CONFIG1=0x96) for locked 2-ch EOG dataset alignment`. `EOG_Datasets_And_Clinical_Sources.md` consistently mandates **250 SPS (`CONFIG1 = 0x96`)**. Production firmware, decoder, and ML defaults are **250 SPS (`4000 µs` interval)**, with `SAMPLING_RATE_SPS` configurable via macro/env for optional 500 SPS bench tests.
2. **Workstation GPU Note:** Workstation has an NVIDIA GeForce RTX 4050 (6 GB VRAM), while the global Python 3.14 environment currently carries `torch 2.15.0+cpu`. Install a matching CUDA PyTorch build in a dedicated `.venv` for production GPU `< 50 ms` latency benchmarking.

## Package Rules
- Pin compatible major/minor ranges in `pyproject.toml` and `package.json`.
- Zero training datasets or model weights committed to git.
- Do not add charting, CSS-in-JS, or animation libraries duplicating Canvas, Tailwind v4, or GSAP.
