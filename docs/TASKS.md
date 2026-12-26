# Implementation Tasks

> Pick one task at a time, implement cleanly, verify with real output, mark `[x]`, and update `.agents/memory/HANDOFF.md`.

## Phase 0: Blueprint & Governance
- [x] T00: Read all 3 source specs, review available skills, probe toolchain, verify Next.js 16 / Tailwind v4 / python-socketio APIs via Context7
- [x] T01: Write `docs/{PRD,TECHSTACK,ARCHITECTURE,DESIGN,RULES,TASKS,API}.md`, `.agents/rules/project-rules.md`, and `.agents/memory/{PROJECT,HANDOFF}.md`

## Phase 1: Hygiene & Infrastructure
- [x] T02: Initialize local git repo, `.gitignore` (weights, datasets, logs, secrets, caches), `docker-compose.yml`, `README.md`, `data/` placeholders
  - Verify: `git check-ignore` matches `*.pt`, `*.h5`, `*.pth`, `*.ckpt`, `*.onnx`, `data/raw/a.csv`, `data/processed/b.npy`, `app.log`, `.env`, `__pycache__/x.pyc`
- [x] T03: Install missing Python runtime/test packages (`python-socketio`, `PyWavelets`, `aiosqlite`, `httpx`, `ruff`)
  - Verify: Python import check succeeds

## Phase 2: Firmware Skeleton (`firmware/esp32s3_ads1299/`)
- [x] T04: Create `platformio.ini`, `include/ads1299_config.h`, `src/main.cpp`, and safety SOP `README.md` (250 SPS `CONFIG1=0x96` default, `CH3-8=0x81`, Mode 1/2, 24-bit sign extension, lead-off, R-R > 1.2 s Red LED)
  - Verify: Constant/pin cross-check vs. source specs (plus `pio` compile check if ESP32 toolchain cached)

## Phase 3: Production ML & Training Separation (`backend/app/ml/` + `training/`)
- [x] T05: Implement ADS1299 27-byte decoder, signal quality auditor, Stage 1 AutoEncoder, Stage 2 Wavelet NN, EMG fatigue metrics, `EEGNetBiLSTMAttention`, 4-branch parallel ensemble, Two-Stage Verification Loop, plain-language chatbot
- [x] T06: Implement decoupled `training/` (`cv_split.py`, `metrics.py`, `dataset_adapters.py`, `train_pipeline.py`, `README.md`)
- [x] T07: Write & run `pytest` suite covering all ML invariants & zero patient leakage

## Phase 4: Backend API, Socket.IO & Database (`backend/`)
- [x] T08: Create `pyproject.toml`, `.env.example`, `Dockerfile` (excluding `training/`), core config/security/privacy helpers, async SQLAlchemy 2.x PostgreSQL-first schema (with SQLite test fallback)
- [x] T09: Implement REST routers (`/health`, `/patients`, `/privacy`, `/sessions`, `/inference`, `/alerts`, `/chatbot`, `/telemetry`) and `python-socketio` ASGI server
- [x] T10: Write & run `pytest` integration tests covering CRUD, 1–4 min window validity, Gate 1/2 verification, hard deletion, and audit logging

## Phase 5: Frontend Clinical Workbench (`frontend/`)
- [x] T11: Scaffold Next.js 16 + React 19 + TS strict + Tailwind v4 + Redux Toolkit + shadcn/ui-style primitives + Lucide + GSAP + Vitest
- [x] T12: Build AppShell, Chords-style 2D Canvas waveform renderer, and all 6 routes (`/`, `/sessions`, `/alerts`, `/modalities`, `/privacy`, `/datasets`) adhering to `docs/DESIGN.md` & `unslop`
- [x] T13: Run `npx tsc --noEmit`, `npm run lint`, `npx vitest run`, and `npm run build`

## Phase 6: Cross-Check Verification & Handoff
- [x] T14: Independent `Gemini Hydrogen (High)` audit against all 3 source documents, IEC 60601-1 safety, privacy, `.gitignore`, and `unslop` rules
- [x] T15: Fix any findings, finalize `.agents/memory/PROJECT.md` and `.agents/memory/HANDOFF.md`, report verified summary

## Backlog (Post-Scaffold)
- [ ] T20: OIDC/JWT + MFA + RBAC clinician auth & KMS envelope encryption
- [x] T21: CUDA PyTorch wheel + ONNX/TensorRT export & `< 50 ms` latency benchmark on RTX 4050 (`2.07 ms` mean / `3.89 ms` p95 via in-memory ONNX Runtime)
- [x] T22: Pre-train Stage 1/2 denoising on `ds004348_wake` + `ds007338` (`+3.47 dB` SNR gain); train public-proxy `PD` (`ds007526_rest`), `AD` (`ds006036`), and `ALS` (`eeget_als`) 5-fold subject-wise CV baselines on RTX 4050 CUDA (`artifacts/models/manifest.json`, git-ignored)
- [ ] T23: IRB-approved MS 2-channel H-EOG/V-EOG clinical dataset collection & fine-tuning
- [ ] T24: Custom IEC 60601-1 / ISO 14971 PCB design migrating off PDK evaluation kit
