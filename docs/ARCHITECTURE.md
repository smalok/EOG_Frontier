# Architecture: EOG Frontier Rural Telehealth System

## 1. System Overview
EOG Frontier separates hardware acquisition, real-time streaming backend, production ML inference, offline ML training, and the clinician workbench into cleanly bounded modules. Raw 24-bit biopotential frames from the TI ADS1299-MMB0 stack flow through an ESP32-S3-N16R8 dual-mode bridge into a FastAPI + `python-socketio` ASGI server backed by PostgreSQL. Every incoming EOG epoch is locked to 2 channels (`CH1 = H-EOG`, `CH2 = V-EOG`) at **250 SPS**, denoised by the two-stage deep learning pipeline (Stage 1 Adaptive AutoEncoder -> Stage 2 Wavelet-Based Neural Network), evaluated in parallel by four independent binary `EEGNet + BiLSTM + Attention` classifiers (PD, AD, MS, ALS), and gated by the mandatory Two-Stage Clinical Verification Loop before reaching the Next.js clinician dashboard and plain-language health chatbot.

## 2. End-to-End Architecture Diagram
```mermaid
flowchart LR
    A["Ag/AgCl Electrodes\n10-47 kOhm + ESD/TVS"] --> B["TI ADS1299-MMB0\n24-bit Delta-Sigma\nCH1 H-EOG, CH2 V-EOG\nCH3-8 PD (0x81)"]
    B -->|"SPI 4 MHz\nGPIO 12/13/11/10/14/21/15"| C["ESP32-S3-N16R8\nDual-Mode Controller\nOffline Lead-Off & R-R > 1.2s LED"]
    C -->|"Mode 1: 2x MOPP USB Isolator\n115200+ baud CSV"| D1["Benchtop Serial\nChords-style Inspection"]
    C -->|"Mode 2: 5V Battery Wi-Fi/BLE\nSocket.IO / WS"| E["FastAPI + Socket.IO ASGI\n(backend/app/)"]
    E --> F["PostgreSQL 16\nLongitudinal Records &\nPrivacy Audit Log"]
    E --> G["Stage 1: Adaptive AutoEncoder\nBaseline Wander & Noise"]
    G --> H["Stage 2: Wavelet-Based NN\nBlink & EMG Artifact Isolation"]
    H --> I1["Branch A: PD\nEEGNet-BiLSTM-Attn"]
    H --> I2["Branch B: AD\nEEGNet-BiLSTM-Attn"]
    H --> I3["Branch C: MS\nEEGNet-BiLSTM-Attn"]
    H --> I4["Branch D: ALS\nEEGNet-BiLSTM-Attn"]
    I1 & I2 & I3 & I4 --> J["Two-Stage Verification Loop\nGate 1 Provisional -> Gate 2 Audit"]
    J -->|"Confirmed / Suppressed"| K["Next.js 16 Dashboard\nRedux Toolkit + Canvas + GSAP"]
    J -->|"Confirmed + Saliency"| L["Plain-Language Chatbot\nNon-alarmist Guidance"]
    H -.->|"Separate Auxiliary Branch"| M["EMG Fatigue Metrics\nRectified, MAV/RMS/ZCR/MNF/MDF"]
```

## 3. Repository Directory Structure
```text
EOG_frontier/
├── docs/                                # Authoritative blueprint & specs
│   ├── PRD.md
│   ├── TECHSTACK.md
│   ├── ARCHITECTURE.md
│   ├── DESIGN.md
│   ├── RULES.md
│   ├── TASKS.md
│   └── API.md
├── .agents/
│   ├── rules/project-rules.md           # Auto-loaded project coding conventions
│   ├── plans/project-setup.md           # Implementation plan & acceptance criteria
│   └── memory/{PROJECT,HANDOFF}.md      # Cross-session continuity state
├── firmware/
│   └── esp32s3_ads1299/                 # PlatformIO dual-mode firmware skeleton
│       ├── platformio.ini
│       ├── include/ads1299_config.h
│       ├── src/main.cpp
│       └── README.md
├── backend/                             # Production runtime (excludes training/)
│   ├── pyproject.toml
│   ├── Dockerfile
│   ├── .env.example
│   ├── app/
│   │   ├── main.py                      # FastAPI + socketio.ASGIApp entrypoint
│   │   ├── core/                        # config, security/audit, privacy helpers, logging
│   │   ├── db/                          # async SQLAlchemy 2.x models & session
│   │   ├── schemas/                     # Pydantic v2 contracts
│   │   ├── api/v1/                      # REST routers
│   │   ├── realtime/                    # python-socketio event handlers & publisher
│   │   ├── services/                    # privacy deletion, session validity, ingestion
│   │   └── ml/                          # Production inference ONLY (no datasets/notebooks)
│   │       ├── ads1299_protocol.py
│   │       ├── signal_quality.py
│   │       ├── stage1_autoencoder.py
│   │       ├── stage2_wavelet_nn.py
│   │       ├── emg_fatigue.py
│   │       ├── classifier.py
│   │       ├── ensemble.py
│   │       ├── verification_loop.py
│   │       └── chatbot.py
│   └── tests/                           # pytest suite (ML, protocol, verification, API, privacy)
├── training/                            # Strictly excluded from production image
│   ├── README.md                        # Dataset matrix + MS gap mitigation
│   ├── dataset_adapters.py              # 500 Hz -> 250 SPS resampling & proxy specs
│   ├── cv_split.py                      # Stratified subject-wise k-fold (patient_id)
│   ├── metrics.py                       # AUROC, AUPRC, Sens, Spec, F1, Youden's J
│   └── train_pipeline.py                # CLI training scaffold
├── frontend/                            # Next.js 16 + React 19 + TS strict
│   ├── package.json
│   ├── next.config.ts
│   ├── postcss.config.mjs
│   ├── eslint.config.mjs
│   ├── tsconfig.json
│   ├── vitest.config.ts
│   └── src/
│       ├── app/                         # /, /sessions, /alerts, /modalities, /privacy, /datasets
│       ├── components/
│       │   ├── ui/                      # shadcn/ui-compatible primitives
│       │   ├── layout/                  # AppShell sidebar + safety disclosure bar
│       │   ├── waveform/                # Chords-style 2D HTML5 Canvas renderer
│       │   └── features/                # Classifier cards, Gate 1/2 queue, chatbot, EMG/ECG views
│       ├── store/                       # Redux Toolkit store & slices
│       ├── lib/                         # api client, socket client, signal math, utils
│       └── types/                       # Shared TS domain contracts
├── data/                                # Ignored raw/ & processed/ placeholder notes
├── docker-compose.yml                   # PostgreSQL 16 + backend + frontend
├── .gitignore                           # Weights, datasets, secrets, logs, caches
└── README.md
```

## 4. Data Model (PostgreSQL-First Relational Schema)
```mermaid
erDiagram
    PATIENTS ||--o{ CONSENT_RECORDS : gives
    PATIENTS ||--o{ ACQUISITION_SESSIONS : undergoes
    PATIENTS ||--o{ CLINICAL_ALERTS : receives
    ACQUISITION_SESSIONS ||--o{ BIOPOTENTIAL_EPOCHS : captures
    BIOPOTENTIAL_EPOCHS ||--o{ INFERENCE_RESULTS : evaluated_by
    INFERENCE_RESULTS ||--o| VERIFICATION_AUDITS : audited_by
    VERIFICATION_AUDITS ||--o| CLINICAL_ALERTS : emits
    PATIENTS ||--o{ AUDIT_LOGS : accessed_for
```

Core tables (snake_case columns, UUID string PKs, UTC timestamps):
- `patients`: `id`, `external_code` (pseudonymized), `display_name`, `birth_year`, `consent_active`, `deleted_at`, `created_at`
- `consent_records`: `id`, `patient_id` (FK CASCADE), `scope` (`primary_screening_only`), `secondary_use_prohibited` (`true`), `auxiliary_use_prohibited` (`true`), `granted_at`, `revoked_at`, `operator_id`
- `acquisition_sessions`: `id`, `patient_id` (FK CASCADE), `operating_mode` (`mode_1_usb_isolated` | `mode_2_battery_wireless`), `sample_rate_sps` (default `250`), `channels_locked` (`["H-EOG","V-EOG"]`), `safety_checklist_passed` (bool), `skin_prep_completed` (bool), `self_test_passed` (bool), `duration_seconds`, `validity_status` (`pending` | `valid` | `too_short` | `too_long`), `lead_off_ok` (bool), `started_at`, `ended_at`
- `biopotential_epochs`: `id`, `session_id` (FK CASCADE), `epoch_index`, `sample_rate_sps`, `sample_count`, `snr_db`, `baseline_drift_uv`, `impedance_ok`, `stage1_noise_ratio`, `stage2_artifact_flag`, `raw_payload_ref` (encrypted ref / compact JSON for dev), `denoised_summary`, `created_at`
- `inference_results`: `id`, `epoch_id` (FK CASCADE), `session_id` (FK CASCADE), `disease` (`PD` | `AD` | `MS` | `ALS`), `model_version`, `probability`, `threshold_initial`, `threshold_high`, `threshold_confirm`, `saliency_weights` (JSON array), `latency_ms`, `device`, `gate1_status` (`routine` | `provisional_alert`), `created_at`
- `verification_audits`: `id`, `inference_result_id` (FK CASCADE), `subsequent_epoch_id` (nullable FK), `quality_audit_passed` (bool), `temporal_consistency_passed` (bool), `saliency_focus_score`, `re_inference_probability`, `re_inference_passed` (bool), `outcome` (`confirmed` | `suppressed` | `downgraded`), `reprep_recommended` (bool), `reasons` (JSON array), `audited_at`
- `clinical_alerts`: `id`, `patient_id` (FK CASCADE), `session_id` (FK CASCADE), `verification_audit_id` (FK CASCADE), `disease`, `severity` (`high_confidence` | `suppressed` | `routine`), `probability_initial`, `probability_confirmed`, `saliency_summary`, `chatbot_message`, `clinician_outcome` (nullable), `reviewed_by`, `reviewed_at`, `created_at`
- `audit_logs`: `id`, `actor_id`, `actor_role`, `action`, `resource_type`, `resource_id`, `patient_id` (nullable, anonymized on hard delete), `purpose` (`primary_screening` | `clinical_review` | `privacy_admin` | `audit`), `metadata_json`, `created_at`
- `model_drift_metrics`: `id`, `disease`, `model_version`, `window_start`, `window_end`, `mean_snr_db`, `mean_probability`, `drift_psi`, `clinician_agreement_rate`, `alert_triggered`

## 5. Production Inference Interface Contract (`backend/app/ml/`)
All production ML calls accept and return typed Pydantic/dataclass objects:
- `ADS1299FrameDecoder.decode_frame(raw_27_bytes: bytes) -> DecodedFrame` (status word, lead-off P/N masks, 8 signed 24-bit ints, converted `uv` array, `h_eog_uv`, `v_eog_uv`).
- `SignalQualityAuditor.audit(signal: np.ndarray, sample_rate_sps: int = 250, lead_off_ok: bool = True) -> SignalQualityReport`.
- `TwoStageDenoiser.denoise(signal_2ch: torch.Tensor) -> DenoisedResult` (returns `stage1_out`, `stage2_out`, `residual_artifact_mask`, `stage1_noise_ratio`, `stage2_artifact_flag`).
- `ParallelScreeningEnsemble.predict(conditioned_2ch: np.ndarray, sample_rate_sps: int = 250) -> EnsemblePrediction` (returns per-disease `BranchPrediction` with `probability`, `saliency_weights`, `latency_ms`, `device`, `thresholds`, `is_untrained_scaffold=True`).
- `TwoStageVerificationEngine.evaluate(branch_pred, initial_quality, subsequent_pred=None, subsequent_quality=None) -> VerificationDecision` (never emits `confirmed` on Gate 1 alone!).
- `PlainLanguageChatbot.explain(decision, patient_context=None) -> ChatbotGuidance`.
- `compute_emg_fatigue_metrics(raw_emg: np.ndarray, sample_rate_sps: int = 250) -> EmgFatigueMetrics`.

## 6. Two-Stage Clinical Verification Loop State Machine
1. **Gate 1 (`p_i` vs `tau_initial,i`)**:
   - `p_i < tau_initial,i` -> `routine` (no alert).
   - `p_i >= tau_initial,i` -> `provisional_alert` (mandatory hold; zero clinician escalation yet).
2. **Gate 2 (3-part automated audit)**:
   - Audit 1: Signal quality & artifact re-audit (`SNR >= min_snr_db`, `abs(baseline_drift_uv) <= max_drift_uv`, `lead_off_ok == True`, `stage2_artifact_flag == False`).
   - Audit 2: Temporal consistency & Attention saliency check on a subsequent/independent epoch (`saliency_focus_score >= min_saliency_focus` and subsequent epoch available).
   - Audit 3: Re-inference pass comparing `p_i^(2) >= tau_confirm,i`.
3. **Final outcome**:
   - All 3 checks pass -> `confirmed` (`high_confidence`), attach saliency evidence & plain-language guidance.
   - Any check fails -> `suppressed` (artifact/quality fail) or `downgraded` (re-inference below `tau_confirm,i` / missing subsequent epoch), setting `reprep_recommended=True` whenever signal quality/impedance fails.

## 7. Security, Privacy & Hardware Safety Boundaries
- **IEC 60601-1:** Authoritative boundaries documented in [`docs/IEC_60601_SAFETY_BOUNDARIES.md`](IEC_60601_SAFETY_BOUNDARIES.md). Mode 1 requires 2× MOPP USB isolator (4000 VAC, ~8 mm creepage); Mode 2 requires battery-only external 5V (zero pass-through charging). Applied parts are **Type BF** (`<= 100 uA` normal, `<= 500 uA` single-fault). Series **10–47 kOhm** resistors + ESD/TVS clamping on every electrode lead.
- **Privacy as Contextual Integrity:** Biometric signal payloads are stored locally as portable plaintext UTF-8 JSON in SQLite (`app/core/privacy.py`, `encrypted_at_rest: false`, no encryption key required). Every patient data access writes an `audit_logs` entry stamped with `purpose`. Secondary use (insurance) and auxiliary use (social/browsing correlation) are structurally rejected with HTTP 403. Hard deletion removes raw epochs, inference results, audits, alerts, and consents in a single transaction, and scrubs prior `audit_logs` identifiers (`patient_id=None`, `external_code` removed).
- **Production vs. Training:** `backend/Dockerfile` copies only `backend/app/` and `backend/pyproject.toml`. `training/`, `data/`, notebooks, and `*.pt`/`*.onnx`/`*.h5`/`*.ckpt` are excluded via `.gitignore` and `.dockerignore`.

## 8. Key Decisions Log
| Decision | Rationale | Date |
| :--- | :--- | :--- |
| Lock default rate to 250 SPS (`CONFIG1=0x96`) | Resolves minor conflict between `Build_And_Learning_Guide_For_Beginners.md:158` (`500` literal) and `EOG_Datasets_And_Clinical_Sources.md` (`250 SPS` comment & spec) | 2026-12-22 |
| Pure PyTorch multi-res Haar/DWT filterbank in Stage 2 Wavelet NN | Differentiable trainable neural gating/thresholding with zero runtime failure on Python 3.14, optional PyWavelets interoperability for offline feature checks | 2026-12-22 |
| Separate `fastapi_app` and `asgi_app = socketio.ASGIApp(sio, fastapi_app)` | Lets Uvicorn serve HTTP + Socket.IO on one port while `TestClient(fastapi_app)` runs cleanly in pytest | 2026-12-22 |
| PostgreSQL 16 default + SQLite async test fallback | Matches production spec while allowing full local verification without Docker/psql installed | 2026-12-22 |
| Label all demo waveforms/predictions as `Simulated preview` | Preserves clinical honesty since models are untrained scaffolds and no live ADS1299 hardware is attached | 2026-12-22 |
