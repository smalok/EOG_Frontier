# PRD: EOG Frontier — Rural Telehealth Biopotential Monitoring System

## 1. Overview
- **One-liner:** Prototype-evaluation rural telehealth platform pairing a TI ADS1299-MMB0 + ESP32-S3-N16R8 2-channel EOG acquisition unit with two-stage deep learning denoising, four parallel `EEGNet + BiLSTM + Attention` screening branches (PD, AD, MS, ALS), a two-stage clinical verification loop, and a real-time clinician workbench.
- **Problem:** Rural and resource-constrained clinics lack affordable, high-SNR, EMI-resilient oculomotor screening tools and suffer from false-positive single-pass alerts, connectivity dropouts, and unsafe non-isolated benchtop setups.
- **Target user:** Biomedical engineering faculty/students, rural frontline health workers, and reviewing neurologists/clinicians evaluating prototype screening workflows.
- **Success looks like:**
  - Verified 2-channel H-EOG/V-EOG acquisition pipeline locked to 250 SPS (`CONFIG1 = 0x96`) with 1–4 minute validity enforcement and IEC 60601-1 safety checklists.
  - Sub-50 ms batched GPU inference latency target across the 4 parallel binary classifiers once CUDA runtime and trained weights are deployed.
  - Zero single-pass high-confidence clinical escalations: 100% of provisional alerts pass through the Gate 2 three-part audit before confirmation.

> **Regulatory & Safety Notice:** Per Texas Instruments documentation, the ADS1299EEGFE-PDK + MMB0 stack is an engineering evaluation kit, **not** an IEC 60601-1 certified medical device. All outputs are prototype screening aids requiring professional clinical evaluation.

## 2. User Personas
- **Rural Health Worker (Operator):** Needs clear skin-prep guidance (Nuprep + 70% IPA), offline lead-off/impedance checks, Mode 2 battery-only safety confirmation, and 1–4 minute session timers -> pain: poor electrode contact, dropped rural internet, confusing technical alerts.
- **Reviewing Clinician (Neurologist):** Needs raw vs. denoised vs. rectified waveforms, per-disease probabilities (`p_PD`, `p_AD`, `p_MS`, `p_ALS`), Attention saliency evidence, Gate 1/2 audit trails, and plain-language guidance drafts -> pain: alarm fatigue from artifact-contaminated single-pass predictions.
- **Biomedical Engineer / Researcher:** Needs reproducible subject-wise k-fold CV without data leakage, strict production/training separation, ADS1299 1 Hz self-test diagnostics, and documented public dataset gaps (especially MS) -> pain: tangled research notebooks leaking into production bundles.
- **Patient (Data Subject):** Needs privacy-as-contextual-integrity guarantees, explicit consent, primary-use limitation (no insurance underwriting or auxiliary data pairing), and one-click opt-out with complete deletion of raw waveforms and derived insights.

## 3. User Flows (Core Journeys)
1. **Onboarding & Safety Pre-Flight:** Operator selects operating mode (`Mode 1: 2x MOPP Isolated USB` or `Mode 2: External 5V Battery Wireless`), acknowledges IEC 60601-1 safety checklist (no pass-through charging, 10–47 kOhm series resistors, Type BF leakage <=100 uA normal / <=500 uA single-fault), records patient consent (primary use only), and verifies skin prep + lead-off status.
2. **Acquisition & Screening Session (1–4 min):** Hardware streams 27-byte ADS1299 frames (24-bit signed, CH1 H-EOG, CH2 V-EOG, CH3–CH8 powered down `0x81`) via WebSocket/Socket.IO (or isolated USB serial). Backend runs Stage 1 AutoEncoder -> Stage 2 Wavelet NN -> 4 parallel binary classifiers -> Gate 1 (`p_i >= tau_initial,i` -> Provisional) -> Gate 2 (SNR/artifact re-audit + temporal/saliency consistency + re-inference `p_i^(2) >= tau_confirm,i`) -> Confirmed Alert or Suppressed/Downgraded + Re-Prep prompt.
3. **Clinician Review & Plain-Language Guidance:** Clinician inspects confirmed alerts in `/alerts` with Attention saliency highlights, reviews auxiliary ECG/EMG views in `/modalities`, records clinician-verified outcome for post-deployment drift tracking, and views non-alarmist chatbot guidance recommending professional evaluation.
4. **Privacy Opt-Out & Complete Deletion:** Patient or authorized clinician navigates to `/privacy`, views the access audit log, revokes consent, and triggers complete hard deletion of raw biopotential epochs, inference results, alerts, and chatbot summaries.

## 4. Functional Requirements

### P0 — Must Have (Architecture & MVP Scaffold)
- [ ] FR-01: Dual-mode ESP32-S3-N16R8 + ADS1299 firmware skeleton (`firmware/esp32s3_ads1299/`) implementing exact SPI pinout, `SDATAC (0x11)`, `CONFIG1=0x96` (250 SPS default), `CONFIG2=0xD0` / `CHxSET=0x55` self-test, `CHxSET=0x50` EOG lock, `CHxSET=0x81` power-down for CH3–CH8, 24-bit sign extension, lead-off check, and offline bradycardia Red LED (`R-R > 1.2 s`).
- [ ] FR-02: Python FastAPI + `python-socketio` ASGI backend with PostgreSQL-first async SQLAlchemy 2.x schema (SQLite async fallback for zero-infra local tests).
- [ ] FR-03: Production ML inference package (`backend/app/ml/`) strictly separated from `training/`: ADS1299 decoder, signal quality auditor, Stage 1 Adaptive AutoEncoder, Stage 2 Wavelet-Based NN, auxiliary EMG fatigue branch (rectified, MAV, RMS, ZCR, PSD, MNF, MDF), 4 parallel binary `EEGNet + BiLSTM + Attention` branches, Two-Stage Clinical Verification Loop, and plain-language saliency-grounded chatbot.
- [ ] FR-04: Decoupled `training/` module providing stratified subject-wise k-fold splitter (strictly by `patient_id`), AUROC/AUPRC/Sensitivity/Specificity/F1 + Youden's J threshold optimizer, and public dataset adapter specs (OpenNeuro `ds007526`, `ds007020`, `ds004504`, `ds006036`, `ds004348`, `ds005178`, `ds007338`, `ds008302`, `EEGET-ALS`, Kaggle PD, UCL Figshare ALS, PhysioNet 2026 note, and explicit MS gap).
- [ ] FR-05: Biometric privacy & contextual integrity endpoints: consent creation/revocation, primary-use-only enforcement metadata, access audit logging, and cascading hard deletion of raw waveforms + derived results.
- [ ] FR-06: Next.js 16 + React 19 + TypeScript strict + Tailwind v4 + Redux Toolkit + shadcn/ui-style + GSAP + Chords-style 2D Canvas frontend implementing `/`, `/sessions`, `/alerts`, `/modalities`, `/privacy`, and `/datasets` with explicit `Simulated preview` labeling when disconnected from live hardware/backend.
- [ ] FR-07: Production build hygiene: `.gitignore` excluding model weights (`*.h5`, `*.pt`, `*.pth`, `*.ckpt`, `*.onnx`), `data/raw/`, `data/processed/`, `*.log`, `.env`, `__pycache__/`, plus Dockerfile excluding `training/`.

### P1 — Should Have (Next Iteration)
- [ ] FR-10: Production authentication (OIDC/JWT + MFA + RBAC roles: `operator`, `clinician`, `admin`, `auditor`) and future field-level encryption at rest (current local SQLite prototype stores plaintext UTF-8 JSON; `encrypted_at_rest: false`).
- [ ] FR-11: Real-time CUDA TensorRT / ONNX Runtime export for verified `< 50 ms` batched inference on target GPU/edge hardware.
- [ ] FR-12: Mode 1 Web Serial / USB bridge companion daemon for browser-direct Chords Web benchtop testing via 2x MOPP isolator.
- [ ] FR-13: Local offline ring-buffer storage on ESP32-S3 Flash/PSRAM with store-and-forward sync when rural Wi-Fi reconnects.

### P2 — Nice to Have (Future)
- [ ] FR-20: IRB-approved multi-center MS 2-channel H-EOG/V-EOG clinical data collection and transfer-learning fine-tuning pipeline.
- [ ] FR-21: Custom IEC 60601-1 / ISO 14971 certified medical PCB migrating off the ADS1299EEGFE-PDK + MMB0 evaluation kit.
- [ ] FR-22: Multilingual rural voice/text guidance output in the plain-language health chatbot.

## 5. Non-Functional Requirements
- **Performance:** Batched inference latency target `< 50 ms` per window on CUDA/MPS GPU; live Canvas waveform renders at 60 fps using `requestAnimationFrame` without React re-renders per sample.
- **Security & Privacy:** Encryption in transit (TLS/WSS in production) and at rest (PostgreSQL encryption + envelope interface), strict access audit logging, zero secrets in repo, primary-use-only enforcement (no secondary insurance underwriting or auxiliary behavioral pairing).
- **Clinical Validity:** Valid recording window strictly 1–4 minutes (60–240 s); Gate 1/2 verification required before confirmed alerts; independent thresholds per disease classifier.
- **Accessibility:** WCAG 2.1 AA contrast (>= 4.5:1 text contrast), keyboard navigation, semantic ARIA labels, reduced-motion respect.

## 6. Out of Scope (Explicit Non-Goals)
- Direct clinical diagnosis or autonomous treatment recommendation (evaluation prototype only).
- Downloading or committing copyrighted/large public EEG/PSG datasets or trained model weight files to git.
- Bypassing hardware isolation (never supporting mains-powered non-isolated USB recording).
- Multi-class unified classifier across PD/AD/MS/ALS (explicitly prohibited to avoid negative transfer per `arXiv:2612.29308` and project specs).

## 7. Open Questions
- Which institutional IRB protocol and local clinical partner will supply labeled MS 2-channel H-EOG/V-EOG cohorts?
- Exact calibrated values of `tau_initial,i`, `tau_high,i`, and `tau_confirm,i` once cross-validated on real patient cohorts (current scaffold defaults are conservative placeholders).
- Deployment target for production rural hub (on-premise Jetson/Linux mini-PC vs. regional HIPAA/DPDP-compliant cloud PostgreSQL + GPU node).
