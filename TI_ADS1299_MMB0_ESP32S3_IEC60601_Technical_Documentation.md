# End-to-End Rural Telehealth Biopotential Monitoring System
## Verified Medical-Grade Technical Documentation (TI ADS1299-MMB0 + ESP32-S3-N16R8 Dual-Mode Architecture)

**Document Status:** Authoritative Baseline — Prototype Evaluation Architecture  
**Compliance Standard:** IEC 60601-1 (Medical Electrical Equipment — General Requirements for Basic Safety and Essential Performance)  
**Hardware Standard:** TI ADS1299EEGFE-PDK (ADS1299 Daughterboard stacked on MMB0 Motherboard) + External 5V Battery + ESP32-S3-N16R8 (Dual-Mode)  
**ML Standard:** Two-Stage Deep Learning Denoising + Four Dedicated Binary `EEGNet + BiLSTM + Attention` Classifiers  
**Disclaimer:** *Per Texas Instruments documentation, the ADS1299EEGFE-PDK + MMB0 stack is an engineering evaluation kit, NOT a finished IEC 60601-1 certified medical device. It must not be used for direct clinical diagnosis or unmitigated human-subject recording without the mandatory safety mitigations specified in Section 3.*

---

## 1. System Vision & Clinical Scope

This technical specification defines a low-cost, high-precision, diagnostic-grade biopotential monitoring architecture designed for rural and resource-constrained telehealth deployments. By combining a **TI ADS1299 24-bit simultaneous-sampling Analog Front-End (AFE)** stacked on an **MMB0 motherboard** with an **ESP32-S3-N16R8 dual-mode host controller**, edge fail-safes, and a validated deep-learning diagnostic pipeline, the system targets clinical-grade Signal-to-Noise Ratio (SNR) in high-EMI, low-connectivity environments.

### Primary Target Pathologies
- **Neurodegenerative Disease Screening (Primary EOG/Biopotential Pipeline):**
  - **Parkinson's Disease (PD):** Hypometric saccades, bradykinetic oculomotor velocity profiles, impaired smooth pursuit.
  - **Alzheimer's Disease (AD):** Elevated antisaccade error rates, prolonged fixation latency, disrupted gaze-shift timing.
  - **Multiple Sclerosis (MS):** Internuclear ophthalmoplegia (INO), disconjugate gaze, nystagmus oscillations, slowed adducting saccades.
  - **Amyotrophic Lateral Sclerosis (ALS):** Progressive oculomotor slowing, fatigue-induced velocity decay, micro-saccadic intrusions.
- **Auxiliary Cardiopulmonary & Neuromuscular Monitoring:**
  - **Heart Arrhythmia & Ventricular Hypertrophy:** R-peak interval (R-R) variability, HRV power spectrum analysis, rhythm irregularities.
  - **Muscular Dystrophy & Motor Fatigue:** Motor unit activation potentials (MUAP), Root Mean Square (RMS), Mean Frequency (MNF), and Median Frequency (MDF) spectral shifts.

---

## 2. Phase 1: Hardware & Biopotential Acquisition Layer

### 2.1 Verified AFE Stack: TI ADS1299-MMB0

The analog front-end utilizes the **TI ADS1299EEGFE-PDK** (ADS1299 evaluation daughterboard stacked directly onto the MMB0 DSP motherboard), replacing all legacy discrete single-channel hobbyist AFE modules and external low-resolution ADCs.

| Parameter | Verified Specification (TI ADS1299) |
| :--- | :--- |
| **AFE Module Stack** | TI ADS1299EEGFE-PDK (ADS1299 daughterboard stacked on MMB0 motherboard) |
| **ADC Architecture** | 8 simultaneous-sampling, 24-bit delta-sigma (ΔΣ) ADCs |
| **Programmable Gain Amplifier (PGA)** | Integrated low-noise PGAs: 1, 2, 4, 6, 8, 12, or 24 |
| **Input-Referred Noise** | ~1.0 µVpp (0.01–70 Hz bandwidth, Gain = 24) |
| **Common-Mode Rejection Ratio (CMRR)** | –110 dB typical (at 50/60 Hz AC mains interference) |
| **Signal-to-Noise Ratio (SNR)** | 121 dB |
| **Power Supply Rejection Ratio (PSRR)** | 96 dB |
| **DC Input Impedance** | ~1000 MΩ (lead-off disabled); 500 MΩ (current-source lead-off detection) |
| **Input Bias Current** | ±300 pA |
| **Output Data Rate (ODR)** | 250 SPS to 16 kSPS |
| **Host Interface** | SPI-compatible serial interface (routed to ESP32-S3-N16R8 / USB bridge) |
| **Integrated Features** | Built-in Bias Drive amplifier, lead-off detection, internal/external reference, internal test signals |
| **Analog Supply Voltage (AVDD–AVSS)** | 4.75 V to 5.25 V (unipolar or bipolar) |
| **Digital Supply Voltage (DVDD)** | 1.8 V to 3.6 V |
| **Operating Temperature** | –40°C to +85°C |
| **Primary Power Source** | Dedicated external 5V battery pack (no mains wall-wart during subject contact) |

### 2.2 Host Controller: ESP32-S3-N16R8 Dual-Mode Architecture

The **ESP32-S3-N16R8** (16 MB Flash, 8 MB Octal PSRAM, dual-core Xtensa LX7 @ 240 MHz, Wi-Fi + Bluetooth Low Energy 5.0) serves as the unified acquisition bridge and edge processor in a **dual-mode architecture**:

| Operating Mode | Connection Topology | Primary Use Case | IEC 60601-1 Safety Requirement |
| :--- | :--- | :--- | :--- |
| **Mode 1: Tethered USB Bridge** | ADS1299-MMB0 ↔ ESP32-S3-N16R8 ↔ **Medical-Grade 2× MOPP USB Isolator** ↔ Host PC/Laptop | Benchtop debugging, calibration, high-bandwidth raw packet logging | **Mandatory:** Certified 2× MOPP USB isolator (4000 VAC dielectric withstand, ~8 mm creepage). Never connect non-isolated USB directly to a mains-powered PC. |
| **Mode 2: Untethered Wireless (Recommended for Human Subjects)** | ADS1299-MMB0 ↔ ESP32-S3-N16R8 (powered solely by external 5V battery) ↔ Wi-Fi / BLE → Backend/Mobile UI | Rural telehealth screening, mobile clinics, human-subject EOG/ECG/EMG recording | **No mains path:** Strictly battery-only operation; verify zero pass-through charging and no grounded test probes attached. |

### 2.3 Channel Allocation & Production Inference Lock

- **Production Inference Channel Lock:** To ensure lightweight, standardized, low-noise edge deployment, runtime neurodegenerative disease inference is **strictly locked to Vertical EOG (V-EOG) and Horizontal EOG (H-EOG)** channels.
- **Channel Management:** Unused ADS1299 channels outside V-EOG and H-EOG (and auxiliary ECG/EMG during dedicated clinical trials) are powered down / disabled in production firmware to minimize crosstalk, power draw, and wireless bandwidth overhead.
- **Common Reference & Bias Drive:** Multi-channel biopotential acquisition utilizes the ADS1299 internal **Bias Drive (SRB1/SRB2)** amplifier routed to a neutral, bony reference site (e.g., mastoid or earlobe) to stabilize common-mode voltage and maximize 50/60 Hz CMRR.

### 2.4 Clinical Skin Preparation Protocol (SOP)

Minimizing skin-electrode impedance is mandatory to preserve the ADS1299's low-noise floor:
1. **Exfoliate:** Apply conductive skin preparation gel (e.g., Nuprep) to the target electrode site to remove the high-impedance stratum corneum (dead skin cells).
2. **Abrasive Rub:** Gently and thoroughly rub the target site to clear surface debris and optimize ion-to-electron conversion.
3. **Chemical Clean:** Wipe with 70% Isopropyl Alcohol (or medical prep pad) to remove residual skin oils and allow to dry completely before applying Ag/AgCl wet electrodes.
4. **Impedance Verification:** Confirm electrode-skin impedance via ADS1299 lead-off detection prior to starting the 1–4 minute acquisition window.

### 2.5 Required Signal Acquisition Window (Clinical Validity)

- **Valid Window Duration:** **1 to 4 minutes** of continuous EOG/biopotential recording per screening session.
- **Clinical Justification:** Recordings shorter than 1 minute lack sufficient saccadic, fixation, and smooth-pursuit events for statistically valid classification. Recordings up to 4 minutes provide adequate temporal stability for the BiLSTM + Attention pipeline without inducing ocular fatigue.

---

## 3. IEC 60601-1 Medical Safety & Technical Compliance Audit

**Audit Status:** COMPLETED (Triple-Checked Baseline — Prototype Evaluation Architecture; NOT Certified for Direct Clinical Use Without All Listed Mitigations)

### 3.1 Critical Risk Findings & Mandatory Mitigations

| # | Audit Area | Severity | Finding | Mandatory Mitigation |
| :--- | :--- | :--- | :--- | :--- |
| **1** | **Mains / USB Galvanic Isolation** | **CRITICAL** | Connecting the ESP32-S3-N16R8 or MMB0 via standard non-isolated USB to a mains-powered PC/laptop creates a conductive ground path from patient electrodes to earth/mains. The evaluation stack does **not** provide 2× MOPP isolation (4000 VAC dielectric withstand, ~8 mm creepage at 250 VAC working voltage). | Insert a **certified medical-grade 2× MOPP USB isolator** whenever a host PC/laptop is connected, OR operate strictly in **Mode 2 (untethered battery-only Wi-Fi/BLE wireless mode)**. Never connect a mains wall-wart to the MMB0 during human-subject recording. |
| **2** | **External 5V Battery Supply** | **CONDITIONAL PASS** | Powering the stack solely from an external 5V battery eliminates direct AC mains coupling and drastically reduces leakage current—provided no grounded test equipment or USB charger is plugged in simultaneously. | Disable/verify **no pass-through charging** during acquisition. Add over-current protection (fuse/PTC) and series patient-protection resistors on all electrode lines. |
| **3** | **Applied Part Classification** | **MANDATORY** | Non-invasive surface EEG/EOG/ECG/EMG electrodes must meet **Type BF (Body Floating)** applied part limits. *(Type CF—10 µA normal / 50 µA single-fault—applies only to direct cardiac contact.)* | Verify floating isolation and enforce leakage current limits: **≤ 100 µA (normal condition)** and **≤ 500 µA (single-fault condition)**. |
| **4** | **Single-Fault Testing** | **MANDATORY** | Under IEC 60601-1, earth leakage, enclosure/touch current, patient leakage, and patient auxiliary current must remain within limits under both normal and single-fault conditions. | Test under open earth, open neutral, insulation failure, and mains-on-applied-part (F-type) fault scenarios before any clinical trial. |
| **5** | **Input Protection & ESD/RFI Hardening** | **MANDATORY** | Bare ADS1299 analog inputs are vulnerable to electrostatic discharge (ESD) and cannot independently limit patient fault current. | Add external **10–47 kΩ series current-limiting resistors** on every electrode lead, low-leakage ESD/TVS clamping diodes, and differential/common-mode RFI filtering. |
| **6** | **Evaluation Kit Regulatory Status** | **DISCLOSURE** | TI ADS1299EEGFE-PDK + MMB0 is strictly an engineering evaluation kit and lacks IEC 60601-1 certification. | For clinical trials or rural deployment, migrate to a **custom medical PCB** integrating ADS1299 + ESP32-S3-N16R8 with reinforced 2× MOPP isolation, verified creepage/clearance, and full **ISO 14971** risk management documentation. |

---

## 4. Phase 2: Edge Processing & Resilient Rural Transmission

- **Packetization & Streaming:** The ESP32-S3-N16R8 packages digitized 24-bit ADS1299 channel frames and streams them at high throughput (**Socket.IO / WebSockets** over Wi-Fi in Mode 2, or isolated USB serial at **115200 baud+** in Mode 1 for Chords-style live waveform visualization).
- **Local Fail-Safe Diagnostics (Offline Resilience):** To bypass rural connectivity outages, the ESP32-S3-N16R8 executes lightweight local peak detection and status LED feedback:
  - **Cardiac Alert (Red LED):** Triggers a local bradycardia warning if R-R intervals exceed **1.2 seconds**.
  - **Signal Quality / Lead-Off Alert:** Displays real-time electrode contact status using ADS1299 hardware lead-off flags so health workers can immediately correct skin prep offline.

---

## 5. Phase 3: Backend Infrastructure & Multi-Stage Signal Conditioning

### 5.1 Backend Software Stack
- **API & Lifecycle:** Python **FastAPI** (asynchronous ingestion, auth, session management).
- **Real-Time Streaming:** **Socket.IO (WebSockets)** for low-latency bidirectional waveform and alert streaming.
- **Database:** **PostgreSQL** for longitudinal patient records, session metadata, and clinician-verified outcomes.
- **Hardware Acceleration:** GPU-accelerated inference (**CUDA / MPS**) configured for concurrent execution across all four binary classifiers, targeting **< 50 ms latency per batch window**.

### 5.2 Authoritative End-to-End Dataflow

```text
Raw Biopotential (ADS1299 24-bit V-EOG / H-EOG)
  └──► [Pre-Processing Stage 1] Adaptive AutoEncoder (Baseline Wander & Noise Suppression)
         └──► [Pre-Processing Stage 2] Wavelet-Based Neural Network (Saccadic Blink & EMG Artifact Isolation)
                └──► Conditioned Signal
                       ├──► [Branch A] PD vs. Control  (EEGNet -> BiLSTM -> Attention) ──► p_PD
                       ├──► [Branch B] AD vs. Control  (EEGNet -> BiLSTM -> Attention) ──► p_AD
                       ├──► [Branch C] MS vs. Control  (EEGNet -> BiLSTM -> Attention) ──► p_MS
                       └──► [Branch D] ALS vs. Control (EEGNet -> BiLSTM -> Attention) ──► p_ALS
                              └──► Two-Stage Clinical Verification Loop
                                     ├──► Confirmed High-Confidence Alert (Clinician UI + Chatbot)
                                     └──► Suppressed / Downgraded (Routine Monitoring / Re-Prep Prompt)
```

### 5.3 Two-Stage Deep Learning Artifact Removal Pipeline
1. **Stage 1 — Adaptive AutoEncoder (Baseline Wander & Noise Suppression):** Encodes raw ADS1299 waveforms into a compact latent representation and reconstructs a clean baseline, suppressing low-frequency baseline drift, DC offset, electrode-skin impedance fluctuations, and broadband/ambient noise while preserving diagnostic morphology.
2. **Stage 2 — Wavelet-Based Neural Network (Saccadic Blink & EMG Artifact Isolation):** Combines multi-resolution Wavelet Transform (WT) decomposition with a trainable neural gating/thresholding layer to isolate and remove transient saccadic eye-blink spikes and high-frequency EMG contamination without distorting true oculomotor signatures.
3. **Auxiliary EMG Fatigue Indexing (Branched Separately):** For non-EOG neuromuscular channels, **Full-Wave Rectification** (absolute value) is applied separately alongside time/frequency features (**MAV, RMS, Zero Crossings, PSD, MNF, MDF**) to track fatigue-induced spectral shifts toward lower frequencies.

---

## 6. Phase 4: Machine Learning Architecture & Clinical Verification

### 6.1 Sole Approved Standard: `EEGNet + BiLSTM + Attention`
**EEGNet + BiLSTM + Attention** is the sole approved model architecture across all biopotential and neurodegenerative disease screening pipelines (all legacy single-class and non-deep-learning classifiers are deprecated).

- **EEGNet (Compact Spatial–Spectral Extraction):** Depthwise and separable convolutions extract frequency-specific temporal and spatial filters with minimal parameters, preventing overfitting on clinical datasets and enabling TFLite/ONNX edge deployment.
- **BiLSTM (Bidirectional Temporal Context):** Models forward and backward sequential dependencies across non-stationary oculomotor and biopotential waveforms.
- **Attention Mechanism (Saliency & Interpretability):** Dynamically weights diagnostically salient time steps while down-weighting residual noise, providing clinicians with interpretable saliency evidence.

### 6.2 Four Dedicated Binary Classifiers (Parallel Fan-Out)

| Parallel Branch | Binary Classifier | Internal Blocks | Primary Target Biomarkers | Output Score |
| :--- | :--- | :--- | :--- | :--- |
| **Branch A** | **PD vs. Control** | EEGNet → BiLSTM → Attention | Hypometric saccades, bradykinetic velocity profiles, impaired smooth pursuit | `p_PD` |
| **Branch B** | **AD vs. Control** | EEGNet → BiLSTM → Attention | Antisaccade error rates, prolonged fixation latency, disrupted gaze-shift timing | `p_AD` |
| **Branch C** | **MS vs. Control** | EEGNet → BiLSTM → Attention | Internuclear ophthalmoplegia (INO), disconjugate gaze, nystagmus oscillations | `p_MS` |
| **Branch D** | **ALS vs. Control** | EEGNet → BiLSTM → Attention | Progressive oculomotor slowing, fatigue-induced velocity decay, micro-saccadic intrusions | `p_ALS` |

**Architectural Rationale:** Eliminates gradient interference and negative transfer between distinct disease dynamics; enables disease-specific BiLSTM temporal horizons, independent class-imbalance handling, calibrated threshold tuning, and modular edge updates.

### 6.3 Validation Framework (Pre-Deployment & Continuous)
- **Stratified Subject-Wise k-Fold Cross-Validation:** 5-fold or 10-fold splits strictly partitioned by **patient ID** to prevent data leakage. Report mean ± SD for **AUROC, AUPRC, Sensitivity, Specificity, and F1** per binary model.
- **Independent Clinical Threshold Tuning:** Optimize each model's decision threshold separately via **ROC / Youden's J** and **Precision-Recall** analysis to maximize early-screening sensitivity while bounding false-positive referrals.
- **Continuous Post-Deployment Monitoring:** Track SNR, baseline drift, electrode impedance, embedding distribution drift, prediction probability shifts, and clinician-verified outcomes to trigger automated alerts and scheduled retraining.

### 6.4 Two-Stage Clinical Verification Loop (Alert Confirmation Protocol)
No high-confidence clinical alert from any binary classifier is dispatched on a single pass:
1. **Gate 1 — Initial Prediction Gate (Primary Screening):**
   - Each model outputs a calibrated probability `p_i`.
   - If `p_i < τ_initial,i`: remain in **Routine Continuous Monitoring**.
   - If `p_i >= τ_initial,i`: enter **Provisional Alert (Pending Verification)** — no clinician escalation yet.
2. **Gate 2 — Secondary Re-Verification Trigger (Automated 3-Part Audit):**
   - Mandatory for all provisional alerts (especially `p_i >= τ_high,i`):
     - **Signal Quality & Artifact Re-Audit:** Confirm post-denoising SNR, baseline stability, electrode impedance, and residual Stage 1/2 artifact flags.
     - **Temporal Consistency & Saliency Check:** Re-evaluate on an independent/subsequent epoch and verify Attention weights focus on valid oculomotor segments.
     - **Re-Inference Pass:** Re-run the target binary model to obtain `p_i^(2)` and compare against `τ_confirm,i`.
3. **Final Escalation Outcome:**
   - **Confirmed High-Confidence Alert:** Both gates pass (`p_i^(2) >= τ_confirm,i` with valid signal quality). Log event, attach Attention saliency evidence, and dispatch to clinician dashboard and plain-language health chatbot.
   - **Suppressed / Downgraded Alert:** Stage 2 flags poor signal quality, artifact contamination, or `p_i^(2) < τ_confirm,i`. Suppress alert, log as unconfirmed transient, and prompt electrode/skin-prep re-check when SNR or impedance degrades.

---

## 7. Phase 5: Frontend Dashboard, Build Hygiene & Privacy Governance

### 7.1 Frontend Architecture
- **Stack:** Next.js + React, **Redux-Toolkit** (global telehealth state), **shadcn/ui** (accessible clinical UI), **GSAP** (smooth transitions between Heart/ECG and Muscle/EMG views).
- **Live Visualization:** High-performance canvas waveform rendering modeled on **Chords Web** for simultaneous raw and rectified biopotential inspection.
- **Plain-Language Clinical Chatbot:** Translates confirmed technical findings (with Attention saliency backing) into clear, non-alarmist next steps recommending professional clinical evaluation.

### 7.2 Production vs. Training Build Separation & `.gitignore` Policy
- Production bundles package **only** compiled inference artifacts, minimal runtime binaries, and optimized weights. Training scripts, Jupyter notebooks, raw datasets, and intermediate checkpoints are strictly excluded.
- Required `.gitignore` exclusions:
  ```gitignore
  # Local model weights & checkpoints
  *.h5
  *.pt
  *.pth
  *.ckpt
  *.onnx

  # Raw & processed datasets
  data/raw/
  data/processed/

  # Logs, caches & secrets
  *.log
  .env
  __pycache__/
  ```

### 7.3 Ethics, Biometric Security & Privacy as Contextual Integrity
- **Biometric Protection:** Raw EOG/EEG/ECG/EMG waveforms carry latent biometric signatures capable of re-identification; enforce strict privacy-centric access logging and encryption at rest/in transit.
- **Primary Use Limitation:** Strictly prohibit **Secondary Use** (e.g., insurance underwriting) and **Auxiliary Use** (e.g., pairing heart rate with browsing/social media activity).
- **Opt-Out & Right to Deletion:** Provide an explicit patient opt-out and complete deletion workflow removing both raw waveforms and derived model insights.
