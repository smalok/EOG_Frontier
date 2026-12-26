# Public EOG, EEG, and PSG Datasets & Clinical Sources
## Technical Documentation for the 2-Channel H-EOG / V-EOG Neurodegenerative Telehealth Pipeline

**Document File:** `EOG_Datasets_And_Clinical_Sources.md`  
**Document Date:** 2026-12-21  
**Target Pathologies:** Parkinson's Disease (PD), Alzheimer's Disease (AD), Multiple Sclerosis (MS), Amyotrophic Lateral Sclerosis (ALS)  
**Target Acquisition Hardware:** TI ADS1299EEGFE-PDK (stacked on MMB0) + External 5V Battery + ESP32-S3-N16R8 Dual-Mode (USB Serial / Wi-Fi WebSocket)  
**Signal Specification:** 2-Channel Differential EOG (`CH1 = H-EOG`, `CH2 = V-EOG`, `CH3–CH8` powered down `0x81`), **250 SPS** (`CONFIG1 = 0x96`), 1 Hz internal square-wave self-test  
**ML Pipeline:** Two-Stage Deep Learning Artifact Removal (Adaptive AutoEncoder + Wavelet-Based Neural Network) + Four Dedicated Binary `EEGNet + BiLSTM + Attention` Classifiers  

---

## 1. Executive Summary & Research Gap Findings

A comprehensive search across **OpenNeuro, PhysioNet, PubMed/PMC, arXiv, UCL Figshare, GitHub, and Kaggle** confirms that **no single public repository or published study** currently provides a unified **2-channel H-EOG/V-EOG electrode dataset** spanning all four target neurodegenerative conditions (**PD, AD, MS, and ALS**).

Existing public resources split across three distinct tiers:
1. **Disease-Specific Scalp EEG / Multimodal Datasets:** High-resolution clinical datasets (typically 19–64 channels, 500 Hz) for **PD**, **AD**, and **ALS**, often without dedicated bipolar H-EOG/V-EOG electrodes.
2. **Simultaneous EEG + Eye-Tracking / PSG Benchmarks:** Healthy or clinical datasets pairing EEG with infrared/video eye-tracking or polysomnography (PSG) EOG channels, useful for **pre-training artifact removal** (blink/saccade isolation) and validating cross-modal oculomotor representations.
3. **Multi-Disease Oculomotor Literature (Camera/IR Eye Tracking):** Clinical biomarker reviews comparing PD, AD, MS, and ALS together (e.g., `PMC12891262`, `arXiv:2506.08517v1`), which establish distinct diagnostic gaze signatures but rely on optical eye trackers rather than surface Ag/AgCl EOG electrodes.

> **Important Note on Hardware & Dataset Compatibility:** Public EEG/PSG datasets recorded at 500 Hz or with 19–64 scalp channels require resampling to **250 SPS**, spatial channel selection/projection (e.g., frontal/frontopolar pairs approximating H-EOG/V-EOG activity where dedicated EOG channels are absent), and domain adaptation before transfer to the live **TI ADS1299 2-channel EOG** stream.

---

## 2. Master Dataset Comparison Matrix

| Disease / Scope | Dataset Name & Accession | Primary Modality | Sample Count / Cohort | Recording Length / Size | Sampling Rate | EOG Availability | Access / License |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **PD** | **OpenNeuro `ds007526`** (PD-EEG: Resting-State & Walking) | 64-ch EEG (EGI Geodesic) | **144** (116 PD, 28 HC) | ~4 min rest (144 rec.) + ~4 min walk (133 rec.) | Clinical EEG | No dedicated bipolar EOG (frontal scalp proxies only) | CC0 / OpenNeuro |
| **PD** | **OpenNeuro `ds007020`** (PD EEG Mortality Dataset) | Clinical BrainVision EEG (10–20) | PD living vs. deceased (no HC) | Resting-state eyes-open | **500 Hz** | No dedicated EOG | OpenNeuro |
| **PD** | **Kaggle / Iowa 64-ch BrainVision PD EEG** | 64-ch EEG (BrainVision) | **149** (100 PD, 49 HC) | 2 min/subject resting eyes-open | Clinical EEG | No dedicated EOG | CC0 / Kaggle |
| **AD** | **OpenNeuro `ds004504`** (AHEPA AD, FTD & HC) | 19-ch EEG (10–20, Cz ref.) | **88** (36 AD, 23 FTD, 29 CN) | 485.5 min AD, 276.5 min FTD, 402 min CN | **500 Hz** | No dedicated EOG (Fp1/Fp2, F7/F8 proxies) | CC0 / OpenNeuro |
| **AD** | **OpenNeuro `ds006036`** (Complementary Photo-Stimulation) | 19-ch EEG (10–20, Cz ref.) | **88** (matching `ds004504`) | 174.94 min AD, 101.56 min FTD, 186.50 min CN | **500 Hz** | No dedicated EOG (eyes-open intervals) | CC0 / OpenNeuro |
| **AD / MCI** | **PhysioNet Challenge 2026** (Single-Night PSG, `arXiv:2612.29308`) | PSG (EEG, **EOG**, ECG, EMG) | Multi-center challenge cohort (41 submissions analyzed) | Single-night PSG | Varies | **Yes (PSG EOG)** | PhysioNet / arXiv |
| **ALS** | **EEGET-ALS** (`PMC11193709`) | 32-ch EEG (10–10) + **Eye-Tracking** | ALS patients & HC (speller tasks) | Multi-scenario EDF + ET CSV | Lab EEG + ET | **Optical ET CSV** (paired with raw EEG) | Open Access / PMC |
| **ALS** | **Longitudinal ALS EEG (UCL Figshare)** | Multi-session EEG (g.USBamp) | Longitudinal ALS cohort (L/R/Rest MI) | **289.96 MB** (`.mat` files) | Lab EEG | No dedicated EOG | Public / Figshare |
| **MS** | *No standalone public raw EOG MS benchmark found* | — | — | — | — | Rely on `PMC12891262` & `arXiv:2506.08517v1` biomarker specs + local clinical collection | Gap Identified |
| **Pre-training / Artifact** | **OpenNeuro `ds004348`** (EESM17 Ear-EEG Sleep) | Partial PSG (**EEG, EOG, EMG**) + 14-ch ear-EEG | **9** healthy adults | Overnight sleep + wake baseline | Lab PSG | **Yes (PSG EOG)** | CC0 / OpenNeuro |
| **Pre-training / Artifact** | **OpenNeuro `ds005178`** (EESM23 Ear-EEG Sleep) | PSG (first 2 rec.) + ear-EEG | **10** healthy adults | Overnight sleep + video baseline | Lab PSG | **Yes (first 2 PSG sessions)** | CC0 / OpenNeuro |
| **Pre-training / Gaze** | **OpenNeuro `ds007338`** (EEGEyeNet Subset) | EEG + Simultaneous Eye-Tracking | Benchmark subset (full dataset via OSF) | Dots gaze task | Lab EEG + ET | **Optical ET** paired with EEG | CC0 / OpenNeuro |
| **Pre-training / Gaze** | **OpenNeuro `ds008302`** (Cognitive Overload & Rest) | 64-ch EEG + ECG + PPG + Eye-Tracking | **124** healthy young adults | Rest (EO/EC) + digit-span task | Lab EEG + ET | **Optical ET / pupillometry** | CC0 / OpenNeuro |
| **Pre-training / Gaze** | **OpenNeuro `ds007537`** (Smartphone Interaction) | 64-ch EEG + Eye-Tracking + PPG + GSR | **30** metadata / **23** README adults | 10 min phone use + 5 min video | TTL-synced | **Optical ET** | CC0 / OpenNeuro |

---

## 3. Detailed Disease-Specific Dataset Profiles

### 3.1 Parkinson's Disease (PD)
- **OpenNeuro `ds007526` — PD-EEG: Resting-State & Walking EEG**
  - **URL:** https://openneuro.org/datasets/ds007526/versions/1.0.2
  - **Cohort:** 144 participants (**116 PD**, **28 HC**); PD inclusion: age 40–90, Hoehn & Yahr ≤ 3, MoCA ≥ 21.
  - **Signals & Files:** 64-channel Geodesic EEG System 400 (10–20 montage), BIDS format. Includes 144 resting-state eyes-open recordings (~4 min) and 133 walking recordings (~4 min). Clinical metadata includes **MDS-UPDRS** (item-level in `full_UPDRS_data.tsv`), **MoCA**, **CTT**, and longitudinal follow-up subset.
  - **Telehealth Alignment:** Strongest open PD clinical cohort for baseline neural/oculomotor dynamics and severity grading, though lacks dedicated bipolar H-EOG/V-EOG channels.
- **OpenNeuro `ds007020` — EEG Mortality Dataset in Parkinson's Disease**
  - **URL:** https://openneuro.org/datasets/ds007020/versions/1.0.0
  - **Signals & Format:** Clinical BrainVision EEG (`.vhdr`, `.eeg`, `.vmrk`), **500 Hz**, 10–20 montage, resting-state eyes-open. Binary outcome labels (`living` / `deceased`). *No healthy control group.*
- **Kaggle — Rest Eyes Open Parkinson's Disease 64-Channel EEG**
  - **URL:** https://www.kaggle.com/datasets/anthonyylee/rest-eyes-open-parkinsons-disease-64-channel-eeg
  - **Cohort:** **149 subjects** (**100 PD**, **49 HC**), 2 minutes resting-state eyes-open per subject (DOI: `10.1016/j.parkreldis.2020.08.001`, CC0).
- **EOG Hardware Precedent (UCSD BENG 186B):** Student prototype measuring **inter-saccadic intervals (ISI)** from H-EOG and V-EOG to track PD progression (not a large public downloadable dataset, but validates electrode placement and ISI feature extraction).

### 3.2 Alzheimer's Disease (AD)
- **OpenNeuro `ds004504` — AHEPA Resting-State EEG (AD, FTD, CN)**
  - **URL:** https://openneuro.org/datasets/ds004504/versions/1.0.9 (Data descriptor: https://www.mdpi.com/2306-5729/8/6/95)
  - **Cohort:** **88 participants** — **36 AD** (mean MMSE 17.75 ± 4.5, mean age 66.4 ± 7.9), **23 FTD** (mean MMSE 22.17 ± 8.22, mean age 63.6 ± 8.2), **29 CN** (MMSE 30, mean age 67.9 ± 5.4).
  - **Duration & Signals:** **485.5 min AD**, **276.5 min FTD**, **402 min CN**. 19 scalp electrodes (10–20, Cz reference), **500 Hz**, skin impedance < 5 kΩ. Includes preprocessed derivatives using ASR and RunICA (ICLabel eye/jaw artifact removal).
  - **Telehealth Alignment:** Primary open AD benchmark for training the AD vs. Control classifier baseline; downsampling 500 Hz → 250 SPS aligns directly with the ADS1299 `CONFIG1 = 0x96` rate.
- **OpenNeuro `ds006036` — Complementary Eyes-Open Photo-Stimulation EEG**
  - **URL:** https://openneuro.org/datasets/ds006036/versions/1.1.0
  - **Cohort & Duration:** Same **88 matched participants** as `ds004504`. **174.94 min AD**, **101.56 min FTD**, **186.50 min CN**. Eyes-open intervals provide more realistic blink/oculomotor dynamics than purely eyes-closed rest.
- **PhysioNet Challenge 2026 / `arXiv:2612.29308` (PSG Dementia Prediction)**
  - Analysis of 41 submissions predicting MCI/AD/dementia from single-night PSG (**EEG, EOG, ECG, EMG**). Crucially notes that **adding EOG broadly without a tailored integration strategy was negatively associated with model performance**, reinforcing our architecture's use of dedicated **two-stage denoising** and **modality-specific classifiers**.

### 3.3 Multiple Sclerosis (MS)
- **Public Dataset Gap:** No standalone, open-access, raw 2-channel EOG or clinical PSG benchmark specifically labeled for Multiple Sclerosis was identified in indexed public repositories (OpenNeuro, PhysioNet, Kaggle).
- **Clinical & Biomarker Anchors:**
  - *Eye tracking as a digital biomarker in neurodegenerative diseases* (`PMC12891262`)
  - *Guidelines for Gaze-based Neural Preliminary Diagnosis* (`arXiv:2506.08517v1`)
  - Both establish MS-specific oculomotor signatures (**internuclear ophthalmoplegia [INO]**, slowed adducting saccades, disconjugate gaze, nystagmus oscillations) using camera/IR eye trackers rather than surface EOG.
- **Recommended Strategy for MS:** Pre-train the **Wavelet-Based Neural Network + EEGNet-BiLSTM-Attention** encoder on healthy simultaneous EEG/EOG/eye-tracking benchmarks (`ds004348`, `ds005178`, `ds007338`, `ds008302`), then fine-tune on locally acquired ADS1299 2-channel H-EOG/V-EOG data under an IRB-approved clinical protocol.

### 3.4 Amyotrophic Lateral Sclerosis (ALS)
- **EEGET-ALS (`PMC11193709`) — EEG & Eye-Tracking Dataset of ALS Patients & Healthy Controls**
  - **URL:** https://pmc.ncbi.nlm.nih.gov/articles/PMC11193709/
  - **Signals & Format:** **32 raw EEG channels** (10–10 system + 2 reference behind ear) in `EEG.edf` paired with synchronized **eye-tracking data** in `ET.csv`, plus `scenario.json`, `info.json`, `eeg.json`, and `EEGTimeStamp.txt`. No preprocessing applied (preserves raw blinks and saccades).
  - **Telehealth Alignment:** Highly valuable for correlating **true oculomotor gaze events** (`ET.csv`) with frontal biopotentials during eye-movement-driven tasks in actual ALS patients.
- **Longitudinal ALS EEG Dataset for Motor Imagery (UCL Figshare)**
  - **URL:** https://rdr.ucl.ac.uk/articles/dataset/Longitudinal_ALS_EEG_Dataset_for_Motor_Imagery_Studies/28156016 (DOI: `10.5522/04/28156016`)
  - **Size & Format:** **289.96 MB** (`.mat` subject structs containing Left, Right, and Rest motor imagery trials; g.USBamp + BCI2000).
- **ALS EOG Assistive Literature:** Auditory EOG communication system for ALS (`PMC7242332`) and closed-eye EOG interface using OpenBCI and k-NN demonstrate feasibility of low-channel-count surface EOG in late-stage ALS.

---

## 4. Clinical Oculomotor Biomarker Alignment (2-Channel H-EOG / V-EOG)

| Pathology | Primary Clinical Oculomotor Biomarkers | H-EOG (`CH1`) Sensitivity | V-EOG (`CH2`) Sensitivity | Pipeline Alignment |
| :--- | :--- | :--- | :--- | :--- |
| **Parkinson's Disease (PD)** | Hypometric saccades, bradykinetic velocity profiles, prolonged inter-saccadic intervals (ISI), impaired smooth pursuit | **High** (horizontal saccade amplitude & velocity) | **Moderate–High** (blink rate & vertical saccades) | Binary Classifier 1: PD vs. Control |
| **Alzheimer's Disease (AD)** | Elevated antisaccade error rates, prolonged fixation latency, disrupted gaze-shift timing | **High** (antisaccade latency & directional errors) | **Moderate** (blink suppression during fixation) | Binary Classifier 2: AD vs. Control |
| **Multiple Sclerosis (MS)** | Internuclear ophthalmoplegia (INO), slowed adducting saccades, nystagmus oscillations, disconjugate gaze | **High** (adduction/abduction velocity asymmetry & horizontal nystagmus) | **Moderate** (vertical nystagmus / skew) | Binary Classifier 3: MS vs. Control |
| **ALS** | Progressive oculomotor slowing, fatigue-induced velocity decay, micro-saccadic intrusions | **High** (sustained horizontal saccade fatigue) | **Moderate–High** (vertical gaze & blink slowing) | Binary Classifier 4: ALS vs. Control |

---

## 5. Signal Preprocessing & Pipeline Integration

To bridge public research datasets (19–64 ch, 500 Hz, or optical ET) with the **TI ADS1299-MMB0 + ESP32-S3-N16R8** 2-channel EOG stream:

1. **Resampling & Bandpass Alignment:** Downsample 500 Hz datasets (e.g., `ds004504`, `ds006036`, `ds007020`) to **250 SPS** matching ADS1299 `CONFIG1 = 0x96`.
2. **Stage 1 Denoising — Adaptive AutoEncoder:** Suppresses low-frequency baseline wander, electrode drift, and broadband ambient noise while preserving true saccadic step/ramp morphology.
3. **Stage 2 Denoising — Wavelet-Based Neural Network:** Multi-resolution wavelet decomposition with learned neural gating isolates non-stationary blink spikes and high-frequency EMG contamination from diagnostic oculomotor waveforms.
4. **Classification Architecture:** Four dedicated binary **`EEGNet + BiLSTM + Attention`** models (PD, AD, MS, ALS vs. Healthy Control) prevent negative cross-pathology interference noted in multimodal PSG studies (`arXiv:2612.29308`).
5. **Hardware Calibration:** Pre-acquisition verification uses the ADS1299 internal **1 Hz square-wave self-test** (`CONFIG2 = 0xD0`, `CHxSET = 0x55`, Gain = 12×) before switching to normal electrode input (`CHxSET = 0x50`).

---

## 6. IEC 60601-1 Compliance Disclaimer & Source Integrity

- **Prototype Evaluation Notice:** Per Texas Instruments documentation, the **ADS1299EEGFE-PDK + MMB0** evaluation kit is **not** an IEC 60601-1 certified medical device. Human-subject recording requires **2× MOPP galvanic isolation** (4000 VAC dielectric withstand, ~8 mm creepage) or untethered **external 5V battery-only wireless operation**, **Type BF** patient leakage limits (≤100 µA normal / ≤500 µA single-fault), external **10–47 kΩ** series current-limiting resistors, and ESD/TVS clamping.
- **Public Dataset Scope:** This documentation covers indexed public repositories (OpenNeuro, PhysioNet, PMC, arXiv, Figshare, Kaggle, GitHub). Private clinical cohorts and paywalled conference datasets are excluded.
