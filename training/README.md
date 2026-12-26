# Offline Training & Dataset Catalog (`training/`)

This directory contains **offline-only** dataset metadata, download/preprocessing
helpers, self-supervised Stage 1/2 denoising pre-training, subject-wise
cross-validation splitters, PR/Youden threshold calibration, and the training CLI.
It is **strictly excluded** from the production backend Docker image and must never
be imported by `backend/app/ml/`.

All models in the repository currently ship as **untrained architectural scaffolds**
(`is_untrained_scaffold=True`). Place raw downloads under `data/raw/`, preprocessed
arrays under `data/processed/`, and trained weights under `checkpoints/` or
`artifacts/models/` (all git-ignored).

## Master Dataset Matrix

| Disease / Scope | Dataset & Accession | Modality | Cohort | Sampling Rate | EOG Availability | License / Source |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **PD** | OpenNeuro `ds007526` | 64-ch EEG (EGI Geodesic) | 144 (116 PD, 28 HC) | 250 Hz (50 Hz mains) | Unipolar `EOG1`–`EOG4` present in `.set` | CC0 / OpenNeuro |
| **PD** | OpenNeuro `ds007020` | BrainVision EEG (10–20) | PD living vs. deceased (no HC) | 500 Hz | No dedicated EOG | OpenNeuro |
| **PD** | Kaggle / Iowa 64-ch PD EEG (`10.1016/j.parkreldis.2020.08.001`) | 64-ch EEG (BrainVision) | 149 (100 PD, 49 HC) | Clinical EEG | No dedicated EOG | CC0 / Kaggle |
| **AD** | OpenNeuro `ds004504` | 19-ch EEG (10–20, Cz ref.) | 88 (36 AD, 23 FTD, 29 CN) | 500 Hz | Fp1/Fp2, F7/F8 proxies | CC0 / OpenNeuro |
| **AD** | OpenNeuro `ds006036` | 19-ch EEG photo-stim (10–20) | 88 (matched to `ds004504`) | 500 Hz | Frontal proxies (eyes-open) | CC0 / OpenNeuro |
| **AD / MCI** | PhysioNet Challenge 2026 (`arXiv:2612.29308`) | Single-night PSG (EEG, EOG, ECG, EMG) | Multi-center challenge | Varies | Yes (PSG EOG) | PhysioNet / arXiv |
| **ALS** | EEGET-ALS (`PMC11193709`) | 32-ch EEG (10–10) + optical ET | ALS & HC (speller tasks) | Lab EEG + ET | Paired optical ET CSV | Open Access / PMC |
| **ALS** | UCL Figshare Longitudinal ALS (`10.5522/04/28156016`) | Multi-session EEG (`.mat`) | Longitudinal ALS MI cohort | Lab EEG | No dedicated EOG | Public / Figshare |
| **MS** | *No standalone public raw EOG MS benchmark* | — | — | — | **Gap Identified** | Transfer learning + local IRB |
| **Pre-training** | OpenNeuro `ds004348` (EESM17) | Partial PSG + 14-ch ear-EEG | 9 healthy adults | Lab PSG | Yes (PSG EOG) | CC0 / OpenNeuro |
| **Pre-training** | OpenNeuro `ds005178` (EESM23) | PSG (first 2 rec.) + ear-EEG | 10 healthy adults | Lab PSG | Yes (first 2 sessions) | CC0 / OpenNeuro |
| **Pre-training** | OpenNeuro `ds007338` (EEGEyeNet subset) | EEG + simultaneous ET | Benchmark subset | Lab EEG + ET | Optical ET paired w/ EEG | CC0 / OpenNeuro |
| **Pre-training** | OpenNeuro `ds008302` | 64-ch EEG + ECG + PPG + ET | 124 healthy young adults | Lab EEG + ET | Optical ET / pupillometry | CC0 / OpenNeuro |
| **Pre-training** | OpenNeuro `ds007537` | 64-ch EEG + ET + PPG + GSR | 30 metadata / 23 README | TTL-synced | Optical ET | CC0 / OpenNeuro |

## Disk-Budget & Cohort Exclusions (Step 3)

Measured against local workspace capacity (~15.7 GB free on `C:`):

- `ds004348` full overnight PSG (**12.6 GB**): **excluded**; download only the compact wake PSG subset for denoising pre-training.
- `ds005178` (**90.7 GB**): **excluded** (exceeds disk budget).
- `ds008302` (**206.9 GB**): **excluded** (exceeds disk budget).
- `ds007020`: **excluded** from binary screening CV (PD living vs. deceased — no healthy control cohort).
- `ucl_figshare_als`: **excluded** from binary screening CV (longitudinal ALS-only cohort — no healthy control group).

## Step 3 End-to-End Workflow

1. **Download compact public datasets** into git-ignored `data/raw/`:

   ```powershell
   python -m training.download_datasets --datasets all_compact
   ```

2. **Preprocess to the shared 250 SPS `.npz` contract** (raw `µV`, no global z-scoring):

   ```powershell
   python -m training.preprocessing --dataset all_compact
   ```

   Public 500 Hz datasets (`ds004504`, `ds006036`, `ds007020`) are downsampled via
   `resample_to_target_sps(..., src_sps=500, target_sps=250)` to align with ADS1299
   `CONFIG1 = 0x96` (250 SPS).

3. **Self-supervised Stage 1/2 denoising pre-training** (`AdaptiveAutoEncoder` + `WaveletArtifactNet`):

   ```powershell
   python -m training.pretrain_denoising `
     --data-npz data\processed\ds004348_pretrain.npz data\processed\ds007338_pretrain.npz `
     --epochs 15 `
     --out-path checkpoints\denoiser_pretrained.pt `
     --manifest-dir artifacts\models
   ```

4. **Subject-wise stratified K-fold classifier training & OOF threshold calibration**:

   ```powershell
   python -m training.train_pipeline --disease AD --data-npz data\processed\ds006036_ad.npz --pretrained-denoiser checkpoints\denoiser_pretrained.pt --folds 5 --output-dir artifacts\models
   python -m training.train_pipeline --disease PD --data-npz data\processed\ds007526_pd.npz --pretrained-denoiser checkpoints\denoiser_pretrained.pt --folds 5 --output-dir artifacts\models
   python -m training.train_pipeline --disease ALS --data-npz data\processed\eeget_als.npz --pretrained-denoiser checkpoints\denoiser_pretrained.pt --folds 5 --output-dir artifacts\models
   ```

   Each run atomically updates `artifacts/models/manifest.json` with SHA-256 digests,
   epoch- and subject-level CV metrics, and calibrated `initial`/`confirm`/`high` thresholds.
   Trained checkpoints can be loaded optionally in the backend by setting `MODEL_WEIGHTS_DIR=artifacts/models`.

5. **Multiple Sclerosis (MS) gap transfer protocol:** See [MS_TRANSFER_PROTOCOL.md](MS_TRANSFER_PROTOCOL.md).

## Quick Smoke Checks

```powershell
python -m training.train_pipeline --disease ALS --folds 5 --dry-run
python -m training.pretrain_denoising --synthetic-smoke --epochs 2 --out-path $env:TEMP\eog_smoke_den.pt
python -m training.train_pipeline --disease AD --folds 3 --epochs 2 --synthetic-smoke --pretrained-denoiser $env:TEMP\eog_smoke_den.pt --output-dir $env:TEMP\eog_smoke_art
```

Synthetic smoke runs always stamp `validation_status: "synthetic_smoke_only"` and
`is_untrained_scaffold: true`.

## Verified Known Limitations (Post-Step-3 Integration Notes)

- **Train/serve filter gap:** Offline `.npz` epochs apply zero-phase `0.5–40 Hz` bandpass
  + `50 Hz` notch filtering before per-epoch z-score + denoiser. Live ADS1299 hardware
  streams must apply equivalent causal/windowed bandpass + mains notch conditioning
  before calling `/inference/analyze-epoch` or Socket.IO `eog_epoch`.
- **Small-cohort & confounder caveats:**
  - `EEGET-ALS` contains only **6 ALS subjects** (home recordings, older adults) vs.
    **170 HC** (lab recordings, younger adults), producing high-variance fold metrics and
    low subject-level F1 (`0.211`) despite high AUROC (`0.912 ± 0.049`).
  - `ds007526` (`116 PD` vs. `28 HC`) uses resting-state unipolar `EOG1`/`EOG2` (`r=0.80`)
    without cued saccade tasks, limiting separation (`subject AUROC 0.689 ± 0.098`).
  - `MS` has **zero** standalone public raw EOG benchmarks and remains
    `is_untrained_scaffold=true` until IRB-approved local recording.
