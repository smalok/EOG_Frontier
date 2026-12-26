# Multiple Sclerosis (MS) Transfer Learning Protocol

## 1. Verified Public Dataset Gap

A systematic search across **OpenNeuro**, **PhysioNet**, and **Kaggle** confirmed
that **no standalone public raw 2-channel EOG benchmark exists for Multiple
Sclerosis (MS)**. Consequently, the `MS` branch in `artifacts/models/manifest.json`
MUST remain marked as an untrained architectural scaffold (`is_untrained_scaffold: true`)
until locally acquired, IRB-approved human ADS1299 recordings are collected and
validated via subject-wise cross-validation.

Do **not** substitute unrelated neurological cohorts (e.g., PD/AD) as synthetic MS
positives.

## 2. Clinical Oculomotor Biomarkers to Target

Transfer learning evaluation and feature inspection should anchor on published MS
oculomotor signatures (`PMC12891262`, `arXiv:2506.08517v1`):

- **Internuclear ophthalmoplegia (INO):** reduced peak velocity and prolonged latency
  of adducting horizontal saccades on `CH1` (H-EOG) with contralateral abducting
  nystagmus.
- **Disconjugate gaze:** asymmetric saccadic gain/overshoot between rightward and
  leftward horizontal deflections.
- **Fixation instability & nystagmus:** square-wave jerks and rhythmic pendular or
  gaze-evoked oscillations captured in low-frequency (0.5–10 Hz) H-EOG/V-EOG bands.
- **Impaired smooth pursuit:** saccadic intrusion ("catch-up" saccades) during
  sinusoidal horizontal/vertical tracking targets.

## 3. IRB & IEC 60601-1 Safety Prerequisites

Before recording any human participant on the ADS1299EEGFE-PDK + ESP32-S3 stack:

1. Obtain formal **IRB / Ethics Committee approval** and written informed consent
   covering de-identified biopotential storage and offline ML training.
2. Complete all hardware isolation, leakage-current, and HIL safety checks in:
   - [IEC_60601_SAFETY_BOUNDARIES.md](../docs/IEC_60601_SAFETY_BOUNDARIES.md)
   - [IEC_60601_PHYSICAL_TEST_AND_HIL_RUNBOOK.md](../docs/IEC_60601_PHYSICAL_TEST_AND_HIL_RUNBOOK.md)
3. Verify battery-only / isolated power operation and keep patient-applied leads
   electrically isolated from mains-referenced laptops or USB hubs.

## 4. ADS1299 Acquisition Protocol

| Parameter | Required Setting |
| :--- | :--- |
| Sample rate | **250 SPS** (`CONFIG1 = 0x96`, production lock) |
| Active channels | `CH1 = H-EOG` (bitemporal differential), `CH2 = V-EOG` (supra-/infra-orbital differential) |
| Unused channels | `CH3`–`CH8 = 0x81` (powered down) |
| Task duration | **1–4 minutes** per session covering: horizontal saccades (±15°/±20°), smooth pursuit, central fixation (eyes open), and cued blinks |
| Subject labels | De-identified `subject_id` (e.g. `MS-SITE1-001`, `HC-SITE1-001`) strictly consistent across all exported CSVs for a participant |
| Export format | Backend session export (`GET /api/v1/sessions/{id}/export?format=csv` or `npz`) preserving raw microvolts (`µV`) — **do not globally z-score** |

Target at least **10–15 unique MS subjects and 10–15 matched HC subjects** before
interpreting 5-fold subject-wise CV metrics.

## 5. Offline Conversion & Fine-Tuning Workflow

1. **Convert exported clinic CSVs to the shared `.npz` contract** (`X: float32 (N, 2, 250)`
   in raw `µV`, `y: int64 (N,)` with `0=HC, 1=MS`, `subject_ids: (N,)`, optional
   `metadata_json`) using `training.preprocessing.preprocess_2ch_signal`:

   ```python
   # Read each exported session CSV (columns: sample_index, timestamp_ms, h_eog_uv, v_eog_uv)
   # and pass np.vstack([h_eog_uv, v_eog_uv]) to preprocess_2ch_signal(..., src_sps=250, epoch_len=250).
   # Verify X.dtype == np.float32, X.shape[1:] == (2, 250), np.isfinite(X).all(),
   # and consistent binary labels per unique subject_id before saving via np.savez_compressed.
   ```

2. **Fine-tune from the pre-trained Stage 1/2 denoiser** (`checkpoints/denoiser_pretrained.pt`)
   with strict subject-wise 5-fold CV and honest status stamping:

   ```powershell
   python -m training.train_pipeline `
     --disease MS `
     --data-npz data\processed\ms_local.npz `
     --pretrained-denoiser checkpoints\denoiser_pretrained.pt `
     --folds 5 `
     --epochs 25 `
     --batch-size 64 `
     --lr 1e-3 `
     --patience 6 `
     --output-dir artifacts\models `
     --validation-status clinical_hardware_validated
   ```

   *(Use `--validation-status public_proxy_cv_trained` for non-clinical pilot/proxy runs;
   `clinical_hardware_validated` should only be applied after completed IRB study review
   and external test-set sign-off.)*
