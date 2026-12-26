"""Public dataset metadata registry and rational resampling helpers for offline training."""

from __future__ import annotations

from dataclasses import dataclass
from math import gcd

import numpy as np
from scipy.signal import resample_poly


@dataclass(frozen=True, slots=True)
class DatasetSpec:
    """Metadata descriptor for a public dataset or clinical biomarker anchor."""

    key: str
    disease_scope: str
    name: str
    accession: str
    modality: str
    native_sps: int | None
    has_dedicated_eog: bool
    h_eog_proxy_pair: tuple[str, str] | None
    v_eog_proxy_pair: tuple[str, str] | None
    notes: str


DATASET_REGISTRY: dict[str, DatasetSpec] = {
    "ds007526": DatasetSpec(
        key="ds007526",
        disease_scope="PD",
        name="PD-EEG Resting-State & Walking",
        accession="OpenNeuro ds007526 v1.0.2",
        modality="64-ch EEG (EGI Geodesic)",
        native_sps=None,
        has_dedicated_eog=False,
        h_eog_proxy_pair=("F7", "F8"),
        v_eog_proxy_pair=("Fp1+Fp2_avg", "REF"),
        notes="144 subjects (116 PD, 28 HC); includes MDS-UPDRS and MoCA metadata.",
    ),
    "ds007020": DatasetSpec(
        key="ds007020",
        disease_scope="PD",
        name="PD EEG Mortality Dataset",
        accession="OpenNeuro ds007020 v1.0.0",
        modality="BrainVision EEG (10-20)",
        native_sps=500,
        has_dedicated_eog=False,
        h_eog_proxy_pair=("F7", "F8"),
        v_eog_proxy_pair=("Fp1+Fp2_avg", "REF"),
        notes="Living vs. deceased PD cohort; no healthy control group.",
    ),
    "kaggle_pd_iowa": DatasetSpec(
        key="kaggle_pd_iowa",
        disease_scope="PD",
        name="Iowa 64-ch BrainVision PD EEG",
        accession="DOI 10.1016/j.parkreldis.2020.08.001",
        modality="64-ch EEG (BrainVision)",
        native_sps=None,
        has_dedicated_eog=False,
        h_eog_proxy_pair=("F7", "F8"),
        v_eog_proxy_pair=("Fp1+Fp2_avg", "REF"),
        notes="149 subjects (100 PD, 49 HC), 2 min eyes-open rest; CC0.",
    ),
    "ds004504": DatasetSpec(
        key="ds004504",
        disease_scope="AD",
        name="AHEPA Resting-State EEG (AD, FTD, CN)",
        accession="OpenNeuro ds004504 v1.0.9",
        modality="19-ch EEG (10-20, Cz ref.)",
        native_sps=500,
        has_dedicated_eog=False,
        h_eog_proxy_pair=("F7", "F8"),
        v_eog_proxy_pair=("Fp1+Fp2_avg", "REF"),
        notes="88 subjects (36 AD, 23 FTD, 29 CN); primary AD baseline benchmark.",
    ),
    "ds006036": DatasetSpec(
        key="ds006036",
        disease_scope="AD",
        name="Complementary Photo-Stimulation EEG",
        accession="OpenNeuro ds006036 v1.1.0",
        modality="19-ch EEG (10-20, Cz ref.)",
        native_sps=500,
        has_dedicated_eog=False,
        h_eog_proxy_pair=("F7", "F8"),
        v_eog_proxy_pair=("Fp1+Fp2_avg", "REF"),
        notes="Same 88 matched subjects as ds004504 with eyes-open intervals.",
    ),
    "physionet_2026_psg": DatasetSpec(
        key="physionet_2026_psg",
        disease_scope="AD",
        name="PhysioNet Challenge 2026 Dementia PSG",
        accession="arXiv:2612.29308",
        modality="PSG (EEG, EOG, ECG, EMG)",
        native_sps=None,
        has_dedicated_eog=True,
        h_eog_proxy_pair=("EOG-L", "EOG-R"),
        v_eog_proxy_pair=None,
        notes="Warns that naive broadband EOG fusion hurt performance across 41 submissions.",
    ),
    "eeget_als": DatasetSpec(
        key="eeget_als",
        disease_scope="ALS",
        name="EEGET-ALS Simultaneous EEG & Eye-Tracking",
        accession="PMC11193709",
        modality="32-ch EEG (10-10) + optical ET CSV",
        native_sps=None,
        has_dedicated_eog=False,
        h_eog_proxy_pair=("F7", "F8"),
        v_eog_proxy_pair=("Fp1+Fp2_avg", "REF"),
        notes=(
            "Unprocessed EDF preserves raw blinks/saccades synchronized with ET CSV. "
            "Download: Figshare 24485689 (1603 MB zip, 6 ALS + 170 HC)."
        ),
    ),
    "ucl_figshare_als": DatasetSpec(
        key="ucl_figshare_als",
        disease_scope="ALS",
        name="Longitudinal ALS Motor Imagery EEG",
        accession="DOI 10.5522/04/28156016",
        modality="Multi-session EEG (.mat)",
        native_sps=None,
        has_dedicated_eog=False,
        h_eog_proxy_pair=None,
        v_eog_proxy_pair=None,
        notes="289.96 MB longitudinal ALS cohort (Left/Right/Rest MI).",
    ),
    "ms_gap_transfer": DatasetSpec(
        key="ms_gap_transfer",
        disease_scope="MS",
        name="MS Transfer Learning Anchor (Gap Mitigation)",
        accession="PMC12891262 / arXiv:2506.08517v1",
        modality="No standalone public raw EOG MS dataset",
        native_sps=250,
        has_dedicated_eog=False,
        h_eog_proxy_pair=None,
        v_eog_proxy_pair=None,
        notes="Pre-train on healthy PSG/ET datasets; fine-tune on IRB-approved local EOG.",
    ),
    "ds004348": DatasetSpec(
        key="ds004348",
        disease_scope="PRETRAIN",
        name="EESM17 Ear-EEG Sleep PSG",
        accession="OpenNeuro ds004348",
        modality="Partial PSG (EEG, EOG, EMG) + ear-EEG",
        native_sps=None,
        has_dedicated_eog=True,
        h_eog_proxy_pair=("EOG-L", "EOG-R"),
        v_eog_proxy_pair=None,
        notes="9 healthy adults; artifact-removal pre-training.",
    ),
    "ds005178": DatasetSpec(
        key="ds005178",
        disease_scope="PRETRAIN",
        name="EESM23 Ear-EEG Sleep PSG",
        accession="OpenNeuro ds005178",
        modality="PSG (first 2 rec.) + ear-EEG",
        native_sps=None,
        has_dedicated_eog=True,
        h_eog_proxy_pair=("EOG-L", "EOG-R"),
        v_eog_proxy_pair=None,
        notes="10 healthy adults; EOG present in first 2 PSG sessions.",
    ),
    "ds007338": DatasetSpec(
        key="ds007338",
        disease_scope="PRETRAIN",
        name="EEGEyeNet Subset",
        accession="OpenNeuro ds007338",
        modality="EEG + optical ET",
        native_sps=None,
        has_dedicated_eog=False,
        h_eog_proxy_pair=None,
        v_eog_proxy_pair=None,
        notes="Dots gaze task pairing scalp EEG with optical eye tracking.",
    ),
    "ds008302": DatasetSpec(
        key="ds008302",
        disease_scope="PRETRAIN",
        name="Cognitive Overload & Rest",
        accession="OpenNeuro ds008302",
        modality="64-ch EEG + ECG + PPG + ET",
        native_sps=None,
        has_dedicated_eog=False,
        h_eog_proxy_pair=None,
        v_eog_proxy_pair=None,
        notes="124 healthy young adults; rest and digit-span gaze benchmarks.",
    ),
}


def resample_to_target_sps(
    signal: np.ndarray,
    src_sps: int,
    target_sps: int = 250,
) -> np.ndarray:
    """Resample ``signal`` along the last axis from ``src_sps`` to ``target_sps``."""
    if src_sps <= 0 or target_sps <= 0:
        raise ValueError(
            f"Sampling rates must be positive, got src_sps={src_sps}, target_sps={target_sps}"
        )
    arr = np.asarray(signal, dtype=np.float64)
    if arr.size == 0 or arr.shape[-1] == 0:
        raise ValueError("Signal must be non-empty along the last axis")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Signal contains NaN or Inf values")
    if src_sps == target_sps:
        return arr.copy()

    divisor = gcd(src_sps, target_sps)
    up = target_sps // divisor
    down = src_sps // divisor
    return np.asarray(resample_poly(arr, up, down, axis=-1), dtype=np.float64)
