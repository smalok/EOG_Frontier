"""Lazy singleton facade over backend/app/ml/ production inference modules."""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from app.core.config import get_settings
from app.ml.ads1299_protocol import (
    DEFAULT_SAMPLE_RATE_SPS,
    ADS1299FrameDecoder,
    DecodedFrame,
)
from app.ml.chatbot import ChatbotGuidance, PlainLanguageChatbot
from app.ml.classifier import DISEASES, DiseaseThresholds
from app.ml.emg_fatigue import EmgFatigueMetrics, compute_emg_fatigue_metrics
from app.ml.ensemble import (
    BranchPrediction,
    EnsemblePrediction,
    ParallelScreeningEnsemble,
    compute_saliency_focus_score,
)
from app.ml.scale_features import extract_epoch_scale_features
from app.ml.signal_filter import CausalEogPrefilter
from app.ml.signal_quality import SignalQualityAuditor, SignalQualityReport
from app.ml.stage2_wavelet_nn import DenoisedResult, TwoStageDenoiser
from app.ml.verification_loop import TwoStageVerificationEngine, VerificationDecision

_EPS = 1e-8
_LOG = logging.getLogger(__name__)
_VERIFIED_TRAINING_STATUSES: frozenset[str] = frozenset(
    {
        "public_proxy_cv_trained",
        "synthetic_biomarker_baseline",
        "experimental_low_sample",
        "clinical_hardware_validated",
    }
)
_VERIFIED_DENOISER_STATUSES: frozenset[str] = frozenset(
    {"public_proxy_pretrained", "public_proxy_cv_trained", "clinical_hardware_validated"}
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class _InMemoryPipelineGraph(nn.Module):
    """Fused Stage 1 + Stage 2 + 4 parallel branches for in-memory ONNX export."""

    def __init__(self, denoiser: TwoStageDenoiser, ensemble: ParallelScreeningEnsemble) -> None:
        super().__init__()
        self.stage1 = denoiser.stage1
        self.stage2 = denoiser.stage2
        self.branches = nn.ModuleList([ensemble.models[d] for d in DISEASES])

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        s1: torch.Tensor = self.stage1(x)
        s2, artifact = self.stage2(s1)
        mean = s2.mean(dim=2, keepdim=True)
        std = s2.std(dim=2, keepdim=True, unbiased=False).clamp_min(_EPS)
        s2_norm = (s2 - mean) / std
        probs: list[torch.Tensor] = []
        attns: list[torch.Tensor] = []
        for branch in self.branches:
            lg, at = branch(s2_norm)
            probs.append(torch.sigmoid(lg).reshape(1))
            attns.append(at)
        return s1, s2, artifact, torch.cat(probs, dim=0), torch.cat(attns, dim=0)


class _OnnxFastRunner:
    """In-memory ONNX Runtime session (zero .onnx files written to disk)."""

    def __init__(self, denoiser: TwoStageDenoiser, ensemble: ParallelScreeningEnsemble) -> None:
        import onnxruntime as ort

        cpu_d = TwoStageDenoiser(device="cpu")
        cpu_e = ParallelScreeningEnsemble(device="cpu")
        cpu_d.stage1.load_state_dict(denoiser.stage1.state_dict())
        cpu_d.stage2.load_state_dict(denoiser.stage2.state_dict())
        for d in DISEASES:
            cpu_e.models[d].load_state_dict(ensemble.models[d].state_dict())
        graph = _InMemoryPipelineGraph(cpu_d, cpu_e).eval()
        dummy = torch.zeros(1, 2, 250, dtype=torch.float32)
        with tempfile.TemporaryDirectory() as tmpdir:
            onnx_file = Path(tmpdir) / "pipeline.onnx"
            torch.onnx.export(
                graph,
                (dummy,),
                str(onnx_file),
                input_names=["raw_eog"],
                output_names=["s1_norm", "s2_norm", "artifact_norm", "probs", "attns"],
                opset_version=18,
                dynamo=False,
            )
            self._session = ort.InferenceSession(
                onnx_file.read_bytes(), providers=["CPUExecutionProvider"]
            )
        self._thresholds = dict(ensemble.thresholds)
        self._model_version = ensemble.model_version
        self._branch_model_versions = dict(ensemble.branch_model_versions)
        self._branch_untrained_flags = dict(ensemble.branch_untrained_flags)
        self._is_untrained = ensemble.is_untrained_scaffold
        self._artifact_threshold = denoiser.artifact_threshold

    def run(
        self, raw_2ch: np.ndarray, *, sample_rate_sps: int
    ) -> tuple[DenoisedResult, EnsemblePrediction]:
        arr = np.asarray(raw_2ch, dtype=np.float32)
        mean = arr.mean(axis=1, keepdims=True)
        std = arr.std(axis=1, keepdims=True)
        scale = np.where(std < _EPS, 1.0, std).astype(np.float32)
        normed = ((arr - mean) / scale)[None, :, :]

        t0 = time.perf_counter()
        s1_n, s2_n, art_n, probs, attns = self._session.run(None, {"raw_eog": normed})
        total_ms = (time.perf_counter() - t0) * 1000.0

        s1_np = s1_n[0] * scale + mean
        s2_np = s2_n[0] * scale + mean
        art_np = art_n[0] * scale
        raw_energy = float(np.mean((arr - mean) ** 2)) + _EPS
        s1_diff_energy = float(np.mean((arr - s1_np) ** 2))
        s1_energy = float(np.mean((s1_np - s1_np.mean(axis=1, keepdims=True)) ** 2)) + _EPS
        s2_art_energy = float(np.mean(art_np**2))
        s1_ratio = float(np.clip(s1_diff_energy / raw_energy, 0.0, 2.0))
        art_ratio = float(np.clip(s2_art_energy / s1_energy, 0.0, 2.0))

        denoised = DenoisedResult(
            stage1_out=s1_np.astype(np.float64),
            stage2_out=s2_np.astype(np.float64),
            rectified_out=np.abs(s2_np).astype(np.float64),
            stage1_noise_ratio=round(s1_ratio, 6),
            stage2_artifact_flag=art_ratio > self._artifact_threshold,
            artifact_ratio=round(art_ratio, 6),
        )
        per_branch = total_ms / float(len(DISEASES))
        branches: dict[str, BranchPrediction] = {}
        for idx, disease in enumerate(DISEASES):
            thr = self._thresholds[disease]
            prob = float(probs[idx])
            w_np = np.asarray(attns[idx], dtype=np.float64)
            branches[disease] = BranchPrediction(
                disease=disease,
                model_version=self._branch_model_versions[disease],
                probability=round(prob, 6),
                threshold_initial=thr.initial,
                threshold_high=thr.high,
                threshold_confirm=thr.confirm,
                saliency_weights=[round(float(w), 6) for w in w_np],
                saliency_focus_score=round(compute_saliency_focus_score(w_np), 6),
                latency_ms=round(per_branch, 4),
                device="onnx-rt",
                gate1_status="provisional_alert" if prob >= thr.initial else "routine",
                is_untrained_scaffold=self._branch_untrained_flags[disease],
            )
        ensemble = EnsemblePrediction(
            branches=branches,
            total_latency_ms=round(total_ms, 4),
            device="onnx-rt",
            is_untrained_scaffold=self._is_untrained,
        )
        _ = sample_rate_sps
        return denoised, ensemble


def _sigmoid_scalar(z: float) -> float:
    zc = max(-40.0, min(40.0, float(z)))
    return float(1.0 / (1.0 + np.exp(-zc)))


class _OnnxDirectEnsembleRunner:
    """Loads exported denoiser.onnx + 4 bagged <disease>_ensemble.onnx directly."""

    def __init__(
        self,
        *,
        denoiser_onnx: Path,
        branch_specs: dict[str, dict[str, Any]],
        artifact_threshold: float,
    ) -> None:
        import onnxruntime as ort

        self._denoiser_sess = ort.InferenceSession(
            str(denoiser_onnx), providers=["CPUExecutionProvider"]
        )
        self._branch_sess: dict[str, Any] = {}
        self._branch_meta: dict[str, dict[str, Any]] = {}
        self._artifact_threshold = float(artifact_threshold)
        self.loaded_files: dict[str, str] = {"denoiser": denoiser_onnx.name}

        for disease in DISEASES:
            spec = branch_specs[disease]
            onnx_path = Path(spec["onnx_path"])
            self._branch_sess[disease] = ort.InferenceSession(
                str(onnx_path), providers=["CPUExecutionProvider"]
            )
            self._branch_meta[disease] = spec
            self.loaded_files[disease] = onnx_path.name

    def run(
        self, raw_2ch: np.ndarray, *, sample_rate_sps: int
    ) -> tuple[DenoisedResult, EnsemblePrediction]:
        arr = np.asarray(raw_2ch, dtype=np.float32)
        mean = arr.mean(axis=1, keepdims=True)
        std = arr.std(axis=1, keepdims=True)
        scale = np.where(std < _EPS, 1.0, std).astype(np.float32)
        normed = ((arr - mean) / scale)[None, :, :]

        t0 = time.perf_counter()
        s1_n, s2_n, art_n, s2_ready = self._denoiser_sess.run(None, {"raw_eog_norm": normed})
        s2_ready_f32 = np.asarray(s2_ready, dtype=np.float32)

        s1_np = s1_n[0] * scale + mean
        s2_np = s2_n[0] * scale + mean
        art_np = art_n[0] * scale

        scale_feats: np.ndarray | None = None
        if any(self._branch_meta[d].get("fusion_head") for d in DISEASES):
            scale_feats = extract_epoch_scale_features(arr, sample_rate_sps=sample_rate_sps)

        branches: dict[str, BranchPrediction] = {}
        for disease in DISEASES:
            b_t0 = time.perf_counter()
            mean_lg, mean_attn, fold_lgs = self._branch_sess[disease].run(
                None, {"eog_epoch": s2_ready_f32}
            )
            b_meta = self._branch_meta[disease]
            z = float(np.asarray(mean_lg).reshape(-1)[0])
            fusion = b_meta.get("fusion_head")
            if isinstance(fusion, dict) and scale_feats is not None:
                mu = np.asarray(fusion["feature_means"], dtype=np.float64)
                sd = np.asarray(fusion["feature_stds"], dtype=np.float64)
                fw = np.asarray(fusion["feature_weights"], dtype=np.float64)
                lw = float(fusion["logit_weight"])
                b0 = float(fusion["intercept"])
                z = float(lw * z + np.dot(fw, (scale_feats.astype(np.float64) - mu) / sd) + b0)

            cal = b_meta.get("calibrator") or {}
            c_scale = float(cal.get("scale", 1.0))
            c_bias = float(cal.get("bias", 0.0))
            prob = _sigmoid_scalar(c_scale * z + c_bias)

            fold_arr = np.asarray(fold_lgs, dtype=np.float64).reshape(-1)
            fold_probs = np.array([_sigmoid_scalar(c_scale * float(v) + c_bias) for v in fold_arr])
            fold_std = float(np.std(fold_probs)) if fold_probs.size > 1 else 0.0

            w_np = np.asarray(mean_attn[0], dtype=np.float64)
            thr: DiseaseThresholds = b_meta["thresholds"]
            b_ms = (time.perf_counter() - b_t0) * 1000.0
            branches[disease] = BranchPrediction(
                disease=disease,
                model_version=str(b_meta["model_version"]),
                probability=round(prob, 6),
                threshold_initial=thr.initial,
                threshold_high=thr.high,
                threshold_confirm=thr.confirm,
                saliency_weights=[round(float(w), 6) for w in w_np],
                saliency_focus_score=round(compute_saliency_focus_score(w_np), 6),
                latency_ms=round(b_ms, 4),
                device="onnx-rt",
                gate1_status="provisional_alert" if prob >= thr.initial else "routine",
                is_untrained_scaffold=bool(b_meta["is_untrained_scaffold"]),
                fold_prob_std=round(fold_std, 6),
            )

        total_ms = (time.perf_counter() - t0) * 1000.0
        raw_energy = float(np.mean((arr - mean) ** 2)) + _EPS
        s1_diff_energy = float(np.mean((arr - s1_np) ** 2))
        s1_energy = float(np.mean((s1_np - s1_np.mean(axis=1, keepdims=True)) ** 2)) + _EPS
        s2_art_energy = float(np.mean(art_np**2))
        s1_ratio = float(np.clip(s1_diff_energy / raw_energy, 0.0, 2.0))
        art_ratio = float(np.clip(s2_art_energy / s1_energy, 0.0, 2.0))

        denoised = DenoisedResult(
            stage1_out=s1_np.astype(np.float64),
            stage2_out=s2_np.astype(np.float64),
            rectified_out=np.abs(s2_np).astype(np.float64),
            stage1_noise_ratio=round(s1_ratio, 6),
            stage2_artifact_flag=art_ratio > self._artifact_threshold,
            artifact_ratio=round(art_ratio, 6),
        )
        ensemble = EnsemblePrediction(
            branches=branches,
            total_latency_ms=round(total_ms, 4),
            device="onnx-rt",
            is_untrained_scaffold=any(b.is_untrained_scaffold for b in branches.values()),
        )
        return denoised, ensemble


@dataclass(frozen=True)
class EpochAnalysisBundle:
    """Bundled results from denoising, quality auditing, and 4-branch inference."""

    denoised: DenoisedResult
    quality: SignalQualityReport
    ensemble: EnsemblePrediction
    subsequent_quality: SignalQualityReport | None
    subsequent_ensemble: EnsemblePrediction | None


class MLRuntimeService:
    """Thread-safe lazy holder for production ML models and protocol decoders."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._initialized = False
        self._decoder: ADS1299FrameDecoder | None = None
        self._prefilter: CausalEogPrefilter | None = None
        self._prefilters_by_sps: dict[int, CausalEogPrefilter] = {}
        self._auditor: SignalQualityAuditor | None = None
        self._denoiser: TwoStageDenoiser | None = None
        self._ensemble: ParallelScreeningEnsemble | None = None
        self._verifier: TwoStageVerificationEngine | None = None
        self._chatbot: PlainLanguageChatbot | None = None
        self._onnx_runner: _OnnxFastRunner | _OnnxDirectEnsembleRunner | None = None
        self._loaded_weights_manifest: dict[str, Any] = {}
        self._branch_validation_statuses: dict[str, str] = {d: "untrained_scaffold" for d in DISEASES}
        self._direct_onnx_ready: tuple[Path, dict[str, dict[str, Any]]] | None = None

    def _apply_weights_dir(self, weights_dir: Path) -> None:
        """Load SHA-256-verified checkpoints from ``manifest.json`` when present."""
        assert self._denoiser is not None
        assert self._ensemble is not None
        manifest_path = weights_dir / "manifest.json"
        if not manifest_path.is_file():
            _LOG.warning("MODEL_WEIGHTS_DIR=%s has no manifest.json; staying on scaffolds.", weights_dir)
            return

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        base_dir = weights_dir.resolve()
        loaded_summary: dict[str, Any] = {"weights_dir": str(base_dir), "branches": {}}

        denoiser_meta = manifest.get("denoiser")
        denoiser_onnx_verified: Path | None = None
        if isinstance(denoiser_meta, dict):
            try:
                d_rel = str(denoiser_meta.get("file", ""))
                d_sha = str(denoiser_meta.get("sha256", "")).lower()
                d_status = str(denoiser_meta.get("validation_status", "synthetic_smoke_only"))
                d_path = (base_dir / d_rel).resolve()
                if (
                    d_rel
                    and d_path.parent == base_dir
                    and d_path.is_file()
                    and d_sha
                    and _sha256_file(d_path) == d_sha
                ):
                    ckpt = torch.load(d_path, map_location=self._denoiser.device, weights_only=True)
                    ckpt_sps = int(ckpt.get("sample_rate_sps", DEFAULT_SAMPLE_RATE_SPS))
                    ckpt_status = str(ckpt.get("validation_status", d_status))
                    if ckpt_sps != DEFAULT_SAMPLE_RATE_SPS:
                        _LOG.warning(
                            "Skipping denoiser checkpoint %r: sample_rate_sps=%d != 250.",
                            d_rel,
                            ckpt_sps,
                        )
                    elif (
                        d_status in _VERIFIED_DENOISER_STATUSES
                        and ckpt_status in _VERIFIED_DENOISER_STATUSES
                    ):
                        self._denoiser.load_state_dicts(
                            ckpt["stage1_state_dict"], ckpt["stage2_state_dict"]
                        )
                        loaded_summary["denoiser"] = {
                            "file": d_rel,
                            "validation_status": ckpt_status,
                        }
                        d_onnx_rel = str(denoiser_meta.get("onnx_file", ""))
                        d_onnx_sha = str(denoiser_meta.get("onnx_sha256", "")).lower()
                        if d_onnx_rel and d_onnx_sha:
                            cand_onnx = (base_dir / d_onnx_rel).resolve()
                            if (
                                cand_onnx.parent == base_dir
                                and cand_onnx.is_file()
                                and _sha256_file(cand_onnx) == d_onnx_sha
                            ):
                                denoiser_onnx_verified = cand_onnx
                                loaded_summary["denoiser"]["onnx_file"] = d_onnx_rel
                    else:
                        _LOG.warning(
                            "Skipping denoiser checkpoint %r: unverified status (%s / %s).",
                            d_rel,
                            d_status,
                            ckpt_status,
                        )
                else:
                    _LOG.warning(
                        "Skipping denoiser checkpoint %r: missing or SHA-256 mismatch.", d_rel
                    )
            except Exception as exc:
                _LOG.warning("Skipping denoiser checkpoint due to load error: %s", exc)

        branches_meta = manifest.get("branches")
        direct_onnx_specs: dict[str, dict[str, Any]] = {}
        if isinstance(branches_meta, dict):
            for disease in DISEASES:
                entry = branches_meta.get(disease)
                if not isinstance(entry, dict):
                    continue
                try:
                    b_rel = str(entry.get("file", ""))
                    b_sha = str(entry.get("sha256", "")).lower()
                    b_status = str(entry.get("validation_status", "untrained_scaffold"))
                    b_sps = int(entry.get("sample_rate_sps", 0))
                    b_path = (base_dir / b_rel).resolve()
                    if b_sps != DEFAULT_SAMPLE_RATE_SPS:
                        _LOG.warning(
                            "Skipping %s weights: sample_rate_sps=%d != 250.", disease, b_sps
                        )
                        continue
                    if (
                        not b_rel
                        or b_path.parent != base_dir
                        or not b_path.is_file()
                        or not b_sha
                        or _sha256_file(b_path) != b_sha
                    ):
                        _LOG.warning(
                            "Skipping %s weights: missing file or SHA-256 mismatch.", disease
                        )
                        continue

                    thr_raw = entry.get("thresholds")
                    thr: DiseaseThresholds | None = None
                    if isinstance(thr_raw, dict):
                        t_init = round(max(0.05, min(0.95, float(thr_raw.get("initial", 0.55)))), 4)
                        t_conf = round(
                            max(t_init, min(0.95, float(thr_raw.get("confirm", t_init + 0.1)))), 4
                        )
                        t_high = round(
                            max(t_conf, min(0.99, float(thr_raw.get("high", t_conf + 0.1)))), 4
                        )
                        thr = DiseaseThresholds(initial=t_init, high=t_high, confirm=t_conf)

                    # Phase 2A bagged ensemble direct ONNX path (zero runtime re-export).
                    b_onnx_rel = str(entry.get("onnx_file", ""))
                    b_onnx_sha = str(entry.get("onnx_sha256", "")).lower()
                    if b_onnx_rel and b_onnx_sha and int(entry.get("ensemble_folds", 0)) >= 2:
                        cand_b_onnx = (base_dir / b_onnx_rel).resolve()
                        if (
                            cand_b_onnx.parent == base_dir
                            and cand_b_onnx.is_file()
                            and _sha256_file(cand_b_onnx) == b_onnx_sha
                        ):
                            mark_trained = b_status in _VERIFIED_TRAINING_STATUSES
                            resolved_thr = thr or self._ensemble.thresholds[disease]
                            m_ver = str(entry.get("model_version", f"{disease.lower()}-bagged"))
                            self._ensemble.thresholds[disease] = resolved_thr
                            self._ensemble.branch_model_versions[disease] = m_ver
                            self._ensemble.branch_untrained_flags[disease] = not mark_trained
                            self._ensemble.is_untrained_scaffold = any(
                                self._ensemble.branch_untrained_flags.values()
                            )
                            self._branch_validation_statuses[disease] = (
                                b_status if mark_trained else "untrained_scaffold"
                            )
                            direct_onnx_specs[disease] = {
                                "onnx_path": cand_b_onnx,
                                "model_version": m_ver,
                                "thresholds": resolved_thr,
                                "is_untrained_scaffold": not mark_trained,
                                "calibrator": entry.get("calibrator"),
                                "fusion_head": entry.get("fusion_head"),
                            }
                            loaded_summary["branches"][disease] = {
                                "model_version": m_ver,
                                "validation_status": b_status,
                                "is_untrained_scaffold": not mark_trained,
                                "onnx_file": b_onnx_rel,
                                "ensemble_folds": int(entry.get("ensemble_folds", 1)),
                                "calibrator": (entry.get("calibrator") or {}).get("method", "identity"),
                                "fusion": "hybrid_scale_fusion" if entry.get("fusion_head") else "waveform_only",
                            }
                            continue

                    raw_ckpt = torch.load(
                        b_path, map_location=self._ensemble.device, weights_only=True
                    )
                    if isinstance(raw_ckpt, dict) and "state_dict" in raw_ckpt:
                        if "sample_rate_sps" in raw_ckpt and (
                            int(raw_ckpt["sample_rate_sps"]) != DEFAULT_SAMPLE_RATE_SPS
                        ):
                            _LOG.warning(
                                "Skipping %s weights: checkpoint sample_rate_sps != 250.", disease
                            )
                            continue
                        if "disease" in raw_ckpt and str(raw_ckpt["disease"]) != disease:
                            _LOG.warning(
                                "Skipping %s weights: checkpoint disease mismatch (%s).",
                                disease,
                                raw_ckpt["disease"],
                            )
                            continue
                        ckpt_status = str(raw_ckpt.get("validation_status", b_status))
                        if "validation_status" in raw_ckpt and ckpt_status != b_status:
                            _LOG.warning(
                                "Skipping %s weights: manifest status (%s) != checkpoint (%s).",
                                disease,
                                b_status,
                                ckpt_status,
                            )
                            continue
                        ckpt_untrained = bool(
                            raw_ckpt.get(
                                "is_untrained_scaffold", b_status not in _VERIFIED_TRAINING_STATUSES
                            )
                        )
                        state_dict = raw_ckpt["state_dict"]
                    else:
                        ckpt_untrained = False
                        state_dict = raw_ckpt

                    mark_trained = (
                        b_status in _VERIFIED_TRAINING_STATUSES and not ckpt_untrained
                    )
                    self._ensemble.load_branch_weights(
                        disease,
                        state_dict,
                        thresholds=thr,
                        model_version=str(entry.get("model_version", f"{disease.lower()}-loaded")),
                        mark_trained=mark_trained,
                    )
                    loaded_summary["branches"][disease] = {
                        "model_version": self._ensemble.branch_model_versions[disease],
                        "validation_status": b_status,
                        "is_untrained_scaffold": self._ensemble.branch_untrained_flags[disease],
                    }
                    self._branch_validation_statuses[disease] = (
                        b_status if mark_trained else "untrained_scaffold"
                    )
                except Exception as exc:
                    _LOG.warning("Skipping %s weights due to load error: %s", disease, exc)

        if denoiser_onnx_verified is not None and len(direct_onnx_specs) == len(DISEASES):
            self._direct_onnx_ready = (denoiser_onnx_verified, direct_onnx_specs)
        else:
            self._direct_onnx_ready = None
        self._loaded_weights_manifest = loaded_summary

    def reload(self) -> None:
        """Reset loaded state so next call picks up updated settings/weights."""
        with self._lock:
            self._initialized = False
            self._onnx_runner = None
            self._direct_onnx_ready = None
            self._prefilter = None
            self._prefilters_by_sps = {}
            self._loaded_weights_manifest = {}
            self._branch_validation_statuses = {d: "untrained_scaffold" for d in DISEASES}

    def _get_prefilter(self, sample_rate_sps: int) -> CausalEogPrefilter:
        self._ensure_loaded()
        assert self._prefilter is not None
        if sample_rate_sps == self._prefilter.sample_rate_sps:
            return self._prefilter
        cached = self._prefilters_by_sps.get(sample_rate_sps)
        if cached is None:
            cached = CausalEogPrefilter(
                sample_rate_sps=sample_rate_sps,
                notch_hz=self._prefilter.notch_hz,
                enabled=self._prefilter.enabled,
            )
            self._prefilters_by_sps[sample_rate_sps] = cached
        return cached

    def get_prefilter(self, sample_rate_sps: int) -> CausalEogPrefilter:
        """Public cold-start-safe accessor for the active EOG pre-filter."""
        return self._get_prefilter(sample_rate_sps)

    def _ensure_loaded(self) -> None:
        if self._initialized:
            return
        with self._lock:
            if self._initialized:
                return
            settings = get_settings()
            self._decoder = ADS1299FrameDecoder()
            self._prefilter = CausalEogPrefilter(
                sample_rate_sps=DEFAULT_SAMPLE_RATE_SPS,
                notch_hz=settings.eog_notch_hz,
                enabled=settings.eog_prefilter_enabled,
            )
            self._prefilters_by_sps = {DEFAULT_SAMPLE_RATE_SPS: self._prefilter}
            self._auditor = SignalQualityAuditor()
            self._denoiser = TwoStageDenoiser(device=settings.model_device)
            self._ensemble = ParallelScreeningEnsemble(device=settings.model_device)
            self._branch_validation_statuses = {d: "untrained_scaffold" for d in DISEASES}
            if settings.model_weights_dir:
                try:
                    self._apply_weights_dir(Path(settings.model_weights_dir))
                except Exception as exc:
                    _LOG.warning("Failed loading MODEL_WEIGHTS_DIR=%s: %s", settings.model_weights_dir, exc)
            self._verifier = TwoStageVerificationEngine()
            self._chatbot = PlainLanguageChatbot()
            try:
                if self._direct_onnx_ready is not None:
                    d_onnx, b_specs = self._direct_onnx_ready
                    direct_runner = _OnnxDirectEnsembleRunner(
                        denoiser_onnx=d_onnx,
                        branch_specs=b_specs,
                        artifact_threshold=self._denoiser.artifact_threshold,
                    )
                    self._onnx_runner = direct_runner
                    self._loaded_weights_manifest["onnx_direct_files"] = dict(
                        direct_runner.loaded_files
                    )
                else:
                    self._onnx_runner = _OnnxFastRunner(self._denoiser, self._ensemble)
            except Exception as exc:
                _LOG.warning(
                    "ONNX Runtime fast path unavailable; falling back to PyTorch eager: %s", exc
                )
                self._onnx_runner = None
            self._initialized = True

    @property
    def device(self) -> str:
        self._ensure_loaded()
        assert self._ensemble is not None
        return str(self._ensemble.device)

    @property
    def is_untrained_scaffold(self) -> bool:
        self._ensure_loaded()
        assert self._ensemble is not None
        return bool(self._ensemble.is_untrained_scaffold)

    def preview_epoch(
        self,
        *,
        h_eog_uv: list[float],
        v_eog_uv: list[float],
        sample_rate_sps: int = DEFAULT_SAMPLE_RATE_SPS,
        lead_off_ok: bool = True,
    ) -> tuple[DenoisedResult, SignalQualityReport]:
        """Run causal pre-filter, Two-Stage denoising, and signal quality check only.

        Used during live waveform preview and timed recording so streaming never
        triggers per-epoch disease classification or alert spam.
        """
        self._ensure_loaded()
        assert self._denoiser is not None
        assert self._auditor is not None

        if len(h_eog_uv) != len(v_eog_uv):
            raise ValueError("H-EOG and V-EOG arrays must have identical length.")

        raw_2ch = np.asarray([h_eog_uv, v_eog_uv], dtype=np.float64)
        filtered_2ch = self._get_prefilter(sample_rate_sps).apply(raw_2ch)
        denoised = self._denoiser.denoise(filtered_2ch)
        quality = self._auditor.audit(
            denoised.stage2_out,
            sample_rate_sps=sample_rate_sps,
            lead_off_ok=lead_off_ok,
            stage2_artifact_flag=denoised.stage2_artifact_flag,
        )
        return denoised, quality

    def analyze_epoch(
        self,
        *,
        h_eog_uv: list[float],
        v_eog_uv: list[float],
        sample_rate_sps: int = DEFAULT_SAMPLE_RATE_SPS,
        lead_off_ok: bool = True,
        subsequent_h_eog_uv: list[float] | None = None,
        subsequent_v_eog_uv: list[float] | None = None,
        subsequent_lead_off_ok: bool = True,
        pre_filtered: bool = False,
    ) -> EpochAnalysisBundle:
        """Run Stage 1 -> Stage 2 denoising, quality audit, and 4 parallel branches."""
        self._ensure_loaded()
        assert self._denoiser is not None
        assert self._auditor is not None
        assert self._ensemble is not None

        if len(h_eog_uv) != len(v_eog_uv):
            raise ValueError("H-EOG and V-EOG arrays must have identical length.")

        raw_2ch = np.asarray([h_eog_uv, v_eog_uv], dtype=np.float64)
        # Apply causal 0.5-40 Hz bandpass + 50/60 Hz notch strictly BEFORE TwoStageDenoiser.
        prefilter = self._get_prefilter(sample_rate_sps)
        filtered_2ch = raw_2ch if pre_filtered else prefilter.apply(raw_2ch)
        if self._onnx_runner is not None and filtered_2ch.shape == (2, 250):
            denoised, ensemble = self._onnx_runner.run(filtered_2ch, sample_rate_sps=sample_rate_sps)
        else:
            denoised, s2_ready = self._denoiser.denoise_tensor(filtered_2ch)
            ensemble = (
                self._ensemble.predict_from_tensor(s2_ready, sample_rate_sps=sample_rate_sps)
                if str(self._denoiser.device) == str(self._ensemble.device)
                else self._ensemble.predict(denoised.stage2_out, sample_rate_sps=sample_rate_sps)
            )
        quality = self._auditor.audit(
            denoised.stage2_out,
            sample_rate_sps=sample_rate_sps,
            lead_off_ok=lead_off_ok,
            stage2_artifact_flag=denoised.stage2_artifact_flag,
        )

        subsequent_quality: SignalQualityReport | None = None
        subsequent_ensemble: EnsemblePrediction | None = None
        if subsequent_h_eog_uv is not None and subsequent_v_eog_uv is not None:
            if len(subsequent_h_eog_uv) != len(subsequent_v_eog_uv):
                raise ValueError("Subsequent H-EOG and V-EOG arrays must have identical length.")
            sub_raw = np.asarray([subsequent_h_eog_uv, subsequent_v_eog_uv], dtype=np.float64)
            sub_filtered = prefilter.apply(sub_raw)
            if self._onnx_runner is not None and sub_filtered.shape == (2, 250):
                sub_denoised, subsequent_ensemble = self._onnx_runner.run(
                    sub_filtered, sample_rate_sps=sample_rate_sps
                )
            else:
                sub_denoised, sub_ready = self._denoiser.denoise_tensor(sub_filtered)
                subsequent_ensemble = (
                    self._ensemble.predict_from_tensor(sub_ready, sample_rate_sps=sample_rate_sps)
                    if str(self._denoiser.device) == str(self._ensemble.device)
                    else self._ensemble.predict(
                        sub_denoised.stage2_out, sample_rate_sps=sample_rate_sps
                    )
                )
            subsequent_quality = self._auditor.audit(
                sub_denoised.stage2_out,
                sample_rate_sps=sample_rate_sps,
                lead_off_ok=subsequent_lead_off_ok,
                stage2_artifact_flag=sub_denoised.stage2_artifact_flag,
            )

        return EpochAnalysisBundle(
            denoised=denoised,
            quality=quality,
            ensemble=ensemble,
            subsequent_quality=subsequent_quality,
            subsequent_ensemble=subsequent_ensemble,
        )

    def predict_single_disease(
        self,
        *,
        disease: str,
        h_eog_uv: list[float],
        v_eog_uv: list[float],
        sample_rate_sps: int = DEFAULT_SAMPLE_RATE_SPS,
        lead_off_ok: bool = True,
    ) -> tuple[BranchPrediction, SignalQualityReport]:
        """Denoise, audit, and score a single disease branch for Gate 2 re-inference."""
        self._ensure_loaded()
        assert self._denoiser is not None
        assert self._auditor is not None
        assert self._ensemble is not None

        if len(h_eog_uv) != len(v_eog_uv):
            raise ValueError("H-EOG and V-EOG arrays must have identical length.")
        raw_2ch = np.asarray([h_eog_uv, v_eog_uv], dtype=np.float64)
        filtered_2ch = self._get_prefilter(sample_rate_sps).apply(raw_2ch)
        denoised = self._denoiser.denoise(filtered_2ch)
        quality = self._auditor.audit(
            denoised.stage2_out,
            sample_rate_sps=sample_rate_sps,
            lead_off_ok=lead_off_ok,
            stage2_artifact_flag=denoised.stage2_artifact_flag,
        )
        branch = self._ensemble.predict_disease(
            disease, denoised.stage2_out, sample_rate_sps=sample_rate_sps
        )
        return branch, quality

    def verify_alert(
        self,
        *,
        branch_pred: BranchPrediction,
        initial_quality: SignalQualityReport,
        subsequent_pred: BranchPrediction | None = None,
        subsequent_quality: SignalQualityReport | None = None,
    ) -> VerificationDecision:
        """Delegate Gate 1 / Gate 2 verification strictly to TwoStageVerificationEngine."""
        self._ensure_loaded()
        assert self._verifier is not None
        return self._verifier.evaluate(
            branch_pred,
            initial_quality,
            subsequent_pred=subsequent_pred,
            subsequent_quality=subsequent_quality,
        )

    def explain(
        self,
        decision: VerificationDecision,
        patient_context: str | None = None,
    ) -> ChatbotGuidance:
        """Produce plain-language non-alarmist guidance from a VerificationDecision."""
        self._ensure_loaded()
        assert self._chatbot is not None
        return self._chatbot.explain(decision, patient_context=patient_context)

    def emg_fatigue(
        self,
        raw_emg_uv: list[float],
        sample_rate_sps: int = DEFAULT_SAMPLE_RATE_SPS,
    ) -> EmgFatigueMetrics:
        """Compute auxiliary non-EOG EMG fatigue indicators."""
        arr = np.asarray(raw_emg_uv, dtype=np.float64)
        return compute_emg_fatigue_metrics(arr, sample_rate_sps=sample_rate_sps)

    def decode_frame(
        self,
        *,
        hex_frame: str | None = None,
        base64_frame: str | None = None,
        gain: int = 12,
        sample_rate_sps: int = DEFAULT_SAMPLE_RATE_SPS,
        vref_volts: float = 4.5,
    ) -> DecodedFrame:
        """Validate and decode a 27-byte ADS1299 frame from hex or base64."""
        decoder = ADS1299FrameDecoder(vref=vref_volts)
        if hex_frame:
            return decoder.decode_hex(hex_frame, gain=gain, sample_rate_sps=sample_rate_sps)
        if base64_frame:
            try:
                raw_bytes = base64.b64decode(base64_frame, validate=True)
            except Exception as exc:
                raise ValueError(f"Invalid base64 ADS1299 frame: {exc}") from exc
            return decoder.decode_frame(raw_bytes, gain=gain, sample_rate_sps=sample_rate_sps)
        raise ValueError("Provide either 'hex_frame' or 'base64_frame'.")

    def status_snapshot(self) -> dict[str, Any]:
        """Return runtime status metadata for health endpoint."""
        self._ensure_loaded()
        assert self._ensemble is not None
        assert self._denoiser is not None
        assert self._prefilter is not None
        has_non_clinical = any(
            status != "clinical_hardware_validated"
            for status in self._branch_validation_statuses.values()
        )
        return {
            "ml_device": self.device,
            "is_untrained_scaffold": self.is_untrained_scaffold,
            "has_non_clinical_baseline": has_non_clinical,
            "denoiser_pretrained": bool(self._denoiser.is_pretrained),
            "branch_untrained_flags": dict(self._ensemble.branch_untrained_flags),
            "branch_validation_statuses": dict(self._branch_validation_statuses),
            "branch_model_versions": dict(self._ensemble.branch_model_versions),
            "prefilter_config": self._prefilter.config.to_dict(),
            "loaded_weights": self._loaded_weights_manifest,
        }


ml_service = MLRuntimeService()
