"""Parallel 4-branch binary screening ensemble (PD, AD, MS, ALS).

Runs four isolated ``EEGNetBiLSTMAttention`` models independently using
deterministic scaffold initialization. Every emitted prediction sets
``is_untrained_scaffold=True`` until clinically validated weights are loaded.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import torch

from .ads1299_protocol import DEFAULT_SAMPLE_RATE_SPS
from .classifier import (
    DEFAULT_THRESHOLDS,
    DISEASES,
    DiseaseThresholds,
    EEGNetBiLSTMAttention,
)

_EPS: float = 1e-12


def select_device(preferred: str = "auto") -> torch.device:
    """Resolve preferred PyTorch compute device across CUDA, MPS, and CPU."""
    pref = preferred.lower().strip()
    if pref == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        mps_backend = getattr(torch.backends, "mps", None)
        if mps_backend is not None and mps_backend.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if pref == "cuda":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if pref == "mps":
        mps_backend = getattr(torch.backends, "mps", None)
        if mps_backend is not None and mps_backend.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if pref == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unsupported device preference: {preferred!r}")


def compute_saliency_focus_score(weights: np.ndarray) -> float:
    """Return entropy-based attention concentration score in ``[0, 1]``."""
    arr = np.asarray(weights, dtype=np.float64).reshape(-1)
    if arr.size <= 1:
        return 1.0 if arr.size == 1 else 0.0
    clipped = np.clip(arr, _EPS, 1.0)
    probs = clipped / float(np.sum(clipped))
    entropy = -float(np.sum(probs * np.log(probs)))
    max_entropy = math.log(float(arr.size))
    if max_entropy <= _EPS:
        return 0.0
    return float(np.clip(1.0 - (entropy / max_entropy), 0.0, 1.0))


@dataclass(frozen=True, slots=True)
class BranchPrediction:
    """Output of a single disease-specific binary screening branch."""

    disease: str
    model_version: str
    probability: float
    threshold_initial: float
    threshold_high: float
    threshold_confirm: float
    saliency_weights: list[float]
    saliency_focus_score: float
    latency_ms: float
    device: str
    gate1_status: str
    is_untrained_scaffold: bool = True
    fold_prob_std: float = 0.0


@dataclass(frozen=True, slots=True)
class EnsemblePrediction:
    """Combined parallel predictions across PD, AD, MS, and ALS branches."""

    branches: dict[str, BranchPrediction]
    total_latency_ms: float
    device: str
    is_untrained_scaffold: bool = True


class ParallelScreeningEnsemble:
    """Manages four independent binary EEGNet-BiLSTM-Attention classifiers."""

    def __init__(
        self,
        device: str = "auto",
        thresholds: dict[str, DiseaseThresholds] | None = None,
        seed: int = 2026,
        model_version: str = "scaffold-v0.1",
    ) -> None:
        self.device = select_device(device)
        self.thresholds = dict(DEFAULT_THRESHOLDS if thresholds is None else thresholds)
        self.model_version = model_version
        self.branch_model_versions: dict[str, str] = {
            disease: f"{disease.lower()}-{model_version}" for disease in DISEASES
        }
        self.branch_untrained_flags: dict[str, bool] = {disease: True for disease in DISEASES}
        self.is_untrained_scaffold = True

        self.models: dict[str, EEGNetBiLSTMAttention] = {}
        for idx, disease in enumerate(DISEASES):
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed + idx * 101)
                model = EEGNetBiLSTMAttention(channels=2).to(self.device).eval()
                self.models[disease] = model

        self._cuda_streams: list[torch.cuda.Stream] = []
        if self.device.type == "cuda":
            self._cuda_streams = [
                torch.cuda.Stream(device=self.device)  # type: ignore[no-untyped-call]
                for _ in DISEASES
            ]

    def load_branch_weights(
        self,
        disease: str,
        state_dict: dict[str, torch.Tensor],
        *,
        thresholds: DiseaseThresholds | None = None,
        model_version: str | None = None,
        mark_trained: bool = False,
    ) -> None:
        """Load weights for one isolated branch and update scaffold status honestly."""
        if disease not in self.models:
            raise ValueError(f"Unknown disease branch {disease!r}; expected one of {DISEASES}")
        self.models[disease].load_state_dict(state_dict, strict=True)
        self.models[disease].to(self.device).eval()
        if thresholds is not None:
            self.thresholds[disease] = thresholds
        if model_version is not None:
            self.branch_model_versions[disease] = model_version
        self.branch_untrained_flags[disease] = not mark_trained
        # Ensemble remains flagged untrained if any branch lacks verified real-data weights.
        self.is_untrained_scaffold = any(self.branch_untrained_flags.values())

    def _prepare_tensor(self, conditioned_2ch: np.ndarray) -> torch.Tensor:
        arr = np.asarray(conditioned_2ch, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] != 2:
            raise ValueError(f"Expected conditioned signal shape (2, N), got {arr.shape}")
        if arr.shape[1] < 64:
            raise ValueError(f"Conditioned signal length must be >= 64, got {arr.shape[1]}")
        if not np.all(np.isfinite(arr)):
            raise ValueError("Conditioned signal contains NaN or Inf values")

        mean = arr.mean(axis=1, keepdims=True)
        std = arr.std(axis=1, keepdims=True)
        scale = np.where(std < _EPS, 1.0, std).astype(np.float32)
        normed = (arr - mean) / scale
        return torch.from_numpy(normed).unsqueeze(0).to(self.device)

    def _infer_tensor(
        self,
        disease: str,
        x_tensor: torch.Tensor,
        sample_rate_sps: int,
    ) -> BranchPrediction:
        if disease not in self.models:
            raise ValueError(f"Unknown disease branch {disease!r}; expected one of {DISEASES}")
        if sample_rate_sps <= 0:
            raise ValueError(f"sample_rate_sps must be positive, got {sample_rate_sps}")

        thr = self.thresholds[disease]
        model = self.models[disease]

        t0 = time.perf_counter()
        with torch.inference_mode():
            logits, attn_weights = model(x_tensor)
            prob = float(torch.sigmoid(logits).squeeze().item())
            weights_np = attn_weights.squeeze(0).detach().cpu().numpy()
        latency_ms = (time.perf_counter() - t0) * 1000.0

        focus_score = compute_saliency_focus_score(weights_np)
        gate1_status = "provisional_alert" if prob >= thr.initial else "routine"

        return BranchPrediction(
            disease=disease,
            model_version=self.branch_model_versions[disease],
            probability=round(prob, 6),
            threshold_initial=thr.initial,
            threshold_high=thr.high,
            threshold_confirm=thr.confirm,
            saliency_weights=[round(float(w), 6) for w in weights_np],
            saliency_focus_score=round(focus_score, 6),
            latency_ms=round(latency_ms, 4),
            device=str(self.device),
            gate1_status=gate1_status,
            is_untrained_scaffold=self.branch_untrained_flags[disease],
        )

    def predict_disease(
        self,
        disease: str,
        conditioned_2ch: np.ndarray,
        sample_rate_sps: int = DEFAULT_SAMPLE_RATE_SPS,
    ) -> BranchPrediction:
        """Run inference for one specified pathology branch."""
        x_tensor = self._prepare_tensor(conditioned_2ch)
        return self._infer_tensor(disease, x_tensor, sample_rate_sps=sample_rate_sps)

    def predict_from_tensor(
        self,
        x_tensor: torch.Tensor,
        sample_rate_sps: int = DEFAULT_SAMPLE_RATE_SPS,
    ) -> EnsemblePrediction:
        """Run all 4 branches from an on-device ``(1, 2, N)`` tensor with 1 host sync."""
        if sample_rate_sps <= 0:
            raise ValueError(f"sample_rate_sps must be positive, got {sample_rate_sps}")

        t_start = time.perf_counter()
        raw_logits: list[torch.Tensor] = []
        raw_attns: list[torch.Tensor] = []

        with torch.inference_mode():
            if self.device.type == "cuda" and self._cuda_streams:
                curr = torch.cuda.current_stream(device=self.device)
                for idx, disease in enumerate(DISEASES):
                    stream = self._cuda_streams[idx]
                    stream.wait_stream(curr)
                    with torch.cuda.stream(stream):
                        logits, attn_w = self.models[disease](x_tensor)
                        raw_logits.append(torch.sigmoid(logits).reshape(1))
                        raw_attns.append(attn_w)
                for stream in self._cuda_streams:
                    curr.wait_stream(stream)
            else:
                for disease in DISEASES:
                    logits, attn_w = self.models[disease](x_tensor)
                    raw_logits.append(torch.sigmoid(logits).reshape(1))
                    raw_attns.append(attn_w)

            # Single GPU -> CPU copy for all 4 branch probabilities and saliency maps.
            probs_cpu = torch.cat(raw_logits, dim=0).cpu().numpy()
            attns_cpu = torch.cat(raw_attns, dim=0).cpu().numpy()

        total_latency_ms = (time.perf_counter() - t_start) * 1000.0
        per_branch_ms = total_latency_ms / float(len(DISEASES))

        branches: dict[str, BranchPrediction] = {}
        for idx, disease in enumerate(DISEASES):
            thr = self.thresholds[disease]
            prob = float(probs_cpu[idx])
            weights_np = attns_cpu[idx]
            focus_score = compute_saliency_focus_score(weights_np)
            gate1_status = "provisional_alert" if prob >= thr.initial else "routine"
            branches[disease] = BranchPrediction(
                disease=disease,
                model_version=self.branch_model_versions[disease],
                probability=round(prob, 6),
                threshold_initial=thr.initial,
                threshold_high=thr.high,
                threshold_confirm=thr.confirm,
                saliency_weights=[round(float(w), 6) for w in weights_np],
                saliency_focus_score=round(focus_score, 6),
                latency_ms=round(per_branch_ms, 4),
                device=str(self.device),
                gate1_status=gate1_status,
                is_untrained_scaffold=self.branch_untrained_flags[disease],
            )

        return EnsemblePrediction(
            branches=branches,
            total_latency_ms=round(total_latency_ms, 4),
            device=str(self.device),
            is_untrained_scaffold=self.is_untrained_scaffold,
        )

    def predict(
        self,
        conditioned_2ch: np.ndarray,
        sample_rate_sps: int = DEFAULT_SAMPLE_RATE_SPS,
    ) -> EnsemblePrediction:
        """Run all four independent disease branches on a conditioned 2-channel epoch."""
        x_tensor = self._prepare_tensor(conditioned_2ch)
        return self.predict_from_tensor(x_tensor, sample_rate_sps=sample_rate_sps)
