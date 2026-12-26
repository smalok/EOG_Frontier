"""Standalone ONNX export and numerical parity check for classifier branches."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

from .pretrain_denoising import sha256_file

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_ROOT = REPO_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    try:
        import app.ml  # noqa: F401
    except ImportError:
        sys.path.insert(0, str(BACKEND_ROOT))

from app.ml.classifier import EEGNetBiLSTMAttention  # noqa: E402


def export_branch_onnx(
    state_dict: dict[str, torch.Tensor],
    out_path: Path,
    *,
    epoch_len: int = 250,
    seed: int = 42,
    atol: float = 1e-4,
) -> tuple[str, float]:
    """Export one ``EEGNetBiLSTMAttention`` branch to ONNX and verify ORT parity.

    Returns ``(sha256_hex, max_abs_diff)``.
    """
    import onnxruntime as ort

    out_path.parent.mkdir(parents=True, exist_ok=True)
    model = EEGNetBiLSTMAttention(channels=2).cpu().eval()
    model.load_state_dict(state_dict, strict=True)

    rng = np.random.default_rng(seed)
    sample_np = rng.normal(0.0, 1.0, size=(1, 2, epoch_len)).astype(np.float32)
    sample_t = torch.from_numpy(sample_np)

    with torch.inference_mode():
        pt_logits, pt_attn = model(sample_t)
        pt_logits_np = pt_logits.cpu().numpy()
        pt_attn_np = pt_attn.cpu().numpy()

    torch.onnx.export(
        model,
        (sample_t,),
        str(out_path),
        input_names=["eog_epoch"],
        output_names=["logits", "attention_weights"],
        opset_version=18,
        dynamo=False,
    )

    session = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    ort_logits, ort_attn = session.run(None, {"eog_epoch": sample_np})
    max_diff = float(
        max(
            np.max(np.abs(pt_logits_np - ort_logits)),
            np.max(np.abs(pt_attn_np - ort_attn)),
        )
    )
    if not np.isfinite(max_diff) or max_diff > atol:
        raise RuntimeError(
            f"ONNX parity check failed for {out_path}: max_abs_diff={max_diff:.3e} > atol={atol:.3e}"
        )
    return sha256_file(out_path), round(max_diff, 9)
