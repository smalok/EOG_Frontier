"""Repeatable GPU latency benchmark: TwoStageDenoiser + 4-branch EEGNet-BiLSTM-Attention.

Compares:
  1. Legacy sequential CPU-roundtrip eager path
  2. Optimized fused CUDA-stream single-sync path (active in production)
  3. torch.compile (if Inductor/Triton available on host OS)
  4. ONNX Runtime (exported to a temporary file deleted immediately after run)
"""

from __future__ import annotations

import statistics
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from app.ml.classifier import DISEASES
from app.ml.ensemble import ParallelScreeningEnsemble
from app.ml.stage2_wavelet_nn import TwoStageDenoiser


class _FullPipelineGraph(nn.Module):
    def __init__(self, denoiser: TwoStageDenoiser, ensemble: ParallelScreeningEnsemble) -> None:
        super().__init__()
        self.stage1 = denoiser.stage1
        self.stage2 = denoiser.stage2
        self.branches = nn.ModuleList([ensemble.models[d] for d in DISEASES])

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s1 = self.stage1(x)
        s2, _ = self.stage2(s1)
        mean = s2.mean(dim=2, keepdim=True)
        std = s2.std(dim=2, keepdim=True, unbiased=False).clamp_min(1e-8)
        s2_norm = (s2 - mean) / std
        logits = []
        attns = []
        for branch in self.branches:
            lg, at = branch(s2_norm)
            logits.append(torch.sigmoid(lg).reshape(1))
            attns.append(at)
        return s2, torch.cat(logits, dim=0), torch.cat(attns, dim=0)


def _time_fn(fn, *, warmup: int = 10, iters: int = 50, sync_cuda: bool = True) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    if sync_cuda and torch.cuda.is_available():
        torch.cuda.synchronize()
    times_ms: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        if sync_cuda and torch.cuda.is_available():
            torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    return {
        "mean_ms": statistics.mean(times_ms),
        "p50_ms": statistics.median(times_ms),
        "p95_ms": sorted(times_ms)[int(len(times_ms) * 0.95) - 1],
        "min_ms": min(times_ms),
    }


def main() -> None:
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"HARDWARE: {device_name} | torch={torch.__version__}")
    x_np = np.random.randn(2, 250).astype(np.float32)

    denoiser = TwoStageDenoiser(device="cuda")
    ensemble = ParallelScreeningEnsemble(device="cuda")

    # 1. Legacy-style sequential roundtrip (separate denoise + 4 per-branch syncs)
    def run_legacy() -> None:
        res = denoiser.denoise(x_np)
        t_in = ensemble._prepare_tensor(res.stage2_out)
        for d in DISEASES:
            ensemble._infer_tensor(d, t_in, 250)

    legacy = _time_fn(run_legacy)
    print(f"[1] Legacy sequential roundtrip: mean={legacy['mean_ms']:.2f}ms p50={legacy['p50_ms']:.2f}ms p95={legacy['p95_ms']:.2f}ms")

    # 2. Fused CUDA-stream zero-roundtrip path (active in ml_service.analyze_epoch)
    def run_fused() -> None:
        _, s2_ready = denoiser.denoise_tensor(x_np)
        ensemble.predict_from_tensor(s2_ready, 250)

    fused = _time_fn(run_fused)
    print(f"[2] Fused CUDA-stream 1-sync:    mean={fused['mean_ms']:.2f}ms p50={fused['p50_ms']:.2f}ms p95={fused['p95_ms']:.2f}ms")

    # 3. Single fused nn.Module eager + CUDA
    graph = _FullPipelineGraph(denoiser, ensemble).to("cuda").eval()
    x_t = torch.from_numpy(x_np).unsqueeze(0).to("cuda")

    def run_graph() -> None:
        with torch.inference_mode():
            s2, lg, at = graph(x_t)
            _ = lg.cpu().numpy()
            _ = at.cpu().numpy()

    g_stats = _time_fn(run_graph)
    print(f"[3] Single-module CUDA eager:    mean={g_stats['mean_ms']:.2f}ms p50={g_stats['p50_ms']:.2f}ms p95={g_stats['p95_ms']:.2f}ms")

    # 4. torch.compile (may skip cleanly on Windows without Triton)
    try:
        compiled = torch.compile(graph, mode="reduce-overhead")
        def run_compiled() -> None:
            with torch.inference_mode():
                _, lg, at = compiled(x_t)
                _ = lg.cpu().numpy()
        c_stats = _time_fn(run_compiled, warmup=5, iters=30)
        print(f"[4] torch.compile (inductor):    mean={c_stats['mean_ms']:.2f}ms p50={c_stats['p50_ms']:.2f}ms p95={c_stats['p95_ms']:.2f}ms")
    except Exception as exc:
        print(f"[4] torch.compile skipped on host: {type(exc).__name__}: {str(exc)[:120]}")

    # 5. ONNX Runtime (temp directory; deleted immediately)
    try:
        import onnxruntime as ort

        cpu_denoiser = TwoStageDenoiser(device="cpu")
        cpu_ensemble = ParallelScreeningEnsemble(device="cpu")
        cpu_graph = _FullPipelineGraph(cpu_denoiser, cpu_ensemble).eval()
        with tempfile.TemporaryDirectory() as tmpdir:
            onnx_path = Path(tmpdir) / "eog_pipeline.onnx"
            dummy = torch.randn(1, 2, 250, dtype=torch.float32)
            torch.onnx.export(
                cpu_graph,
                (dummy,),
                str(onnx_path),
                input_names=["raw_eog"],
                output_names=["s2_out", "probs", "attn"],
                opset_version=18,
                dynamo=False,
            )
            sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
            feed = {"raw_eog": x_np[None, :, :]}
            ort_stats = _time_fn(lambda: sess.run(None, feed), sync_cuda=False)
            print(
                f"[5] ONNX Runtime (CPU EP):       mean={ort_stats['mean_ms']:.2f}ms "
                f"p50={ort_stats['p50_ms']:.2f}ms p95={ort_stats['p95_ms']:.2f}ms "
                f"(providers={ort.get_available_providers()})"
            )
    except Exception as exc:
        print(f"[5] ONNX Runtime bench skipped: {type(exc).__name__}: {str(exc)[:140]}")

    speedup = legacy["mean_ms"] / fused["mean_ms"] if fused["mean_ms"] > 0 else 0.0
    print(f"FUSED_SPEEDUP={speedup:.2f}x | TARGET_<50MS_PASS={fused['p95_ms'] < 50.0}")


if __name__ == "__main__":
    main()
