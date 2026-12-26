"""Clean vector PDF clinical summary report generator using matplotlib PdfPages."""

from __future__ import annotations

import io
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")

from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

_DISEASE_FULL_NAMES: dict[str, str] = {
    "PD": "Parkinson's disease (PD)",
    "AD": "Alzheimer's disease (AD)",
    "MS": "Multiple sclerosis (MS)",
    "ALS": "ALS (ALS)",
}


def _provenance_short(status: str) -> str:
    if status == "clinical_hardware_validated":
        return "Hardware validated"
    if status == "public_proxy_cv_trained":
        return "Public proxy CV"
    if status == "synthetic_biomarker_baseline":
        return "Synthetic baseline"
    if status == "experimental_low_sample":
        return "Low sample (n=6)"
    return "Untrained scaffold"


def _downsample_minmax(values: list[float], max_points: int = 1600) -> tuple[np.ndarray, np.ndarray]:
    """Preserve sharp spikes/saccades cleanly while capping PDF vector complexity."""
    arr = np.asarray(values, dtype=np.float64)
    n = arr.size
    if n <= max_points or n < 4:
        return np.arange(n, dtype=np.float64), arr
    buckets = max(1, max_points // 2)
    edges = np.linspace(0, n, buckets + 1, dtype=int)
    xs: list[float] = []
    ys: list[float] = []
    for i in range(buckets):
        lo = int(edges[i])
        hi = int(edges[i + 1])
        if hi <= lo:
            continue
        seg = arr[lo:hi]
        i_min = lo + int(np.argmin(seg))
        i_max = lo + int(np.argmax(seg))
        if i_min <= i_max:
            xs.extend([float(i_min), float(i_max)])
            ys.extend([float(arr[i_min]), float(arr[i_max])])
        else:
            xs.extend([float(i_max), float(i_min)])
            ys.extend([float(arr[i_max]), float(arr[i_min])])
    return np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)


def _wrap_text(text: str, max_chars: int = 108) -> str:
    words = text.split()
    lines: list[str] = []
    cur: list[str] = []
    length = 0
    for word in words:
        if cur and length + len(word) + 1 > max_chars:
            lines.append(" ".join(cur))
            cur = [word]
            length = len(word)
        else:
            cur.append(word)
            length += len(word) + (1 if cur else 0)
    if cur:
        lines.append(" ".join(cur))
    return "\n".join(lines)


def generate_session_report_pdf(
    *,
    report: dict[str, Any],
    patient_code: str,
    patient_name: str,
    h_eog_denoised: list[float],
    v_eog_denoised: list[float],
) -> bytes:
    """Render a clean, printable A4 PDF report for a single analyzed EOG session."""
    buf = io.BytesIO()
    sps = int(report.get("sample_rate_sps", 250))
    duration_s = float(report.get("duration_seconds", 0.0))
    mode_label = (
        "Mode 1 · 2x MOPP USB"
        if report.get("operating_mode") == "mode_1_usb_isolated"
        else "Mode 2 · 5V Battery Wi-Fi"
    )
    filters = report.get("filter_config") or {}
    bp = filters.get("bandpass_hz", [0.5, 40.0])
    notch = filters.get("notch_hz")
    filter_desc = f"{bp[0]}-{bp[1]} Hz causal bandpass" + (f" + {notch} Hz notch" if notch else "")

    with PdfPages(buf) as pdf:
        fig = Figure(figsize=(8.27, 11.69), dpi=150, facecolor="#ffffff")
        # Full-page coordinate axis for crisp vector typography and layout.
        ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

        # Accent header bar
        ax.add_patch(FancyBboxPatch((0.05, 0.905), 0.90, 0.058, boxstyle="round,pad=0.004,rounding_size=0.008", facecolor="#0f172a", edgecolor="none"))
        ax.text(0.072, 0.942, "EOG Frontier", color="#14b8a6", fontsize=11.5, fontweight="bold", va="center", ha="left")
        ax.text(0.928, 0.942, "Full-Session Clinical Summary Report", color="#f8fafc", fontsize=12.0, fontweight="bold", va="center", ha="right")
        ax.text(
            0.072,
            0.918,
            f"Report ID: {str(report.get('id', ''))[:8]}   |   Session: {str(report.get('session_id', ''))}   |   Generated: {str(report.get('updated_at', ''))[:19].replace('T', ' ')} UTC",
            color="#cbd5e1",
            fontsize=7.2,
            va="center",
        )

        # IEC 60601-1 non-diagnostic prototype banner
        ax.add_patch(FancyBboxPatch((0.05, 0.850), 0.90, 0.044, boxstyle="round,pad=0.002,rounding_size=0.005", facecolor="#fef3c7", edgecolor="#d97706", linewidth=0.7))
        notice_text = _wrap_text(
            "NON-DIAGNOSTIC PROTOTYPE NOTICE: TI ADS1299EEGFE-PDK + MMB0 evaluation kit output — not IEC 60601-1 certified for direct clinical diagnosis. Screening results require qualified clinician review.",
            max_chars=112,
        )
        ax.text(
            0.068,
            0.872,
            notice_text,
            color="#92400e",
            fontsize=6.9,
            va="center",
            linespacing=1.4,
        )

        # Patient & Session metadata card
        ax.add_patch(FancyBboxPatch((0.05, 0.742), 0.90, 0.10, boxstyle="round,pad=0.002,rounding_size=0.006", facecolor="#f8fafc", edgecolor="#cbd5e1", linewidth=0.7))
        ax.text(0.068, 0.822, "Patient & Acquisition Metadata", color="#0f172a", fontsize=9.2, fontweight="bold", va="center")
        meta_left = [
            f"Patient: {patient_name} ({patient_code})",
            f"Operating mode: {mode_label}",
            f"Sampling lock: {sps} SPS (CONFIG1=0x96 · G=12x)",
            f"Pre-filter: {filter_desc}",
        ]
        meta_right = [
            f"Duration: {duration_s:.1f} s ({report.get('validity_status', 'pending')})",
            f"Epochs: {report.get('valid_epoch_count', 0)} / {report.get('epoch_count', 0)} valid ({float(report.get('valid_epoch_pct', 0.0)):.1f}%)",
            f"Mean SNR: {float(report.get('mean_snr_db', 0.0)):.2f} dB",
            f"Drift (mean / max): {float(report.get('mean_baseline_drift_uv', 0.0)):.1f} / {float(report.get('max_baseline_drift_uv', 0.0)):.1f} uV",
        ]
        for idx, line in enumerate(meta_left):
            ax.text(0.068, 0.798 - idx * 0.017, line, color="#334155", fontsize=7.6, va="center")
        for idx, line in enumerate(meta_right):
            ax.text(0.515, 0.798 - idx * 0.017, line, color="#334155", fontsize=7.6, va="center")

        # Waveform summary label
        ax.text(0.05, 0.718, "Full-Window Denoised 2-Channel EOG Trace (H-EOG & V-EOG)", color="#0f172a", fontsize=9.2, fontweight="bold", va="center")

        # Embedded real waveform plot
        plot_ax1 = fig.add_axes((0.095, 0.605, 0.85, 0.095), facecolor="#f8fafc")
        plot_ax2 = fig.add_axes((0.095, 0.502, 0.85, 0.095), facecolor="#f8fafc", sharex=plot_ax1)
        if h_eog_denoised and v_eog_denoised:
            xh, yh = _downsample_minmax(h_eog_denoised, 1400)
            xv, yv = _downsample_minmax(v_eog_denoised, 1400)
            plot_ax1.plot(xh / float(sps), yh, color="#0d9488", linewidth=0.7)
            plot_ax2.plot(xv / float(sps), yv, color="#1e293b", linewidth=0.7)
            total_s = max(0.01, len(h_eog_denoised) / float(sps))
            plot_ax2.set_xlim(0, total_s)
        else:
            plot_ax1.text(0.5, 0.5, "No denoised waveform samples available", ha="center", va="center", fontsize=7.5, color="#64748b", transform=plot_ax1.transAxes)
            plot_ax2.text(0.5, 0.5, "No denoised waveform samples available", ha="center", va="center", fontsize=7.5, color="#64748b", transform=plot_ax2.transAxes)

        for p_ax, label in ((plot_ax1, "CH1 H-EOG (uV)"), (plot_ax2, "CH2 V-EOG (uV)")):
            p_ax.set_ylabel(label, fontsize=6.6, color="#334155")
            p_ax.tick_params(axis="both", labelsize=6.2, colors="#475569")
            p_ax.grid(True, linestyle="-", linewidth=0.35, color="#cbd5e1")
            for spine in p_ax.spines.values():
                spine.set_color("#cbd5e1")
                spine.set_linewidth(0.6)
        plot_ax1.tick_params(axis="x", labelbottom=False)
        plot_ax2.set_xlabel("Time (seconds)", fontsize=6.8, color="#334155")

        # 4-Branch Screening Results Table
        ax.text(0.05, 0.456, "Parallel 4-Branch Screening Summary (Full-Session Aggregation)", color="#0f172a", fontsize=9.2, fontweight="bold", va="center")
        table_top = 0.434
        row_h = 0.024
        cols_x = [0.055, 0.255, 0.355, 0.450, 0.555, 0.640, 0.775]
        headers = ["Disease", "Prob.", "Conf.", "Epoch Range", "Thr.", "Gate 2 Status", "Model Provenance"]
        ax.add_patch(FancyBboxPatch((0.05, table_top - row_h), 0.90, row_h, boxstyle="square,pad=0", facecolor="#e2e8f0", edgecolor="#cbd5e1", linewidth=0.6))
        for cx, hd in zip(cols_x, headers, strict=True):
            ax.text(cx, table_top - row_h / 2, hd, color="#0f172a", fontsize=7.2, fontweight="bold", va="center")

        branches = report.get("branch_results") or {}
        for r_idx, code in enumerate(["PD", "AD", "MS", "ALS"]):
            b = branches.get(code) or {}
            y_bot = table_top - (r_idx + 2) * row_h
            bg = "#ffffff" if r_idx % 2 == 0 else "#f8fafc"
            ax.add_patch(FancyBboxPatch((0.05, y_bot), 0.90, row_h, boxstyle="square,pad=0", facecolor=bg, edgecolor="#e2e8f0", linewidth=0.5))
            raw_prob = b.get("probability")
            abstained = bool(b.get("abstained", False)) or raw_prob is None
            conf = float(b.get("confidence_score", 0.0)) * 100.0
            agree = b.get("epoch_agreement_pct")
            raw_pmin = b.get("epoch_min")
            raw_pmax = b.get("epoch_max")
            thr = float(b.get("threshold_initial", 0.5)) * 100.0
            gate2 = str(b.get("gate2_status", "routine")).replace("_", " ")
            if abstained or raw_prob is None:
                prob_str = "Inconc."
                range_str = "abstained"
                gate2 = "suppressed"
            else:
                prob_str = f"{float(raw_prob) * 100.0:.1f}%"
                range_str = (
                    f"{float(raw_pmin) * 100.0:.0f}-{float(raw_pmax) * 100.0:.0f}% ({float(agree):.0f}%)"
                    if raw_pmin is not None and raw_pmax is not None and agree is not None
                    else f"{float(raw_pmin or 0.0) * 100.0:.1f}-{float(raw_pmax or 0.0) * 100.0:.1f}%"
                )
            prov = _provenance_short(str(b.get("validation_status", "untrained_scaffold")))
            vals = [
                _DISEASE_FULL_NAMES.get(code, code),
                prob_str,
                f"{conf:.0f}%",
                range_str,
                f"{thr:.0f}%",
                gate2,
                prov,
            ]
            for cx, val in zip(cols_x, vals, strict=True):
                ax.text(cx, y_bot + row_h / 2, val, color="#1e293b", fontsize=7.1, va="center")

        # Extracted EOG Features Table
        ax.text(0.05, 0.296, "Extracted Full-Window EOG Features", color="#0f172a", fontsize=9.2, fontweight="bold", va="center")
        feat = report.get("features") or {}
        feat_pairs = [
            ("H-EOG Peak-to-Peak", f"{float(feat.get('h_eog_pp_uv', 0.0)):.2f} uV"),
            ("V-EOG Peak-to-Peak", f"{float(feat.get('v_eog_pp_uv', 0.0)):.2f} uV"),
            ("H-EOG RMS", f"{float(feat.get('h_eog_rms_uv', 0.0)):.2f} uV"),
            ("V-EOG RMS", f"{float(feat.get('v_eog_rms_uv', 0.0)):.2f} uV"),
            ("Blink Count", f"{int(feat.get('blink_count', 0))}"),
            ("Blink Rate", f"{float(feat.get('blink_rate_per_min', 0.0)):.2f} /min"),
            ("Saccade Count", f"{int(feat.get('saccade_count', 0))}"),
            ("Mean Saccade Peak Vel.", f"{float(feat.get('saccade_mean_peak_velocity_uv_s', 0.0)):.1f} uV/s"),
            ("Mean Saccade Amplitude", f"{float(feat.get('saccade_mean_amplitude_uv', 0.0)):.2f} uV"),
            ("Total Samples", f"{int(feat.get('total_samples', 0)):,}"),
        ]
        ft_top = 0.278
        ft_h = 0.022
        for idx in range(5):
            y_bot = ft_top - (idx + 1) * ft_h
            bg = "#f8fafc" if idx % 2 == 0 else "#ffffff"
            ax.add_patch(FancyBboxPatch((0.05, y_bot), 0.90, ft_h, boxstyle="square,pad=0", facecolor=bg, edgecolor="#e2e8f0", linewidth=0.5))
            lk, lv = feat_pairs[idx]
            rk, rv = feat_pairs[idx + 5]
            ax.text(0.064, y_bot + ft_h / 2, lk, color="#475569", fontsize=7.2, va="center")
            ax.text(0.320, y_bot + ft_h / 2, lv, color="#0f172a", fontsize=7.2, fontweight="bold", va="center")
            ax.text(0.515, y_bot + ft_h / 2, rk, color="#475569", fontsize=7.2, va="center")
            ax.text(0.790, y_bot + ft_h / 2, rv, color="#0f172a", fontsize=7.2, fontweight="bold", va="center")

        # Clinical summary & review notes
        ax.text(0.05, 0.146, "Clinical Summary & Review Status", color="#0f172a", fontsize=9.2, fontweight="bold", va="center")
        ax.add_patch(FancyBboxPatch((0.05, 0.062), 0.90, 0.072, boxstyle="round,pad=0.002,rounding_size=0.005", facecolor="#f8fafc", edgecolor="#cbd5e1", linewidth=0.6))
        summary = _wrap_text(str(report.get("summary_text", "")), 116)
        ax.text(0.065, 0.123, summary, color="#334155", fontsize=7.0, va="top", linespacing=1.35)
        review_line = (
            f"Clinician outcome: {report.get('clinician_outcome') or 'unreviewed'}"
            f"   |   Reviewed by: {report.get('reviewed_by') or '—'}"
        )
        notes = str(report.get("clinician_notes") or "").strip()
        if notes:
            review_line += f"   |   Notes: {notes[:110]}"
        ax.text(0.065, 0.071, review_line, color="#0f172a", fontsize=6.9, fontweight="bold", va="center")

        # Footer
        ax.text(
            0.05,
            0.032,
            "EOG Frontier Prototype  ·  2-ch differential EOG (CH1 H-EOG, CH2 V-EOG, CH3-CH8 0x81)  ·  Local SQLite JSON storage",
            color="#64748b",
            fontsize=6.2,
            va="center",
            ha="left",
        )
        ax.text(0.95, 0.032, "Page 1 of 1", color="#64748b", fontsize=6.2, va="center", ha="right")

        pdf.savefig(fig)

    buf.seek(0)
    return buf.getvalue()
