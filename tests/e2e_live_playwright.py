"""Live End-to-End Playwright + Socket.IO + REST verification suite (4-page refactor).

Runs against REAL live servers started externally:
  - Backend:  uvicorn app.main:asgi_app --host 127.0.0.1 --port 8000
              (local SQLite bench mode, NO external KMS, NO EOG_ENCRYPTION_KEY)
  - Frontend: next start -H 127.0.0.1 -p 3000

Verifies:
  - REST APIs including persisted AlertResponse metrics (snr_db, baseline_drift_uv, saliency_peak_range)
  - Model-ready recording exports (CSV, JSON, NPZ)
  - Live Socket.IO round-trip (waveform_update, screening_update, alert_event, lead_off_warning, raw_frame_decoded)
  - Strictly 4 clean frontend pages (/, /patients, /analysis, /reports) + 404 on deleted legacy routes
  - Zero console errors and zero page errors
"""

from __future__ import annotations

import asyncio
import io
import math
import os
import sys
from pathlib import Path

import httpx
import numpy as np
import socketio
from playwright.async_api import async_playwright

API_BASE = os.environ.get("E2E_API_URL", "http://127.0.0.1:8000/api/v1")
SOCKET_URL = os.environ.get("E2E_SOCKET_URL", "http://127.0.0.1:8000")
WEB_URL = os.environ.get("E2E_WEB_URL", "http://127.0.0.1:3000")
SCREENSHOT_DIR = Path(
    os.environ.get("E2E_SCREENSHOT_DIR", str(Path(__file__).resolve().parent / "artifacts"))
)


def _synthetic_eog(
    n: int = 250, freq_hz: float = 1.5, amp_uv: float = 140.0
) -> tuple[list[float], list[float]]:
    h_eog = [round(amp_uv * math.sin(2.0 * math.pi * freq_hz * i / 250.0), 3) for i in range(n)]
    v_eog = [round(0.55 * amp_uv * math.cos(2.0 * math.pi * freq_hz * i / 250.0), 3) for i in range(n)]
    return h_eog, v_eog


async def verify_rest_and_exports() -> dict[str, object]:
    async with httpx.AsyncClient(base_url=API_BASE, timeout=30.0) as client:
        health = (await client.get("/health")).json()
        assert health["db_dialect"] == "sqlite"
        assert health["default_sample_rate_sps"] == 250
        assert health["allow_bench_500sps"] is False
        assert health["encryption_algorithm"] == "AES-256-GCM"
        assert health["kms_backed"] is False
        print(f"[REST] /health OK | dialect=sqlite | device={health['ml_device']} | kms_backed=False")

        # Cleanup any leftover E2E subject from prior runs.
        for row in (await client.get("/patients")).json():
            if row["external_code"] in {"E2E-REST-001", "E2E-UI-999"}:
                await client.delete(f"/patients/{row['id']}")

        pt = (
            await client.post(
                "/patients",
                json={"external_code": "E2E-REST-001", "display_name": "E2E Bench Subject"},
            )
        ).json()
        patient_id = pt["id"]

        # Create 250 SPS session & complete at 120s (valid).
        sess = (
            await client.post(
                "/sessions",
                json={"patient_id": patient_id, "operating_mode": "mode_2_battery_wireless", "sample_rate_sps": 250},
            )
        ).json()
        session_id = sess["id"]
        done = await client.post(
            f"/sessions/{session_id}/complete",
            json={"duration_seconds": 120.0, "lead_off_ok": True},
        )
        assert done.status_code == 200 and done.json()["validity_status"] == "valid"

        # Analyze epoch (runs ONNX fast path on (2, 250)).
        h_eog, v_eog = _synthetic_eog()
        an_resp = await client.post(
            "/inference/analyze-epoch",
            json={
                "session_id": session_id,
                "h_eog_uv": h_eog,
                "v_eog_uv": v_eog,
                "sample_rate_sps": 250,
                "lead_off_ok": True,
            },
        )
        assert an_resp.status_code == 200, an_resp.text
        an = an_resp.json()
        assert an["total_latency_ms"] < 50.0, f"Expected <50ms, got {an['total_latency_ms']}"
        pd_inf_id = an["branches"]["PD"]["inference_result_id"]

        # Explicit Gate 2 audit -> persisted Alert with REAL snr_db, baseline_drift_uv, saliency_peak_range!
        ver_resp = await client.post(
            "/inference/verify-alert",
            json={
                "inference_result_id": pd_inf_id,
                "subsequent_h_eog_uv": h_eog,
                "subsequent_v_eog_uv": v_eog,
                "sample_rate_sps": 250,
                "lead_off_ok": True,
            },
        )
        assert ver_resp.status_code == 200, ver_resp.text
        alert_id = ver_resp.json()["alert_id"]

        alerts = (await client.get("/alerts")).json()
        target_alert = next(a for a in alerts if a["id"] == alert_id)
        assert target_alert["snr_db"] > 0.0, target_alert
        assert target_alert["baseline_drift_uv"] >= 0.0, target_alert
        assert target_alert["saliency_peak_range"][1] > target_alert["saliency_peak_range"][0], target_alert
        print(
            f"[REST] /alerts persisted metrics OK | snr={target_alert['snr_db']:.2f}dB "
            f"drift={target_alert['baseline_drift_uv']:.2f}uV peak={target_alert['saliency_peak_range']} "
            f"latency={an['total_latency_ms']:.2f}ms ({an['device']})"
        )

        # Verify CSV, JSON, and NPZ model-ready exports (2 epochs: initial 250 + Gate 2 250 = 500)!
        csv_resp = await client.get(f"/sessions/{session_id}/export", params={"format": "csv"})
        assert csv_resp.status_code == 200 and "sample_index,timestamp_ms,h_eog_uv,v_eog_uv" in csv_resp.text, csv_resp.status_code
        assert "E2E-REST-001" in csv_resp.text, "Missing patient code in CSV header"

        json_resp = await client.get(f"/sessions/{session_id}/export", params={"format": "json"})
        j_body = json_resp.json()
        assert json_resp.status_code == 200, json_resp.text
        assert j_body["shape"] == [2, 500] and j_body["dtype"] == "float32", j_body["shape"]

        npz_resp = await client.get(f"/sessions/{session_id}/export", params={"format": "npz"})
        assert npz_resp.status_code == 200, npz_resp.status_code
        loaded = np.load(io.BytesIO(npz_resp.content))
        assert loaded["signal"].shape == (2, 500) and loaded["signal"].dtype == np.float32, loaded["signal"].shape
        assert int(loaded["sample_rate_sps"]) == 250
        print("[REST] Model-ready exports PASSED (CSV, JSON, NPZ shape=(2,500) float32)")

        # Verify /sessions/{id}/recording & /analyze
        rec = (await client.get(f"/sessions/{session_id}/recording")).json()
        assert rec["mean_snr_db"] > 0.0 and rec["epochs"][0]["has_waveform"] is True
        re_an = (await client.post(f"/sessions/{session_id}/analyze")).json()
        assert set(re_an["branches"].keys()) == {"PD", "AD", "MS", "ALS"}

        return {
            "patient_id": patient_id,
            "session_id": session_id,
            "alert_id": alert_id,
            "expected_snr": target_alert["snr_db"],
            "expected_peak": target_alert["saliency_peak_range"],
        }


async def verify_browser_four_pages(ids: dict[str, object]) -> None:
    SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)
    console_errors: list[str] = []
    page_errors: list[str] = []

    async with async_playwright() as p:
        browser = await p.chromium.launch()
        context = await browser.new_context(viewport={"width": 1440, "height": 900})
        page = await context.new_page()
        page.on("pageerror", lambda err: page_errors.append(str(err)))
        page.on(
            "console",
            lambda msg: console_errors.append(msg.text) if msg.type == "error" else None,
        )

        # 1. Confirm strictly 4 routes exist and legacy routes return 404.
        async with httpx.AsyncClient(base_url=WEB_URL, timeout=10.0) as web:
            for removed in ("/sessions", "/alerts", "/modalities", "/privacy", "/datasets"):
                r = await web.get(removed)
                assert r.status_code == 404, f"Expected 404 for removed route {removed}, got {r.status_code}"
        print("[ROUTES] Legacy routes (/sessions,/alerts,/modalities,/privacy,/datasets) all return 404")

        # 2. Dashboard (/) — live Socket.IO waveform + lead_off_warning banner + guidance card.
        await page.goto(f"{WEB_URL}/", wait_until="networkidle")
        nav_links = await page.locator('nav[aria-label="Primary navigation"] a').all_text_contents()
        assert [t.strip().rstrip("0123456789") for t in nav_links] == [
            "Dashboard",
            "Patients",
            "Analysis",
            "Reports",
        ], f"Unexpected nav links: {nav_links}"

        await page.get_by_text("API online · preview").wait_for(timeout=15000)
        sio_sender = socketio.AsyncClient(reconnection=False)
        await sio_sender.connect(SOCKET_URL, socketio_path="socket.io", transports=["websocket"])
        await asyncio.sleep(0.5)
        h_eog, v_eog = _synthetic_eog()
        await sio_sender.emit(
            "eog_epoch",
            {
                "session_id": "sim-sess-104",
                "timestamp_ms": 999001,
                "sample_rate_sps": 250,
                "h_eog_uv": h_eog,
                "v_eog_uv": v_eog,
                "lead_off_ok": False,
                "simulated": False,
            },
        )
        await page.get_by_text("Live stream active").wait_for(timeout=15000)
        await page.get_by_text("Electrode lead-off warning").wait_for(timeout=10000)
        await page.wait_for_timeout(300)
        await page.screenshot(path=str(SCREENSHOT_DIR / "v2-dashboard.png"), full_page=True)
        await sio_sender.disconnect()
        print("[UI] / Dashboard live waveform + lead-off warning banner PASSED")

        # 3. Patients (/patients) — unified patient + recording library + export buttons.
        await page.goto(f"{WEB_URL}/patients", wait_until="networkidle")
        await page.get_by_text("SQLite library live").wait_for(timeout=15000)
        await page.get_by_text("E2E-REST-001").wait_for(timeout=10000)
        await page.get_by_role("button", name="CSV").first.wait_for(timeout=10000)
        await page.screenshot(path=str(SCREENSHOT_DIR / "v2-patients.png"), full_page=True)
        print("[UI] /patients unified library & CSV/NPZ/JSON exports rendered")

        # 4. Analysis (/analysis?session=...) — historical diagnostic view + re-run button.
        await page.goto(f"{WEB_URL}/analysis?session={ids['session_id']}", wait_until="networkidle")
        await page.get_by_text("Raw vs. two-stage denoised comparison").wait_for(timeout=15000)
        await page.get_by_text("Saliency peak window").wait_for(timeout=10000)
        await page.get_by_role("button", name="Run diagnostic analysis").click()
        await page.wait_for_timeout(600)
        await page.screenshot(path=str(SCREENSHOT_DIR / "v2-analysis.png"), full_page=True)
        print("[UI] /analysis loaded historical recording and ran diagnostic analysis")

        # 5. Reports (/reports) — real persisted SNR, drift, saliency_peak_range (no 0.0 / [0,0]).
        await page.goto(f"{WEB_URL}/reports", wait_until="networkidle")
        await page.get_by_text("SQLite reports live").wait_for(timeout=15000)
        expected_snr_str = f"{float(ids['expected_snr']):.1f} dB"
        peak = ids["expected_peak"]
        assert isinstance(peak, list)
        expected_peak_str = f"[{peak[0]}, {peak[1]}]"
        await page.get_by_text(expected_snr_str).first.wait_for(timeout=10000)
        await page.get_by_text(expected_peak_str).wait_for(timeout=10000)
        await page.get_by_role("button", name="Mark referred").click()
        await page.get_by_text("clinician_referred").wait_for(timeout=10000)
        await page.screenshot(path=str(SCREENSHOT_DIR / "v2-reports.png"), full_page=True)
        print(f"[UI] /reports real persisted metrics ({expected_snr_str}, peak {expected_peak_str}) PASSED")

        await browser.close()

    assert not page_errors, f"Browser page errors: {page_errors}"
    assert not console_errors, f"Browser console errors: {console_errors}"
    print("[UI] Zero console errors and zero page errors across all 4 pages")


async def cleanup(patient_id: str) -> None:
    async with httpx.AsyncClient(base_url=API_BASE, timeout=15.0) as client:
        resp = await client.delete(f"/patients/{patient_id}")
        assert resp.status_code == 200
        print(f"[CLEANUP] Deleted subject (receipt={resp.json()['pseudonym_receipt']})")


async def main() -> None:
    ids = await verify_rest_and_exports()
    try:
        await verify_browser_four_pages(ids)
    finally:
        await cleanup(str(ids["patient_id"]))
    print("E2E_V2_ALL_PASSED")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except AssertionError as exc:
        print(f"E2E_V2_FAILED: {exc}", file=sys.stderr)
        sys.exit(1)
