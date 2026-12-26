"""Integration tests for EOG Frontier FastAPI backend, privacy, and verification APIs."""

from __future__ import annotations

import math
import sqlite3
from pathlib import Path

from fastapi.testclient import TestClient


def _synthetic_eog(
    n: int = 250, freq_hz: float = 2.0, amp_uv: float = 120.0
) -> tuple[list[float], list[float]]:
    h_eog = [amp_uv * math.sin(2.0 * math.pi * freq_hz * i / 250.0) for i in range(n)]
    v_eog = [0.6 * amp_uv * math.cos(2.0 * math.pi * freq_hz * i / 250.0) for i in range(n)]
    return h_eog, v_eog


def _build_ads1299_hex(status_word: int, ch1_raw: int, ch2_raw: int) -> str:
    def enc24(val: int) -> bytes:
        return (val & 0xFFFFFF).to_bytes(3, byteorder="big", signed=False)

    frame = bytearray()
    frame.extend((status_word & 0xFFFFFF).to_bytes(3, byteorder="big", signed=False))
    frame.extend(enc24(ch1_raw))
    frame.extend(enc24(ch2_raw))
    for _ in range(6):
        frame.extend(enc24(0))
    assert len(frame) == 27
    return frame.hex()


def test_health_includes_safety_notice_and_scaffold_flag(client: TestClient) -> None:
    resp = client.get("/api/v1/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["db_dialect"] == "sqlite"
    assert body["default_sample_rate_sps"] == 250
    assert body["is_untrained_scaffold"] is True
    assert "not IEC 60601-1 certified" in body["safety_notice"]


def test_patient_crud_privacy_rejections_and_opt_out(client: TestClient) -> None:
    create_resp = client.post(
        "/api/v1/patients",
        json={
            "external_code": "PT-RURAL-001",
            "display_name": "Rural Screening Patient",
            "birth_year": 1962,
        },
    )
    assert create_resp.status_code == 201
    patient = create_resp.json()
    pid = patient["id"]
    assert patient["consent_active"] is True
    assert patient["consents"][0]["secondary_use_prohibited"] is True
    assert patient["consents"][0]["auxiliary_use_prohibited"] is True

    # Secondary / auxiliary use MUST be rejected with 403.
    sec_read = client.get(f"/api/v1/patients/{pid}", params={"purpose": "secondary_use"})
    assert sec_read.status_code == 403
    assert sec_read.json()["code"] == "PRIVACY_POLICY_VIOLATION"

    aux_consent = client.post(
        f"/api/v1/patients/{pid}/consent",
        json={"auxiliary_use_prohibited": False},
    )
    assert aux_consent.status_code == 403
    assert aux_consent.json()["code"] == "AUXILIARY_USE_PROHIBITED"

    sec_consent = client.post(
        f"/api/v1/patients/{pid}/consent",
        json={"secondary_use_prohibited": False},
    )
    assert sec_consent.status_code == 403
    assert sec_consent.json()["code"] == "SECONDARY_USE_PROHIBITED"

    # Authorized list & read log audit entries.
    list_resp = client.get("/api/v1/patients", params={"purpose": "clinical_review"})
    assert list_resp.status_code == 200
    assert any(p["id"] == pid for p in list_resp.json())

    # Opt-out immediately revokes consent and blocks new acquisition sessions.
    opt_out = client.post(f"/api/v1/patients/{pid}/opt-out")
    assert opt_out.status_code == 200
    assert opt_out.json()["consent_active"] is False
    assert opt_out.json()["consents"][0]["revoked_at"] is not None

    blocked_session = client.post(
        "/api/v1/sessions",
        json={"patient_id": pid, "operating_mode": "mode_2_battery_wireless"},
    )
    assert blocked_session.status_code == 403

    logs = client.get("/api/v1/privacy/audit-logs", params={"patient_id": pid})
    assert logs.status_code == 200
    actions = {entry["action"] for entry in logs.json()}
    assert {"create_patient", "opt_out_consent"}.issubset(actions)


def test_session_clinical_validity_windows_and_channel_lock(client: TestClient) -> None:
    pt = client.post(
        "/api/v1/patients",
        json={"external_code": "PT-WIN-001", "display_name": "Window Test"},
    ).json()
    pid = pt["id"]

    # Reject non-2ch locked channel configuration.
    bad_ch = client.post(
        "/api/v1/sessions",
        json={
            "patient_id": pid,
            "operating_mode": "mode_1_usb_isolated",
            "channels_locked": ["H-EOG", "V-EOG", "CH3"],
        },
    )
    assert bad_ch.status_code == 422
    assert bad_ch.json()["code"] == "VALIDATION_ERROR"

    for duration_s, expected in [(30.0, "too_short"), (120.0, "valid"), (300.0, "too_long")]:
        sess = client.post(
            "/api/v1/sessions",
            json={"patient_id": pid, "operating_mode": "mode_1_usb_isolated"},
        )
        assert sess.status_code == 201
        sid = sess.json()["id"]
        assert sess.json()["channels_locked"] == ["H-EOG", "V-EOG"]

        done = client.post(
            f"/api/v1/sessions/{sid}/complete",
            json={"duration_seconds": duration_s},
        )
        assert done.status_code == 200
        assert done.json()["validity_status"] == expected


def test_analyze_epoch_gate1_never_confirms_and_hard_delete_removes_orphans(
    client: TestClient,
    test_db_path: Path,
) -> None:
    pt = client.post(
        "/api/v1/patients",
        json={"external_code": "PT-DEL-001", "display_name": "Delete Cascade Patient"},
    ).json()
    pid = pt["id"]
    sess = client.post(
        "/api/v1/sessions",
        json={"patient_id": pid, "operating_mode": "mode_2_battery_wireless"},
    ).json()
    sid = sess["id"]

    h_eog, v_eog = _synthetic_eog()
    analyze = client.post(
        "/api/v1/inference/analyze-epoch",
        json={
            "session_id": sid,
            "h_eog_uv": h_eog,
            "v_eog_uv": v_eog,
            "sample_rate_sps": 250,
            "lead_off_ok": True,
        },
    )
    assert analyze.status_code == 200
    data = analyze.json()
    assert data["is_untrained_scaffold"] is True
    assert set(data["branches"].keys()) == {"PD", "AD", "MS", "ALS"}
    assert len(data["h_eog_denoised"]) == 250
    assert len(data["v_eog_rectified"]) == 250

    # Gate 1 invariant: NO branch may emit 'confirmed' from a single pass!
    for code, branch in data["branches"].items():
        assert branch["verification"]["outcome"] != "confirmed", f"{code} confirmed on Gate 1!"

    # Run explicit Gate 2 verification on PD branch.
    pd_inf_id = data["branches"]["PD"]["inference_result_id"]
    verify = client.post(
        "/api/v1/inference/verify-alert",
        json={
            "inference_result_id": pd_inf_id,
            "subsequent_h_eog_uv": h_eog,
            "subsequent_v_eog_uv": v_eog,
            "sample_rate_sps": 250,
            "lead_off_ok": True,
        },
    )
    assert verify.status_code == 200
    audit_body = verify.json()
    assert audit_body["outcome"] in {"confirmed", "suppressed", "downgraded"}
    alert_id = audit_body["alert_id"]
    assert alert_id is not None

    # List alerts, review alert, and call grounded plain-language chatbot.
    alerts_resp = client.get("/api/v1/alerts", params={"disease": "PD"})
    assert alerts_resp.status_code == 200
    assert any(a["id"] == alert_id for a in alerts_resp.json())

    review_resp = client.post(
        f"/api/v1/alerts/{alert_id}/review",
        json={"clinician_outcome": "reviewed_routine", "reviewed_by": "dr.patel"},
    )
    assert review_resp.status_code == 200
    assert review_resp.json()["clinician_outcome"] == "reviewed_routine"

    chat_resp = client.post(
        "/api/v1/chatbot/explain",
        json={"alert_id": alert_id, "patient_question": "What does this check mean?"},
    )
    assert chat_resp.status_code == 200
    chat_body = chat_resp.json()
    assert chat_body["is_non_diagnostic"] is True
    assert "not a medical diagnosis" in chat_body["reassurance_note"].lower()

    # Execute complete biometric hard deletion.
    del_resp = client.delete(f"/api/v1/patients/{pid}")
    assert del_resp.status_code == 200
    del_body = del_resp.json()
    assert del_body["deleted"] is True
    assert del_body["pseudonym_receipt"].startswith("anon_")

    # Verify ZERO orphaned biometric rows remain directly in SQLite.
    with sqlite3.connect(test_db_path) as conn:
        for table in (
            "patients",
            "consent_records",
            "acquisition_sessions",
            "biopotential_epochs",
            "inference_results",
            "verification_audits",
            "clinical_alerts",
        ):
            remaining = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            assert remaining == 0, f"Orphaned rows left in {table}: {remaining}"

        receipts = conn.execute(
            "SELECT patient_id, resource_id FROM audit_logs WHERE action = 'hard_delete_patient'"
        ).fetchall()
        assert len(receipts) == 1
        assert receipts[0][0] is None
        assert receipts[0][1] == del_body["pseudonym_receipt"]


def test_emg_fatigue_decode_frame_drift_and_422_validation(client: TestClient) -> None:
    # Auxiliary EMG fatigue branch.
    emg_sig = [50.0 * math.sin(2.0 * math.pi * 40.0 * i / 250.0) for i in range(250)]
    emg_resp = client.post(
        "/api/v1/inference/emg-fatigue",
        json={"raw_emg_uv": emg_sig, "sample_rate_sps": 250},
    )
    assert emg_resp.status_code == 200
    emg_body = emg_resp.json()
    assert emg_body["mav"] > 0.0
    assert emg_body["rms"] > 0.0
    assert emg_body["mnf_hz"] > 0.0
    assert emg_body["mdf_hz"] > 0.0

    # Decode 27-byte ADS1299 frame with negative 24-bit CH1 (-1000) and CH1 P lead-off bit set.
    status_with_ch1_loff = 0xC00000 | (1 << 12)
    hex_frame = _build_ads1299_hex(status_with_ch1_loff, -1000, 2000)
    decode_resp = client.post(
        "/api/v1/telemetry/decode-frame",
        json={"hex_frame": hex_frame, "sample_rate_sps": 250, "gain": 12},
    )
    assert decode_resp.status_code == 200
    decoded = decode_resp.json()
    assert decoded["byte_length"] == 27
    assert decoded["raw_counts"][0] == -1000
    assert decoded["raw_counts"][1] == 2000
    assert decoded["h_eog_uv"] < 0.0
    assert decoded["v_eog_uv"] > 0.0
    assert decoded["lead_off_ok"] is False
    assert (decoded["lead_off_p_mask"] & 0x01) == 1

    # Invalid frame length returns 422.
    bad_frame = client.post("/api/v1/telemetry/decode-frame", json={"hex_frame": "deadbeef"})
    assert bad_frame.status_code == 422

    # Drift endpoint returns an honest empty list when no monitoring snapshots exist.
    drift_resp = client.get("/api/v1/telemetry/drift")
    assert drift_resp.status_code == 200
    assert drift_resp.json() == []

    # Short epoch returns 422.
    short_epoch = client.post(
        "/api/v1/inference/analyze-epoch",
        json={"session_id": "nonexistent", "h_eog_uv": [0.0] * 10, "v_eog_uv": [0.0] * 10},
    )
    assert short_epoch.status_code == 422
    assert short_epoch.json()["code"] == "VALIDATION_ERROR"


def test_strict_250sps_lock_and_plaintext_storage(
    client: TestClient,
    test_db_path: Path,
) -> None:
    import json

    from app.core.privacy import get_storage_info

    # 1. Privacy status endpoint reports portable plaintext storage honestly.
    priv_resp = client.get("/api/v1/privacy/status")
    assert priv_resp.status_code == 200
    priv_body = priv_resp.json()
    assert priv_body["algorithm"] == "none"
    assert priv_body["key_bits"] == 0
    assert priv_body["key_source"] == "disabled"
    assert priv_body["encrypted_at_rest"] is False
    assert priv_body["secondary_use_prohibited"] is True
    assert priv_body["auxiliary_use_prohibited"] is True

    # 2. Health endpoint reflects plaintext storage and strict 250 SPS default.
    health = client.get("/api/v1/health").json()
    assert health["encryption_algorithm"] == "none"
    assert health["encryption_key_source"] == "disabled"
    assert health["encrypted_at_rest"] is False
    assert health["default_sample_rate_sps"] == 250
    assert health["allow_bench_500sps"] is False

    # 3. 500 SPS is rejected with HTTP 422 in production mode.
    pt = client.post(
        "/api/v1/patients",
        json={"external_code": "PT-ENC-001", "display_name": "Plaintext Subject"},
    ).json()
    bad_rate_sess = client.post(
        "/api/v1/sessions",
        json={
            "patient_id": pt["id"],
            "operating_mode": "mode_2_battery_wireless",
            "sample_rate_sps": 500,
        },
    )
    assert bad_rate_sess.status_code == 422

    # 4. Valid 250 SPS session stores plain UTF-8 JSON in raw_payload_ref.
    sess = client.post(
        "/api/v1/sessions",
        json={
            "patient_id": pt["id"],
            "operating_mode": "mode_2_battery_wireless",
            "sample_rate_sps": 250,
        },
    ).json()
    h_eog, v_eog = _synthetic_eog()
    analyze = client.post(
        "/api/v1/inference/analyze-epoch",
        json={
            "session_id": sess["id"],
            "h_eog_uv": h_eog,
            "v_eog_uv": v_eog,
            "sample_rate_sps": 250,
        },
    )
    assert analyze.status_code == 200
    with sqlite3.connect(test_db_path) as conn:
        raw_ref = conn.execute(
            "SELECT raw_payload_ref FROM biopotential_epochs WHERE session_id = ?",
            (sess["id"],),
        ).fetchone()[0]
    assert not raw_ref.startswith("aes256gcm:v1:")
    parsed = json.loads(raw_ref)
    assert f"session={sess['id']}" in parsed["meta"]
    assert len(parsed["h_eog_raw"]) == len(h_eog)

    # 5. Missing subsequent arrays on verify-alert returns HTTP 422.
    pd_inf_id = analyze.json()["branches"]["PD"]["inference_result_id"]
    missing_sub = client.post(
        "/api/v1/inference/verify-alert",
        json={"inference_result_id": pd_inf_id},
    )
    assert missing_sub.status_code == 422

    # 6. Storage metadata requires no encryption key in any environment.
    info = get_storage_info()
    assert info["algorithm"] == "none"
    assert info["encrypted_at_rest"] is False

    # 7. Hard delete scrubs prior audit_logs external_code and patient_id.
    del_resp = client.delete(f"/api/v1/patients/{pt['id']}")
    assert del_resp.status_code == 200
    with sqlite3.connect(test_db_path) as conn:
        leaked = conn.execute(
            "SELECT COUNT(*) FROM audit_logs WHERE patient_id = ? OR metadata_json LIKE ?",
            (pt["id"], "%PT-ENC-001%"),
        ).fetchone()[0]
    assert leaked == 0


def test_selective_session_delete_patient_cascade_and_utc_timestamps(
    client: TestClient, test_db_path: Path
) -> None:
    """Verify single/bulk session deletion, full patient cascade, and explicit UTC 'Z' timestamps."""
    pt = client.post(
        "/api/v1/patients",
        json={"external_code": "PT-DEL-01", "display_name": "Selective Delete Subject"},
    ).json()
    pid = pt["id"]
    assert pt["created_at"].endswith("Z") or pt["created_at"].endswith("+00:00")
    assert pt["consents"][0]["granted_at"].endswith("Z") or pt["consents"][0][
        "granted_at"
    ].endswith("+00:00")

    # Create 4 sessions; analyze s1, s2, s3 to populate epochs, inferences, and reports.
    sessions = []
    h_eog, v_eog = _synthetic_eog()
    for _ in range(4):
        s = client.post(
            "/api/v1/sessions",
            json={
                "patient_id": pid,
                "operating_mode": "mode_1_usb_isolated",
                "sample_rate_sps": 250,
            },
        ).json()
        assert s["started_at"].endswith("Z") or s["started_at"].endswith("+00:00")
        sessions.append(s["id"])

    for sid in sessions[:3]:
        res = client.post(
            "/api/v1/inference/analyze-epoch",
            json={
                "session_id": sid,
                "h_eog_uv": h_eog,
                "v_eog_uv": v_eog,
                "sample_rate_sps": 250,
            },
        )
        assert res.status_code == 200
        rep_resp = client.post(f"/api/v1/sessions/{sid}/analyze-full")
        assert rep_resp.status_code == 200
        rep = rep_resp.json()
        assert rep["created_at"].endswith("Z") or rep["created_at"].endswith("+00:00")
        assert rep["updated_at"].endswith("Z") or rep["updated_at"].endswith("+00:00")

    # Single session delete removes ONLY sessions[0] and its epochs/inferences/report.
    d1 = client.delete(f"/api/v1/sessions/{sessions[0]}")
    assert d1.status_code == 200
    d1_body = d1.json()
    assert d1_body["deleted"] is True
    assert d1_body["deleted_session_ids"] == [sessions[0]]
    assert d1_body["deleted_counts"]["acquisition_sessions"] == 1
    assert d1_body["deleted_counts"]["biopotential_epochs"] >= 1
    assert d1_body["deleted_counts"]["session_reports"] == 1

    # Patient and remaining 3 sessions stay intact.
    assert client.get(f"/api/v1/patients/{pid}").status_code == 200
    remaining_after_one = {s["id"] for s in client.get("/api/v1/sessions", params={"patient_id": pid}).json()}
    assert remaining_after_one == set(sessions[1:])
    assert len(client.get("/api/v1/reports", params={"patient_id": pid}).json()) == 2

    # Deleting a missing session returns 404.
    assert client.delete("/api/v1/sessions/does-not-exist").status_code == 404

    # Bulk delete removes sessions[1] and sessions[2] (ignoring missing ID cleanly).
    d2 = client.post(
        "/api/v1/sessions/bulk-delete",
        json={"session_ids": [sessions[1], sessions[2], "missing-id"]},
    )
    assert d2.status_code == 200
    d2_body = d2.json()
    assert set(d2_body["deleted_session_ids"]) == {sessions[1], sessions[2]}
    assert d2_body["not_found_ids"] == ["missing-id"]
    assert d2_body["deleted_counts"]["session_reports"] == 2

    # Patient and sessions[3] still intact; zero orphaned epochs/reports/inferences for deleted sessions.
    assert client.get(f"/api/v1/patients/{pid}").status_code == 200
    remaining_after_bulk = [s["id"] for s in client.get("/api/v1/sessions", params={"patient_id": pid}).json()]
    assert remaining_after_bulk == [sessions[3]]
    assert client.get("/api/v1/reports", params={"patient_id": pid}).json() == []
    with sqlite3.connect(test_db_path) as conn:
        for table in ("biopotential_epochs", "inference_results", "clinical_alerts", "session_reports"):
            leftover = conn.execute(
                f"SELECT COUNT(*) FROM {table} WHERE session_id IN (?, ?, ?)",
                (sessions[0], sessions[1], sessions[2]),
            ).fetchone()[0]
            assert leftover == 0

    # Active recording guard returns 409 Conflict.
    from app.realtime.usb_acquisition import acquisition_manager

    prev_rec = acquisition_manager.is_recording
    prev_sid = acquisition_manager.recording_session_id
    try:
        acquisition_manager.is_recording = True
        acquisition_manager.recording_session_id = sessions[3]
        blocked = client.delete(f"/api/v1/sessions/{sessions[3]}")
        assert blocked.status_code == 409
    finally:
        acquisition_manager.is_recording = prev_rec
        acquisition_manager.recording_session_id = prev_sid

    # Full patient deletion removes patient and cascaded session[3] cleanly.
    dp = client.delete(f"/api/v1/patients/{pid}")
    assert dp.status_code == 200
    assert dp.json()["deleted_counts"]["acquisition_sessions"] == 1
    assert client.get(f"/api/v1/patients/{pid}").status_code == 404
    with sqlite3.connect(test_db_path) as conn:
        for table, col in (
            ("patients", "id"),
            ("consent_records", "patient_id"),
            ("acquisition_sessions", "patient_id"),
            ("session_reports", "patient_id"),
            ("clinical_alerts", "patient_id"),
        ):
            leftover = conn.execute(f"SELECT COUNT(*) FROM {table} WHERE {col} = ?", (pid,)).fetchone()[0]
            assert leftover == 0

