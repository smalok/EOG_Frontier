# API & Realtime Contract

Base HTTP prefix: `/api/v1` (served by FastAPI, wrapped by `socketio.ASGIApp(sio, fastapi_app)`).
Socket.IO path: `/socket.io` (same origin & port, default `:8000`).

## REST Endpoints (`/api/v1`)

| Method | Path | Purpose |
| :--- | :--- | :--- |
| `GET` | `/health` | Service status, DB dialect, ML device (`cuda`/`mps`/`cpu`), untrained-scaffold flag, IEC 60601-1 evaluation notice |
| `GET` | `/patients` | List non-deleted pseudonymized patients (logs audit entry) |
| `POST` | `/patients` | Register pseudonymized patient record + initial consent |
| `GET` | `/patients/{patient_id}` | Retrieve patient + active consents (logs audit entry) |
| `POST` | `/patients/{patient_id}/consent` | Grant/update consent (`secondary_use_prohibited=true`, `auxiliary_use_prohibited=true` enforced) |
| `POST` | `/patients/{patient_id}/opt-out` | Revoke active consent immediately |
| `DELETE` | `/patients/{patient_id}` | Complete biometric hard deletion (raw epochs, inferences, audits, alerts, consents) with anonymized audit receipt |
| `GET` | `/privacy/status` | Portable plaintext JSON SQLite storage metadata (`algorithm`, `key_bits`, `key_source`, `encrypted_at_rest`, `kms_backed`) and primary-use guardrails |
| `GET` | `/privacy/audit-logs` | Paginated access audit trail (filterable by `patient_id`, `action`) |
| `POST` | `/sessions` | Start acquisition session (validates operating mode, safety checklist, skin prep, locked 2-ch EOG) |
| `GET` | `/sessions` | List acquisition sessions |
| `GET` | `/sessions/{session_id}` | Retrieve session details + epoch count + validity status (`1–4 min` rule) |
| `POST` | `/sessions/{session_id}/complete` | Finalize session, compute duration & clinical validity (`too_short` <60 s, `valid` 60–240 s, `too_long` >240 s) |
| `POST` | `/inference/analyze-epoch` | Run Stage 1 AutoEncoder -> Stage 2 Wavelet NN -> 4 parallel classifiers -> Gate 1 (and Gate 2 when `subsequent_signal` provided) |
| `POST` | `/inference/verify-alert` | Execute explicit Gate 2 three-part audit for an existing Gate 1 provisional inference result |
| `POST` | `/inference/emg-fatigue` | Auxiliary non-EOG branch: rectified signal summary + MAV, RMS, ZCR, PSD peaks, MNF, MDF |
| `GET` | `/alerts` | List Gate 1/2 verification records & clinical alerts (filter by `outcome` / `disease`) |
| `POST` | `/alerts/{alert_id}/review` | Record clinician-verified outcome & review note |
| `POST` | `/chatbot/explain` | Plain-language, non-alarmist guidance strictly grounded in a Gate 2 confirmed alert & Attention saliency evidence |
| `GET` | `/telemetry/drift` | Latest post-deployment drift & SNR monitoring snapshots |
| `POST` | `/telemetry/decode-frame` | Validate & decode a base64/hex 27-byte ADS1299 frame (24-bit sign extension + lead-off flags) |

## Socket.IO Events (`/socket.io`)

### Client / Device -> Server
- `join_session`: `{ session_id: string, role: "device" | "clinician" }`
- `eeg_frame` / `eog_epoch`: `{ session_id: string, timestamp_ms: number, sample_rate_sps: 250, h_eog_uv: number[], v_eog_uv: number[], lead_off_ok: boolean, mode: "mode_1_usb_isolated" | "mode_2_battery_wireless" }`
- `raw_ads1299_packet`: `{ session_id: string, hex_frame: string }` (27-byte raw ADS1299 packet decoded server-side)

### Server -> Client
- `raw_frame_decoded`: `{ session_id, timestamp_ms, sample_rate_sps, h_eog_uv, v_eog_uv, lead_off_ok, affected_channels }` (single decoded 27-byte ADS1299 packet; full epochs emit `waveform_update`)
- `waveform_update`: `{ session_id, timestamp_ms, h_eog_raw, v_eog_raw, h_eog_denoised, v_eog_denoised, h_eog_rectified, v_eog_rectified, snr_db, baseline_drift_uv, lead_off_ok, stage2_artifact_flag, simulated }`
- `screening_update`: `{ session_id, epoch_id, branches: { PD, AD, MS, ALS }, is_untrained_scaffold, total_latency_ms, device }`
- `alert_event`: `{ alert_id, session_id, disease, stage: "gate1_provisional" | "gate2_confirmed" | "gate2_suppressed" | "gate2_downgraded", reprep_recommended, reasons, saliency_peak_range, chatbot_summary }`
- `lead_off_warning`: `{ session_id, affected_channels, message }`

## Error Response Format
```json
{
  "detail": "Human-readable message",
  "code": "VALIDATION_ERROR"
}
```
All 4xx/5xx responses avoid leaking stack traces, database credentials, or raw biometric payloads.
