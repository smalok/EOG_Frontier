# EOG Frontier — Signal Acquisition & Operator UI Guide

> **IEC 60601-1 Safety Notice:** The **TI ADS1299EEGFE-PDK + MMB0 Rev D** stack is an engineering evaluation kit, **not** an IEC 60601-1 certified medical device. All ML outputs are non-clinical prototype screening results (PD, AD, and ALS are `public_proxy_cv_trained`; MS is `synthetic_biomarker_baseline`). Do **not** use for diagnosis or unmitigated human-subject recording.

Interactive hardware photo wiring map: [hardware_wiring_visual.html](hardware_wiring_visual.html) · Safety boundaries: [IEC_60601_SAFETY_BOUNDARIES.md](IEC_60601_SAFETY_BOUNDARIES.md) · Physical test & HIL runbook: [IEC_60601_PHYSICAL_TEST_AND_HIL_RUNBOOK.md](IEC_60601_PHYSICAL_TEST_AND_HIL_RUNBOOK.md)

---

## 1. Pre-Requisites & Hardware Verification

### Required Hardware & Supplies
- **Controller:** `ESP32-S3-DevKitC-1 v1.1` with module `ESP32-S3-WROOM-1 MCN8R8` (`8 MB` Quad Flash + `8 MB` Octal/OPI PSRAM, `RGB@IO38`, dual micro-USB ports labeled `UART` and `USB`).
- **Biopotential Front End:** `TI ADS1299EEG FE Rev A` daughterboard stacked on `MMB0 Rev D` motherboard (`JP24` set to `3.3V` DVDD toward `TP10`).
- **Cables & Jumpers:**
  - Micro-USB **data** cable plugged into the **`UART`** port (left port — CP2102N USB-to-UART bridge; Silicon Labs CP210x driver installed on Windows).
  - Female-to-Female jumper wires matching [hardware_wiring_visual.html](hardware_wiring_visual.html):
    - `GPIO 10` (`J1.16`) → `J3.7` (`CS̅`)
    - `GPIO 11` (`J1.17`) → `J3.11` (`DIN` / MOSI)
    - `GPIO 12` (`J1.18`) → `J3.3` (`SCLK`)
    - `GPIO 13` (`J1.19`) → `J3.13` (`DOUT` / MISO)
    - `GPIO 15` (`J1.8`) → `J3.15` (`DRDY`)
    - `GPIO 14` (`J1.20`) → `J3.14` (`START`)
    - `GPIO 21` (`J3.18`) → `J3.8` (`RESET` / `RESETB`) — zero soldering; leave `JP5` in its working jumper position (keeping `PWDN` HIGH) and leave unpopulated `J5` untouched.
    - `G` (`J1.22`) → `J3.4` (`DGND`, right column Row 2 above `GPIO1`, verified against TI `SLAU443B` Table 8; backups: `J3.10` or `TP8`).
    - **Do NOT bridge `3V3` or `5V`** between the two boards when powered separately.
  - Optional offline status LEDs (`220–330 Ω` series resistor to `GND`): `GPIO 4` (`J1.4`, Lead-Off LED), `GPIO 2` (`J3.5`, auxiliary ECG Cardiac LED only).
- **Electrodes & Skin Prep (for human-subject stage after safety sign-off):**
  - 5 fresh **Ag/AgCl wet-gel** surface electrodes (`CH1+`, `CH1−`, `CH2+`, `CH2−`, `BIAS`)
  - `10–47 kΩ` series patient-protection resistors (inline on every electrode lead)
  - **Nuprep** abrasive skin-prep gel + **70% isopropyl alcohol (IPA)** swabs + dry gauze

### Pre-Acquisition `esp32s3_selftest_1hz` Verification (Mandatory Before Live Mode)
1. Flash `esp32s3_selftest_1hz` via the `UART` port (`COMx` @ `115200` baud; see root `README.md` for exact commands).
2. Confirm the boot banner prints:
   - `INFO: EOG Frontier ADS1299 ready | board=DevKitC-1-v1.1-MCN8R8 | flash=8MB | psram=OK (8388608 bytes)`
   - `INFO: mode=1 | sps=250 (CONFIG1=0x96) | self_test=1 | aux_ecg=0`
   - `INFO: ADS1299 ID=0x.. (8-ch signature OK)` (lower 5 bits `(id & 0x1F) == 0x1E`, commonly `0x3E`).
   - **No** `WARN: CONFIG1 readback mismatch` line (confirms `0x96` locked 250 SPS).
3. If `ID=0x00` or `0xFF`, verify common `GND` (`J1.22` → `J3.4`), `JP24 = 3.3V`, `J3` pin order, and isolate/reset the MMB0 `TMS320VC5507` DSP (hold `S3 RESET` or disconnect daughterboard from `MMB0 J4` if contention persists).
4. Inspect `DATA:<ms>,<loff_ok>,<ch1>,<ch2>,...` streaming at ~250 lines/second with a clean **1 Hz alternating square wave** on `CH1` and `CH2`.
5. Only after passing steps 2–4, flash **`esp32s3_mode1_usb`** (USB bridge) or **`esp32s3_mode2_wifi`** (battery Wi-Fi).

---

## 2. Safety Protocol (IEC 60601-1)

| Setup | Power Configuration | Human Contact Allowed? | Mandatory Controls |
| :--- | :--- | :--- | :--- |
| **Benchtop / `1 Hz` Self-Test** | MMB0 `DC_IN` (`6V DC` wall adapter) + ESP32-S3 `UART` USB (PC). Separate supplies, `GND`↔`DGND` connected, **NO `3V3`/`5V` bridge**. | **NO — strictly zero skin contact.** | Electrodes unplugged or on a dummy simulator only. Keep MMB0 USB unplugged. |
| **Mode 1 — Tethered USB Live** | PC USB **through certified medical-grade `2× MOPP` USB isolator** (`4000 VAC`, `~8 mm` creepage at `250 VAC`). | Only after passing `SAF-01`–`SAF-08` & IRB/ethics approval. | `10–47 kΩ` series resistors on every electrode lead; Type BF leakage limits (`≤ 100 µA` normal, `≤ 500 µA` single-fault). Never use a non-isolated mains-powered laptop/PC during skin contact. |
| **Mode 2 — Untethered Battery Wi-Fi** | **External `5V` battery pack only** (zero pass-through charging, no grounded scope probes). | Only after passing `SAF-01`–`SAF-08` & IRB/ethics approval. | `10–47 kΩ` series resistors on every electrode lead; Type BF leakage limits; disconnect battery charger completely before placing electrodes. |

### Immediate Stop Rules
Stop immediately and disconnect electrode leads if:
- Any cable, barrel jack, USB isolator, or board becomes warm or emits odor.
- Any participant reports tingling, skin irritation, dizziness, or discomfort.
- A non-isolated mains adapter or charger is accidentally plugged in during contact.
- Persistent lead-off warning cannot be resolved after re-prepping the skin.

---

## 3. Signal Acquisition Step-by-Step SOP

### Step 1 — Skin Preparation (Target Impedance `< 10 kΩ`)
1. Identify the 5 electrode sites (keep gel well away from eyelids/eyes).
2. Gently rub each site with a small pea-sized amount of **Nuprep** exfoliating gel for 5–10 seconds (do not break skin).
3. Wipe thoroughly with a **70% IPA** alcohol swab and allow the skin to air-dry completely (or pat with dry sterile gauze) so adhesive rings bond firmly.

### Step 2 — Exact 5-Electrode Placement (Matched to Your Header Colors)
| Header Pin (Your Photo) | Plugged Wire Color | Channel | Placement Site |
| :--- | :--- | :--- | :--- |
| `J6 · CH1+` (`R95`) | **Red** | `CH1+` (`H-EOG`) | Right outer canthus (~1 cm lateral to outer corner of right eye) |
| `J6 · CH1−` (`R94`) | **Black** | `CH1−` (`H-EOG`) | Left outer canthus (~1 cm lateral to outer corner of left eye) |
| `J6 · CH2+` (`R93`) | **Yellow** | `CH2+` (`V-EOG`) | Supra-orbital (centered above right eye/eyebrow ridge) |
| `J6 · CH2−` (`R92`) | **White** | `CH2−` (`V-EOG`) | Infra-orbital (centered below right eye lower lid, above cheekbone) |
| `JP25 · BIAS` (middle col) | **Green** | `BIAS` (RLD/Ref) | Neutral bony site: right/left mastoid behind ear, earlobe, or center forehead |
| `CH3–CH8` | *None* | *Powered down* | Leave completely unconnected (`0x81` power-down & input shorted in firmware) |

*(Differential polarity note: swapping `+`/`−` on a channel simply inverts waveform sign without harming hardware.)*

### Step 3 — Live Preview, Lead-Off Verification & Timed Recording (2-Terminal Workflow)
1. Start **only 2 terminals**: backend (`uvicorn app.main:asgi_app --host 0.0.0.0 --port 8000`) and frontend (`npm run dev`). No 3rd bridge terminal is required.
2. Open `http://localhost:3000/` and choose your operating mode:
   - **Mode 1 USB (2× MOPP):** Pick your ESP32-S3 COM port (e.g. `COM8`, flagged `ESP32/CP210x`) and click **`Connect USB`**.
   - **Mode 2 Battery Wi-Fi:** Copy the auto-detected LAN WebSocket URL shown in the Wi-Fi receiver panel into your Mode 2 ESP32-S3 firmware, unplug USB, power from the external 5 V battery pack, and wait for **`Wi-Fi Device Connected`**.
3. While in **Preview mode**, confirm the **Lead-off status** card switches from **`Waiting`** / **`Check prep`** to **`Impedance ok`** with **no** amber `Electrode lead-off warning` banner. Live preview writes **zero** rows to SQLite and creates **zero** disease alerts/reports.
4. Keep **baseline drift `< 500 µV`** and **post-denoising SNR `≥ 6.0 dB`**.
5. Select (or quick-create) a patient, choose a duration pill (**`30s`**, **`1 min`**, **`2 min`**, **`3 min`**, or **`4 min`**), and click **`Start recording`**. Recording stops automatically when the timer expires (or click **`Stop recording`** early):
   - `< 60 s` (including `30s` quick bench checks) is flagged `too_short`; `60–240 s` is flagged `valid`.
   - Ask the subject to sit comfortably upright, relax jaw/neck/shoulders (reduces EMG muscle contamination), keep head still, and perform calm natural blinks / requested gaze fixations.
6. After recording finishes, click **`View full waveform`** (`/patients`) or **`Run full analysis`** (`/analysis`), click **`Analyze full session & save report`**, and export/print the single clean PDF report from **`/reports`**.

### Step 4 — Minimizing `50 Hz` (or `60 Hz`) Mains Interference
- Set `EOG_NOTCH_HZ=50` (India/EU/UK/Asia) or `EOG_NOTCH_HZ=60` (Americas) in the backend environment so `CausalEogPrefilter` notches the exact local mains frequency (`0.5–40 Hz` bandpass + notch `Q=30.0`, zero lookahead) before `TwoStageDenoiser`.
- Twist or route `CH1±`/`CH2±` leads neatly together to shrink inductive loop area.
- Move AC laptop bricks, fluorescent ballasts, and phone chargers at least 1 m away from the subject and front-end board.

---

## 4. Complete Frontend Manual (Strictly 4 Pages)

### Global Sidebar & Top Header (All Pages)
- **Navigation links (`Workbench`):** `Dashboard` (`/`), `Patients` (`/patients`), `Analysis` (`/analysis`), `Reports` (`/reports`, showing saved full-session report count).
- **Prototype kit notice:** Permanent disclaimer noting the TI `ADS1299EEGFE-PDK + MMB0` kit is not IEC 60601-1 certified, plus live `Rate` (`250 SPS · 0x96`), `Channels` (`CH1 H · CH2 V`), and `Runtime` (`cuda`/`cpu`/`offline`).
- **Top header badges:** `CH1 H-EOG`, `CH2 V-EOG`, `CH3–8 PD (0x81)`, active operating mode (`Mode 1 · 2× MOPP USB` or `Mode 2 · 5V Battery Wi-Fi`), and live link state (`Disconnected`, `Backend online · waiting`, `Live ADS1299 stream`).

### Page 1 — Dashboard (`/`) — Direct Hardware Control & Live Preview
- **Mode switch (`Mode 1 USB (2× MOPP)` / `Mode 2 Battery Wi-Fi`):** Calls `POST /api/v1/acquisition/mode`. Switching to Wi-Fi automatically disconnects any active USB serial handle and rejects USB packets.
- **Mode 1 USB panel:** Inline COM port selector (`GET /api/v1/acquisition/usb/ports`), `Refresh`, **`Connect USB`** / **`Disconnect`**, live frame/epoch counter, and 2× MOPP isolator notice. Uses safe Windows CP210x `DTR=False, RTS=False` open semantics so the ESP32-S3 never resets or halts.
- **Mode 2 Battery Wi-Fi panel:** Auto-detected host LAN WebSocket URL with copy button, `Session room` input, live Wi-Fi device badge, and battery-only IEC 60601-1 checklist.
- **Timed recording control bar:** Patient selector + inline **`+ New patient`**, duration pills (`30s`, `1 min`, `2 min`, `3 min`, `4 min`), **`Start recording`** / **`Stop recording`**, live countdown progress bar, and completion banner linking to `/patients?session=<id>` and `/analysis?session=<id>`.
- **4 Signal-Quality Stat Cards:** `Post-denoising SNR`, `Baseline drift`, `Sampling lock` (`250 SPS · CONFIG1=0x96 · G=12×`), and `Lead-off status`.
- **Live 2-channel EOG waveform preview:** `Raw`, `Denoised`, `Rectified`, and `Pause/Resume` toggles. Per-epoch disease classifier cards and live alert spam are intentionally omitted from `/` — classification runs once over the complete recorded session on `/analysis`.

### Page 2 — Patients (`/patients`) — Unified Patient & Recording Library
- **Search, duration & SNR filters**, **Register patient**, **`New 250 SPS session`**, **`Opt out`**, and cascading **`Delete`** (removes all epochs, inferences, audits, alerts, and saved `session_reports` rows).
- **Sessions table actions:** **`Waveform`** (opens the full-window interactive zoomable waveform viewer inline with mouse-wheel zoom, drag pan, minimap scrubber, and crosshair readout), **`Monitor`**, **`Complete`**, **`Analyze`**, and **`CSV` / `NPZ` / `JSON`** exports.

### Page 3 — Analysis (`/analysis`) — Full-Session Analysis & Feature Extraction
- **Recorded session selector** + **Full-window interactive zoomable waveform** (`Raw` / `Denoised`, zoom `+`/`-`/`Reset`, drag pan, minimap scrubber, `mm:ss.ms` & `µV` crosshair).
- **`Analyze full session & save report` button:** Calls `POST /api/v1/sessions/{id}/analyze-full`, decrypting every epoch, running causal `0.5–40 Hz` + `50/60 Hz` notch → `TwoStageDenoiser` → 4 binary classifiers (`PD`, `AD`, `MS`, `ALS`) across valid epochs, computing full-window blink/saccade/RMS/peak-to-peak features, and upserting **one** clean `SessionReport`.
- **4 Disease cards** (probability %, confidence %, epoch range, Gate 2 status, and model provenance badge) + **Extracted full-window EOG features** grid + **`View in Reports`** link.

### Page 4 — Reports (`/reports`) — Saved Full-Session Clinical Reports & PDF Export
- Clean list of saved full-session reports (1 entry per analyzed session — zero per-epoch spam).
- Detail card displays patient/session metadata, IEC 60601-1 notice, **4-branch screening table**, **Extracted EOG features** grid, clinical summary, clinician review outcome + optional notes, **`Download PDF`** (`GET /api/v1/reports/{id}/pdf` — crisp A4 PDF with embedded 2-channel waveform plot), **`Print report`** (`@media print` clean white paper layout), and **`Delete`**.

---

## 5. Interpreting Metrics & Verification States

- **`snr_db`:** Post-denoising signal-to-noise ratio. Floor is **`6.0 dB`**; values below fail Gate 2 quality audit and trigger `reprep_recommended`.
- **`baseline_drift_uv`:** Absolute slow baseline wander in microvolts. Gate 2 ceiling is **`500 µV`**; high drift signals poor contact, sweat, or electrode motion.
- **`saliency_peak_range`:** `[start_idx, end_idx]` sample steps inside the epoch where the Attention layer concentrated most strongly.
- **Two-Stage Clinical Verification Loop:**
  - Single-pass streaming epochs can only emit **`routine`** or **`provisional_alert`** (`gate1_provisional`) — **never** `confirmed`.
  - **`confirmed`** requires a second clean epoch passing all 3 Gate 2 checks: (1) quality audit (`SNR ≥ 6 dB`, `drift ≤ 500 µV`, `lead_off_ok`, no stage-2 artifact), (2) temporal consistency (same disease + saliency focus `≥ 0.05`), and (3) re-inference `probability ≥ threshold_confirm`.
  - **`suppressed`** means quality failed on Gate 2 (re-prep skin advised); **`downgraded`** means the signal did not repeat consistently.
