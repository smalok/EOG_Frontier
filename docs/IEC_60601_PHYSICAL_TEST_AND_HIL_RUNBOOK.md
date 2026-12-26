# Physical IEC 60601-1 Bench Safety Tests & TI ADS1299 HIL Verification Runbook

**Document Status:** Authoritative Bench Execution Procedure — Prototype Evaluation  
**Applies To:** TI ADS1299EEGFE-PDK (stacked on MMB0) + External 5V Battery + ESP32-S3-N16R8 + FastAPI/Socket.IO Backend  
**Companion Doc:** [`IEC_60601_SAFETY_BOUNDARIES.md`](IEC_60601_SAFETY_BOUNDARIES.md)

> **Stop Rule:** Do **not** attach electrodes to any human subject until every **Part A (Physical Safety)** test passes on calibrated test equipment **and** institutional IRB approval is on file. Use saline phantoms or precision differential function generators for all Part B Hardware-in-the-Loop (HIL) tests.

---

## Part A — Physical IEC 60601-1 Safety Test Procedure

### A.1 Required Calibrated Test Equipment
- Calibrated medical electrical safety analyzer (e.g., Fluke Biomedical ESA612/ESA620 or equivalent supporting IEC 60601-1 Type BF)
- Dielectric withstand (hipot) tester rated to **>= 4000 VAC** (for isolator barrier verification **only** — never connected to live silicon I/O)
- Calibrated digital multimeter (resistance, DC voltage, continuity, microampere current)
- Vernier calipers (creepage/clearance verification)
- Variable differential mV/µV function generator or precision resistor-divider test fixture

### A.2 Test Matrix (Record Actual Measured Values)

| Test ID | Test Item | Procedure | IEC 60601-1 Limit / Criterion | Measured | Pass/Fail |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **SAF-01** | **Series patient-protection resistors** | Power off. Measure resistance from each electrode snap (`CH1+`, `CH1-`, `CH2+`, `CH2-`, `SRB1/SRB2` bias/ref) to the corresponding ADS1299 analog input pin. | **10 kΩ – 47 kΩ** on every lead | `____ kΩ` | `[ ]` |
| **SAF-02** | **ESD/TVS clamping & RFI filter continuity** | Inspect schematic & diode-test TVS clamps and RC RFI filters before ADS1299 inputs. Verify zero shorts to `AVDD`/`AVSS` and low reverse leakage. | Intact, no short, low-leakage part | `________` | `[ ]` |
| **SAF-03** | **Battery over-current protection** | Inspect external 5V battery pack rail for inline fuse or resettable PTC. Verify nominal `AVDD` `4.75–5.25 V` and `DVDD` `1.8–3.6 V` under load. | Fuse/PTC present; rails within spec | `____ V` | `[ ]` |
| **SAF-04** | **Mode 1 — 2× MOPP USB isolator barrier** | Disconnect patient leads & electronics behind isolator. Verify datasheet/cert rating and measure physical creepage/clearance across the isolation barrier. Perform dielectric withstand per isolator spec if qualified. | **4000 VAC** withstand; **~8 mm** creepage @ 250 VAC working voltage | `____ mm` | `[ ]` |
| **SAF-05** | **Mode 2 — Zero pass-through charging** | Confirm external 5V battery pack has **no** USB charger attached, **no** wall-wart connected to MMB0, and **no** grounded oscilloscope probe/UART adapter attached. Confirm no continuity from battery output reference to AC mains earth. | Open circuit to mains earth (`> 10 MΩ`) | `____ MΩ` | `[ ]` |
| **SAF-06** | **Type BF patient leakage — Normal condition** | Using safety analyzer in **Type BF** mode, measure earth leakage, touch/enclosure current, patient leakage, and patient auxiliary current across normal polarity & reverse polarity. | **≤ 100 µA** (normal condition) | `____ µA` | `[ ]` |
| **SAF-07** | **Type BF patient leakage — Single-fault** | Repeat SAF-06 under each single-fault condition: (a) open earth, (b) open neutral, (c) single insulation fault, (d) mains voltage on applied part (F-type test — perform ONLY with safety analyzer jig and approved lab safety officer). | **≤ 500 µA** (single-fault condition) | `____ µA` | `[ ]` |
| **SAF-08** | **Mechanical / enclosure strain & dry check** | Verify cables cannot pull bare wires loose, no exposed mains/battery terminals, and no condensation/conductive gel bridging input pads. | Secure strain relief, clean barrier | `________` | `[ ]` |

> **Local Bench Note:** Local SQLite stores EOG signal payloads as portable plaintext UTF-8 JSON (`encrypted_at_rest: false`) — no external KMS or encryption key file is required for local bench testing. Production clinical deployments must add encryption at rest (KMS), TLS/WSS, and OIDC/MFA.

---

## Part B — TI ADS1299-MMB0 + ESP32-S3-N16R8 HIL Verification Runbook

### B.1 Pre-Flight Wiring & Continuity Check (Power Off)
Verify exact pin continuity between **ADS1299-MMB0** and **ESP32-S3-N16R8**:

| ADS1299 Signal | ESP32-S3 Pin | Expected Continuity | Verified |
| :--- | :--- | :--- | :--- |
| `SCLK` | `GPIO 12` | `< 1 Ω`, no adjacent short | `[ ]` |
| `DIN (MOSI)` | `GPIO 11` | `< 1 Ω`, no adjacent short | `[ ]` |
| `DOUT (MISO)` | `GPIO 13` | `< 1 Ω`, no adjacent short | `[ ]` |
| `CS` | `GPIO 10` | `< 1 Ω`, no adjacent short | `[ ]` |
| `START` | `GPIO 14` | `< 1 Ω`, no adjacent short | `[ ]` |
| `PWDN / RESET` | `GPIO 21` | `< 1 Ω`, no adjacent short | `[ ]` |
| `DRDY` | `GPIO 15` | `< 1 Ω`, no adjacent short | `[ ]` |
| `LED_CARDIAC` | `GPIO 2` | Red LED w/ current-limit resistor | `[ ]` |
| `LED_LOFF` | `GPIO 4` | Indicator LED w/ resistor | `[ ]` |

### B.2 Step 1 — 1 Hz Internal Square-Wave Self-Test (`esp32s3_selftest_1hz`)
1. Connect **Mode 1** through the certified **2× MOPP USB isolator** (no electrodes attached).
2. Flash self-test firmware:
   ```powershell
   pio run -d firmware/esp32s3_ads1299 -e esp32s3_selftest_1hz -t upload
   pio device monitor -d firmware/esp32s3_ads1299 -b 115200
   ```
3. **Pass criteria:**
   - Startup banner prints `sps=250 (CONFIG1=0x96) | self_test=1`.
   - `CH1` and `CH2` output a clean **1 Hz square wave** (250 samples per full period: ~125 high, ~125 low) at Gain `12×` (`CONFIG2=0xD0`, `CHxSET=0x55`) with symmetric positive and negative counts (confirms 24-bit sign extension `if (raw & 0x800000) raw |= 0xFF000000;`).
   - `CH3–CH8` (`CHxSET=0x81` powered down / shorted) remain near zero noise floor with zero cross-coupling.

### B.3 Step 2 — Synthetic EOG Injection & 250 SPS Timing Check (`esp32s3_mode1_usb`)
1. Flash production Mode 1 build:
   ```powershell
   pio run -d firmware/esp32s3_ads1299 -e esp32s3_mode1_usb -t upload
   ```
2. Inject a **0.5–2.0 Hz, ±150 µV** differential sine/step waveform from the precision generator through the `10–47 kΩ` series resistors into `CH1` (`H-EOG`) and `CH2` (`V-EOG`) with `SRB1/SRB2` tied to generator common.
3. **Pass criteria:**
   - Average `DRDY` inter-frame period = **4000 µs ± 2% (`250 SPS ± 5 SPS`)** measured over >= 1000 frames (4 s) with zero dropped `DATA:` CSV lines.
   - Negative half-cycle produces negative `int32_t` counts (never jumps to `+16,777,215` range).
   - Capture one raw 27-byte hex frame and verify via backend API:
     ```powershell
     Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/api/v1/telemetry/decode-frame `
       -ContentType "application/json" `
       -Body '{"hex_frame":"<54-hex-chars>","sample_rate_sps":250,"gain":12}'
     ```
     Confirm `byte_length == 27`, `lead_off_ok == true`, and `h_eog_uv` / `v_eog_uv` match injected amplitude within ±5%.

### B.4 Step 3 — Lead-Off Fault Injection
1. While streaming `esp32s3_mode1_usb`, open one lead (`CH1+` or `CH2-`).
2. **Pass criteria:**
   - Serial CSV `<loff_ok>` flips from `1` to `0`.
   - `PIN_LED_LOFF` (`GPIO 4`) illuminates immediately.
   - Sending the frame to `raw_ads1299_packet` over Socket.IO triggers `lead_off_warning` listing the affected channel (`CH1` or `CH2`) and `raw_frame_decoded` with `lead_off_ok: false`.

### B.5 Step 4 — Strict 250 SPS Lock vs Optional 500 SPS Bench Build
1. Verify backend rejects 500 SPS with HTTP `422` when `ALLOW_BENCH_500SPS=false`:
   ```powershell
   curl.exe -s -o NUL -w "%{http_code}" -X POST http://127.0.0.1:8000/api/v1/telemetry/decode-frame `
     -H "Content-Type: application/json" -d "{\"hex_frame\":\"<54-hex-chars>\",\"sample_rate_sps\":500}"
   ```
   Expected: `422`.
2. Optional bench test ONLY: compile `pio run -d firmware/esp32s3_ads1299 -e esp32s3_bench_500sps` and confirm `#pragma message: WARNING: EOG_BENCH_500SPS=1 enabled` appears. Do **not** deploy this build for production screening.

### B.6 Step 5 — Mode 2 Untethered Battery-Only Wi-Fi Check (`esp32s3_mode2_wifi`)
1. Inject local Wi-Fi SSID/password and backend IP via untracked build flags (never commit secrets), flash `esp32s3_mode2_wifi`, disconnect USB, and power strictly from the external 5V battery pack.
2. Verify backend receives 25-frame batches, emits `waveform_update` + `screening_update`, and that unplugging the Wi-Fi AP still keeps `PIN_LED_LOFF` reactive offline.

### B.7 Step 6 — End-to-End Acceptance Sign-Off

| Check | Operator | Date | Result |
| :--- | :--- | :--- | :--- |
| All Part A physical tests (`SAF-01`..`SAF-08`) passed | `____________` | `____-__-__` | `[ ]` |
| `esp32s3_selftest_1hz` 1 Hz square wave & CH3–8 shorted floor verified | `____________` | `____-__-__` | `[ ]` |
| 250 SPS `DRDY` timing & 24-bit sign extension verified | `____________` | `____-__-__` | `[ ]` |
| Lead-off fault injection (`GPIO 4` LED + Socket.IO `lead_off_warning`) verified | `____________` | `____-__-__` | `[ ]` |
| Backend HTTP `422` rejection on 500 SPS verified | `____________` | `____-__-__` | `[ ]` |
| Live Playwright E2E suite passed against `uvicorn` + Next.js | `____________` | `____-__-__` | `[ ]` |
| IRB approval on file prior to any human-subject contact | `____________` | `____-__-__` | `[ ]` |
