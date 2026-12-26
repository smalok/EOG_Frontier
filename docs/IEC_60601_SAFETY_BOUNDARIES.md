# IEC 60601-1 Evaluation Kit Safety Boundaries

**Document Status:** Authoritative Safety Boundary Specification — Prototype Evaluation  
**Target Stack:** TI ADS1299EEGFE-PDK (daughterboard stacked on MMB0 motherboard) + External 5V Battery + ESP32-S3-N16R8 Dual-Mode Controller  
**Reference Standard:** IEC 60601-1 (Medical Electrical Equipment — General Requirements for Basic Safety and Essential Performance) and ISO 14971 (Risk Management)

> **Mandatory Disclosure:** Per Texas Instruments documentation, the **ADS1299EEGFE-PDK + MMB0** evaluation kit is strictly an **engineering evaluation tool**, **NOT** an IEC 60601-1 certified medical device. It must **never** be used for direct clinical diagnosis, treatment decisions, or unmitigated human-subject recording.

---

## 1. Approved Operating Modes (Galvanic Isolation Boundary)

| Mode | Topology | Allowed Use | Hard Safety Boundary |
| :--- | :--- | :--- | :--- |
| **Mode 1: Tethered USB Bridge** | Electrodes → 10–47 kΩ + ESD/TVS → ADS1299-MMB0 → ESP32-S3 → **Certified 2× MOPP USB Isolator** → Laptop/PC | Benchtop debugging, 1 Hz self-test calibration (`CONFIG2=0xD0`), raw CSV packet logging at 115200+ baud | Certified medical-grade **2× MOPP USB isolator** (4000 VAC dielectric withstand, ~8 mm creepage at 250 VAC working voltage) is **mandatory**. Never attach non-isolated USB to a mains-powered computer while electrodes touch skin. |
| **Mode 2: Untethered Wireless** | Electrodes → 10–47 kΩ + ESD/TVS → ADS1299-MMB0 → ESP32-S3 (**external 5V battery only**) → Wi-Fi / BLE → Backend | Mobile rural evaluation & IRB-approved human-subject EOG screening | **Battery-only operation.** Zero pass-through charging, zero mains wall-wart on MMB0/ESP32-S3, zero grounded oscilloscope probes or UART adapters attached during subject contact. |

**Prohibited Configuration:** A phone power bank plugged into a wall charger while powering the stack breaks floating isolation and creates an earth/mains fault path through the patient.

---

## 2. Applied Part Classification & Leakage Current Limits

| Classification | Scope | Normal Condition Limit | Single-Fault Limit | Applies Here? |
| :--- | :--- | :--- | :--- | :--- |
| **Type BF (Body Floating)** | Non-invasive surface EOG, EEG, ECG, EMG electrodes | **≤ 100 µA** | **≤ 500 µA** | **YES — Mandatory** |
| **Type CF (Cardiac Floating)** | Direct invasive cardiac contact | ≤ 10 µA | ≤ 50 µA | No (surface electrodes only) |

---

## 3. Mandatory Hardware Input Protection & Power Rails

Before any human-subject skin contact (under IRB approval), hardware between the Ag/AgCl electrodes and the ADS1299-MMB0 evaluation board **must** include:
1. **Series Patient-Protection Resistors:** `10–47 kΩ` current-limiting resistors placed on every active electrode lead and reference/bias lead.
2. **ESD / TVS Clamping:** Low-leakage bidirectional ESD/TVS clamping diodes before ADS1299 analog inputs (keeps leakage well inside Type BF limits while protecting bare silicon).
3. **RFI Filtering:** Differential and common-mode RC filtering to suppress ambient radio-frequency pickup without degrading 250 SPS EOG bandwidth.
4. **Over-Current Protection:** Inline fuse or resettable PTC on the external 5V battery pack rail.
5. **Channel & Sampling Lock:** Production firmware locks `CH1 = H-EOG`, `CH2 = V-EOG` (`CHxSET = 0x50`, Gain 12×), powers down `CH3–CH8` (`CHxSET = 0x81`), and locks sampling strictly to **250 SPS (`CONFIG1 = 0x96`)**. Optional 500 SPS (`EOG_BENCH_500SPS=1`, `CONFIG1 = 0x95`) is strictly for non-clinical bench experiments.

---

## 4. Single-Fault Test Scenarios (Pre-Trial Gate)

Before any clinical trial, independent compliance testing must measure earth leakage, enclosure/touch current, patient leakage, and patient auxiliary current under normal **and** single-fault conditions:
- Open protective earth
- Open neutral conductor
- Single insulation failure
- Mains voltage on applied part (F-type test)

*This repository does **not** certify or execute electrical safety bench tests. For step-by-step physical bench test sheets, calibrated equipment lists, and the ADS1299 HIL verification procedure, see [`IEC_60601_PHYSICAL_TEST_AND_HIL_RUNBOOK.md`](IEC_60601_PHYSICAL_TEST_AND_HIL_RUNBOOK.md).*

---

## 5. Software vs. Hardware Safety Responsibility Matrix

| Safety Requirement | Enforced in Repo (Software/Firmware) | Requires External Hardware / Certification |
| :--- | :--- | :--- |
| 250 SPS production lock (`CONFIG1=0x96`) & optional `EOG_BENCH_500SPS` compile flag | Yes — firmware `#if`, backend `Literal[250]` / policy check | Verified clock timing on target PCB |
| 2-channel EOG lock (`CH3–CH8 = 0x81` powered down) | Yes — firmware register config + Pydantic validator | Verified analog crosstalk & impedance |
| 1 Hz internal square-wave self-test (`CONFIG2=0xD0`, `CHxSET=0x55`) | Yes — `esp32s3_selftest_1hz` env & UI toggle | Manual pre-session execution |
| Lead-off detection & skin-prep SOP (Nuprep + 70% IPA) | Yes — firmware LED + API/UI flags | Physical wet Ag/AgCl prep & skin impedance measurement |
| Offline cardiac alert (`R-R > 1.2 s` Red LED) | Stub hook in `main.cpp` (R-peak detector pending) | Validated ECG front-end & regulatory alarm class |
| 2× MOPP galvanic isolation (4000 VAC, ~8 mm creepage) | Mode selection & checklist disclosure only | Certified physical isolator / reinforced PCB barrier |
| Type BF leakage (≤ 100 µA / ≤ 500 µA) & single-fault testing | Documented only | Calibrated IEC 60601-1 electrical safety analyzer |
| Biometric privacy & confidentiality | Yes — contextual integrity, consent enforcement, audit logs, hard delete (local SQLite stores plaintext UTF-8 JSON; `encrypted_at_rest: false`) | Encryption at rest (KMS), TLS/WSS, OIDC/MFA for clinical deployment |
| Non-diagnostic alert confirmation | Yes — mandatory Gate 1 → Gate 2 3-part audit | Clinician sign-off & clinical validation trial |

---

## 6. Clinical Acquisition Protocol Boundaries
- **Skin Prep SOP:** (1) Exfoliate with conductive gel (e.g., Nuprep), (2) gentle abrasive rub to clear *stratum corneum*, (3) clean with **70% isopropyl alcohol** and let dry completely, (4) place Ag/AgCl electrodes with `SRB1/SRB2` bias reference on a neutral bony site (mastoid or earlobe), (5) verify ADS1299 lead-off status.
- **Valid Acquisition Window:** Strictly **1 to 4 minutes (60–240 s)** continuous recording. Shorter windows lack sufficient saccadic/fixation events; longer windows introduce ocular fatigue. Backend marks `< 60 s` as `too_short` and `> 240 s` as `too_long`.

---

## 7. Migration Path to Clinical Deployment
To move beyond benchtop evaluation into clinical trials or rural healthcare deployment:
1. Migrate off the **ADS1299EEGFE-PDK + MMB0** evaluation kit onto a **custom medical PCB** integrating ADS1299 + ESP32-S3-N16R8 with reinforced 2× MOPP isolation and verified creepage/clearance.
2. Produce a full **ISO 14971** risk management file and **IEC 62304** software lifecycle documentation.
3. Complete accredited **IEC 60601-1** basic safety / essential performance and **IEC 60601-1-2** EMC testing.
4. Obtain **IRB approval** and train/validate models on prospectively collected 2-channel H-EOG/V-EOG clinical cohorts (especially MS, which lacks a standalone public raw EOG benchmark).
