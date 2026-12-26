# Build and Learning Guide for Beginners: EOG Rural Telehealth System

**Document Type:** Step-by-Step Teacher & Faculty Guide (Zero-to-One)  
**Target File:** `Build_And_Learning_Guide_For_Beginners.md`  
**Reference Architecture:** TI ADS1299EEGFE-PDK (stacked on MMB0) + External 5V Battery + ESP32-S3-N16R8 Dual-Mode Controller  
**Safety Reference:** IEC 60601-1 Prototype Evaluation Guidelines  

> **Safety Disclaimer (Read Before Every Lab):**  
> Per Texas Instruments documentation, the **ADS1299EEGFE-PDK + MMB0** stack is an **engineering evaluation kit**, **NOT** a finished IEC 60601-1 certified medical device. It must **never** be used for direct clinical diagnosis or unmitigated human-subject recording without the mandatory safety mitigations in Section 2.

---

## How to Use This Guide as a Teacher / Faculty Member

Each section is organized into:
1. **First-Principles Concept** — Explain *why* a component or line of code exists before asking students to wire or run it.
2. **Hands-On Step** — Exact pin connections, code blocks, or lab protocol.
3. **Checkpoint Question** — Quick verbal check to confirm students understand the concept before moving on.

**Recommended Lab Pacing:**
- **Session 1 (2 hrs):** Big picture, electrical safety, and hardware wiring (Sections 1–3).
- **Session 2 (2 hrs):** Skin preparation, electrodes, and firmware walkthrough (Sections 4–5).
- **Session 3 (2 hrs):** Signal conditioning, two-stage denoising, and AI inference (Sections 6–7).
- **Session 4 (1 hr):** Troubleshooting, validation, and ethics review (Section 8).

---

## 1. The Big Picture: What Are We Building?

### First-Principles Concept
Your eyes act like tiny **batteries** (biological dipoles): the front of the eye (cornea) is slightly more positive than the back (retina). When your eyes move left, right, up, or down, the electric field around your face shifts by microvolts (µV) to millivolts (mV). Measuring those tiny voltage changes with skin electrodes is called **Electrooculography (EOG)**.

Because neurodegenerative diseases affect how the brain controls eye movements, EOG patterns carry useful screening signals:
- **Parkinson's Disease (PD):** Short, undershooting eye jumps (hypometric saccades) and slowed movement velocity.
- **Alzheimer's Disease (AD):** Higher error rates in antisaccade tasks and delayed gaze-shift timing.
- **Multiple Sclerosis (MS):** Disconjugate gaze, involuntary oscillations (nystagmus), and slowed inward eye movement.
- **Amyotrophic Lateral Sclerosis (ALS):** Progressive slowing and fatigue-induced decay in eye-movement velocity.

### System Block Diagram (End-to-End Flow)
```text
[Patient Face: Ag/AgCl Electrodes]
   │  (microvolt analog signal + 10–47 kΩ safety resistors)
   ▼
[TI ADS1299-MMB0 AFE Stack]
   │  (amplifies & digitizes to 24-bit numbers via delta-sigma ADC)
   ▼  (SPI Bus: SCLK, MISO, MOSI, CS, DRDY, START, PWDN)
[ESP32-S3-N16R8 Dual-Mode Controller]
   │  (Mode 1: 2× MOPP Isolated USB  |  Mode 2: Battery-Only Wi-Fi/BLE)
   ▼
[Backend: Python FastAPI + Socket.IO + PostgreSQL]
   │  (Stage 1 AutoEncoder → Stage 2 Wavelet Neural Net)
   ▼
[4 Parallel Binary Classifiers: EEGNet + BiLSTM + Attention]
   │  (PD, AD, MS, ALS probability scores)
   ▼
[Two-Stage Clinical Verification Loop → Clinician Dashboard]
```

> **Checkpoint Question:** Why can't we plug the eye electrodes directly into a standard ESP32 analog pin?  
> *Answer:* Biopotential signals are tiny (µV–mV) and buried in 50/60 Hz room noise. The ESP32's built-in 12-bit ADC is too noisy and lacks the ultra-high input impedance (~1000 MΩ), integrated low-noise Programmable Gain Amplifier (PGA), and –110 dB Common-Mode Rejection Ratio (CMRR) that the TI ADS1299 provides.

---

## 2. Electrical Safety First (IEC 60601-1 Rules)

### First-Principles Concept
Whenever conductive electrodes touch human skin, **you are connecting a person to an electrical circuit**. If a wall-powered laptop or charger has a fault, AC mains current could flow through the USB ground straight into the student or patient.

### The Two Approved Operating Modes
| Mode | Topology | When to Use | Mandatory Safety Rule |
| :--- | :--- | :--- | :--- |
| **Mode 1: Tethered USB Bridge** | ADS1299-MMB0 ↔ ESP32-S3 ↔ **2× MOPP USB Isolator** ↔ Laptop | Benchtop debugging, calibration, raw packet logging | **Mandatory:** Certified medical-grade **2× MOPP USB isolator** (4000 VAC dielectric withstand, ~8 mm creepage). Never plug non-isolated USB into a mains-powered PC while electrodes touch skin. |
| **Mode 2: Untethered Wireless** | ADS1299-MMB0 ↔ ESP32-S3 (**external 5V battery only**) ↔ Wi-Fi/BLE | Rural screening & human-subject EOG recording | **Battery only:** Zero pass-through charging, no mains wall-wart, no grounded oscilloscope probes attached. |

### Mandatory Hardware Protection Checklist
- **Type BF (Body Floating) Limits:** Leakage current must stay **≤ 100 µA (normal)** and **≤ 500 µA (single-fault)**.
- **Series Patient-Protection Resistors:** Place **10–47 kΩ** current-limiting resistors on every electrode lead.
- **ESD/RFI Hardening:** Add low-leakage ESD/TVS clamping diodes and RFI filtering before the ADS1299 analog inputs.
- **Over-Current Protection:** Add a fuse or PTC on the external 5V battery rail.

> **Checkpoint Question:** Why is a phone power bank *while plugged into the wall* unsafe during EOG recording?  
> *Answer:* Pass-through charging creates a conductive path back to AC mains earth, breaking floating isolation.

---

## 3. Step-by-Step Hardware Wiring (ADS1299-MMB0 ↔ ESP32-S3-N16R8)

### First-Principles Concept: What Is SPI?
The ADS1299 chip speaks **SPI (Serial Peripheral Interface)**, a fast digital protocol where the **ESP32-S3 is the Master** (controller) and the **ADS1299 is the Slave** (sensor):
- **SCLK (Serial Clock):** The heartbeat/metronome driven by the ESP32 so both chips agree on *when* to read each bit.
- **MOSI / DIN (Master Out, Slave In):** Commands sent *from* ESP32 *to* ADS1299 (e.g., "stop streaming").
- **MISO / DOUT (Master In, Slave Out):** 24-bit digitized eye-signal data flowing *from* ADS1299 *to* ESP32.
- **CS (Chip Select, Active Low):** Pulling CS LOW wakes up the ADS1299 to listen; pulling CS HIGH ignores it.

Three extra control wires manage timing and power:
- **DRDY (Data Ready, Active Low):** The ADS1299 pulls this pin LOW to tell the ESP32, *"A brand-new sample is ready to read!"*
- **START:** Pulling START HIGH tells the ADS1299 to begin analog-to-digital conversions.
- **PWDN / RESET:** Hardware reset/power-down control to cleanly wake up or reboot the ADS1299.

### Verified Pinout Interconnect Table
| ADS1299-MMB0 Signal | ESP32-S3-N16R8 Pin | Direction | Function / Notes |
| :--- | :--- | :--- | :--- |
| `SCLK` | `GPIO 12` | ESP32 → ADS1299 | SPI Clock (set to 4 MHz in firmware; max 20 MHz) |
| `DIN (MOSI)` | `GPIO 11` | ESP32 → ADS1299 | Commands to ADS1299 |
| `DOUT (MISO)` | `GPIO 13` | ADS1299 → ESP32 | 24-bit ADC data stream |
| `CS` | `GPIO 10` | ESP32 → ADS1299 | Chip Select (Active LOW) |
| `START` | `GPIO 14` | ESP32 → ADS1299 | Conversion Start Control |
| `PWDN / RESET` | `GPIO 21` | ESP32 → ADS1299 | Hardware Reset / Power Down |
| `DRDY` | `GPIO 15` | ADS1299 → ESP32 | Data Ready Signal (Active LOW) |
| `AVDD / DVDD` | `5V / 3.3V Regulated` | Power Rail | Isolated DC supply from external 5V battery pack |
| `GND` | `GND` | Common Reference | Shared digital/power reference between boards |

### Key ADS1299 Specifications Students Should Know
- **8 simultaneous-sampling 24-bit ΔΣ ADCs** (all channels freeze and measure at the exact same instant).
- **PGA Gains:** 1, 2, 4, 6, 8, 12, or 24.
- **Input-Referred Noise:** ~1.0 µVpp (0.01–70 Hz, Gain = 24).
- **CMRR:** –110 dB typical at 50/60 Hz (rejects room power-line hum).
- **Output Data Rate (ODR):** 250 SPS to 16 kSPS.

> **Checkpoint Question:** Which pin tells the ESP32-S3 that a new sample is ready so we don't read garbage or duplicate bytes?  
> *Answer:* `DRDY` (GPIO 15), which goes LOW when fresh conversion data is ready.

---

## 4. Channel Allocation & Clinical Skin Preparation (SOP)

### First-Principles Concept
Our production neurodegenerative screening pipeline is **strictly locked to 2 differential EOG channels**:
- **CH1 (H-EOG — Horizontal EOG):** Measures left/right eye movement (electrodes placed near the outer canthus of each eye).
- **CH2 (V-EOG — Vertical EOG):** Measures up/down eye movement and blinks (electrodes placed above and below one eye).
- **CH3–CH8:** Powered down / disabled in production firmware to minimize crosstalk, power draw, and wireless bandwidth.
- **Bias Drive / Common Reference (`SRB1/SRB2`):** Connected to a neutral, bony site (mastoid behind the ear or earlobe) to stabilize the body's common-mode voltage and maximize 50/60 Hz noise rejection.

### Step-by-Step Skin Prep Protocol (Why Impedance Matters)
Dry, dead skin (the *stratum corneum*) acts like an electrical insulator. High skin-electrode impedance turns tiny ambient room fields into huge 50/60 Hz noise.
1. **Exfoliate:** Apply conductive skin prep gel (e.g., Nuprep) to remove dead skin cells.
2. **Abrasive Rub:** Gently rub the target site to clear surface debris and improve ion-to-electron conversion.
3. **Chemical Clean:** Wipe with **70% Isopropyl Alcohol** to remove residual skin oils; let dry completely before placing Ag/AgCl wet electrodes.
4. **Impedance Verification:** Use the ADS1299's built-in **lead-off detection** to confirm solid contact before recording.
5. **Valid Acquisition Window:** Record **1 to 4 minutes** continuously (under 1 minute lacks enough saccades/fixations; over 4 minutes risks eye fatigue).

---

## 5. Firmware Walkthrough: Line-by-Line from First Principles

Reference file: `ADS1299_ESP32S3_DualMode_Firmware.ino`

### Step 5.1: Pin Definitions & Timing Setup
```cpp
const int PIN_SCLK  = 12;
const int PIN_MISO  = 13;
const int PIN_MOSI  = 11;
const int PIN_CS    = 10;
const int PIN_DRDY  = 15;
const int PIN_START = 14;
const int PIN_PWDN  = 21;

const int SAMPLING_RATE_SPS = 500; // Note: 250 SPS (CONFIG1=0x96) for locked 2-ch EOG dataset alignment
unsigned long lastSampleMicros = 0;
const unsigned long sampleInterval = 1000000 / SAMPLING_RATE_SPS; // 2000 µs per sample at 500 SPS
```
- **Why `micros()`?** There are 1,000,000 microseconds in 1 second. At 500 SPS, one sample arrives every 2,000 µs. Using `micros()` instead of `delay()` keeps the ESP32 responsive and prevents timing drift.

### Step 5.2: `setup()` — Waking Up the ADS1299 Safely
```cpp
// 1. Set pin directions & safe idle states
pinMode(PIN_CS, OUTPUT);
pinMode(PIN_DRDY, INPUT);
pinMode(PIN_START, OUTPUT);
pinMode(PIN_PWDN, OUTPUT);
digitalWrite(PIN_CS, HIGH);    // Deselect chip initially
digitalWrite(PIN_PWDN, HIGH);  // Keep powered on
digitalWrite(PIN_START, LOW);  // Hold conversions stopped

// 2. Start SPI at 4 MHz
SPI.begin(PIN_SCLK, PIN_MISO, PIN_MOSI);
SPI.setFrequency(4000000);

// 3. Hardware reset pulse (minimum reset + wake delay)
digitalWrite(PIN_PWDN, LOW);
delay(10);
digitalWrite(PIN_PWDN, HIGH);
delay(500);

// 4. Send SDATAC (0x11) = "Stop Read Data Continuously"
digitalWrite(PIN_CS, LOW);
SPI.transfer(0x11);
digitalWrite(PIN_CS, HIGH);
delay(10);

// 5. Start conversions
digitalWrite(PIN_START, HIGH);
```
- **Why send `SDATAC` (`0x11`)?** On power-up, the ADS1299 defaults to continuous streaming mode. Sending `SDATAC` pauses that so the host can safely configure registers (such as `CONFIG1`, PGA gain, and powering down unused channels) before acquisition begins.

### Step 5.3: `loop()` — Reading 27 Bytes & 24-Bit Sign Extension
Every time `DRDY` goes LOW, the ADS1299 outputs **27 bytes**:
- **Bytes 0–2 (3 bytes):** 24-bit Status Word (contains lead-off flags and GPIO status).
- **Bytes 3–26 (24 bytes):** 8 channels × 3 bytes per channel (24-bit signed two's complement).

```cpp
if (digitalRead(PIN_DRDY) == LOW) {
  digitalWrite(PIN_CS, LOW);

  // Read 3 status bytes
  byte statusBytes[3];
  for (int i = 0; i < 3; i++) {
    statusBytes[i] = SPI.transfer(0x00);
  }

  // Read 8 channels (3 bytes each)
  int32_t channelData[8];
  for (int ch = 0; ch < 8; ch++) {
    byte b2 = SPI.transfer(0x00); // Most Significant Byte (MSB)
    byte b1 = SPI.transfer(0x00); // Middle Byte
    byte b0 = SPI.transfer(0x00); // Least Significant Byte (LSB)

    int32_t raw = ((int32_t)b2 << 16) | ((int32_t)b1 << 8) | b0;

    // Sign extension from 24-bit to 32-bit signed integer
    if (raw & 0x800000) {
      raw |= 0xFF000000;
    }
    channelData[ch] = raw;
  }

  digitalWrite(PIN_CS, HIGH);
}
```
- **Why Sign Extension?** The ADS1299 outputs a **24-bit signed number**, where bit 23 (`0x800000`) is the sign bit (`1` = negative voltage, `0` = positive voltage). Because C/C++ stores it in a **32-bit** `int32_t`, leaving bits 24–31 as zeros would turn negative numbers into huge positive numbers! Doing `raw |= 0xFF000000` copies the negative sign bit across the top byte so math stays exact.

### Step 5.4: Streaming & Offline Rural Fail-Safes
- **Mode 1 (USB Serial):** Prints CSV lines (`DATA:<millis>,<ch0>,...,<ch7>`) at **115200 baud+** for live waveform plotting (e.g., Serial Plotter / Chords Web).
- **Mode 2 (Wi-Fi Socket.IO / WebSockets):** Streams frames to the FastAPI backend with low latency.
- **Offline LED Fail-Safes:** If rural internet drops, the ESP32 still monitors **ADS1299 lead-off flags** (to alert health workers of loose electrodes) and performs local peak detection (e.g., Red LED bradycardia alert if R–R interval > 1.2 s on auxiliary cardiac channels).

---

## 6. Signal Conditioning: Turning Noisy Raw Data into Clean EOG

### First-Principles Concept
Hardware filters alone cannot remove *all* real-world artifacts. When a patient sweats, moves their head, or blinks, the waveform gets distorted. Our Python **FastAPI** backend runs a **Two-Stage Deep Learning Artifact Removal Pipeline**:

1. **Stage 1 — Adaptive AutoEncoder (Baseline Wander & Noise Suppression)**
   - *What it does:* Compresses the raw signal into a compact latent representation and reconstructs it.
   - *Why it works:* Slow DC drift, sweat/impedance changes, and random broadband noise do not follow the structured pattern of clean eye movements, so the AutoEncoder suppresses them while keeping real saccade shapes intact.
2. **Stage 2 — Wavelet-Based Neural Network (Blink & EMG Artifact Isolation)**
   - *What it does:* Uses multi-resolution **Wavelet Transforms (WT)** to split the signal into different time-frequency scales, then applies a learned neural gating/thresholding layer.
   - *Why it works:* Sudden eye blinks and high-frequency jaw/facial muscle (EMG) bursts are *non-stationary* (short spikes). Wavelets isolate exactly *when* and at *what frequency* they occur, removing the spike without blurring nearby eye movements.

*(Note: For auxiliary non-EOG EMG fatigue tracking, Full-Wave Rectification + MAV, RMS, Zero Crossings, PSD, MNF, and MDF are computed on a separate branch.)*

---

## 7. AI Inference: How the Models Screen for Disease

### First-Principles Concept: Why `EEGNet + BiLSTM + Attention`?
Instead of feeding raw data into one giant black-box network, every disease branch uses the same compact, interpretable 3-part architecture:
1. **EEGNet (Spatial–Spectral Feature Extractor):** Uses lightweight depthwise and separable convolutions to learn frequency filters and relationships between H-EOG and V-EOG without overfitting on small clinical datasets.
2. **BiLSTM (Bidirectional Long Short-Term Memory):** Reads the sequence of eye movements both *forward and backward in time* to capture velocity profiles, fixation durations, and fatigue decay.
3. **Attention Mechanism (Saliency & Trust):** Assigns higher weights to diagnostically important moments (like a slow saccade) and lower weights to quiet/noisy segments. Clinicians can *see* which part of the waveform triggered the score.

### Why Four Separate Binary Classifiers?
The conditioned signal fans out in parallel to four independent models:
- **Branch A:** PD vs. Control → `p_PD`
- **Branch B:** AD vs. Control → `p_AD`
- **Branch C:** MS vs. Control → `p_MS`
- **Branch D:** ALS vs. Control → `p_ALS`

Keeping them separate prevents **negative transfer** (where one disease's learning disrupts another's), allows independent class-imbalance handling, and lets each disease use its own optimal probability threshold.

### Two-Stage Clinical Verification Loop (No Single-Pass Alerts!)
```text
Gate 1: Model outputs probability p_i
  ├─ p_i < τ_initial,i  ──► Routine Continuous Monitoring
  └─ p_i >= τ_initial,i ──► Provisional Alert (NO clinician escalation yet)
                               │
Gate 2: Automated 3-Part Audit
  1. Signal Quality & Artifact Re-Audit (SNR, drift, impedance, Stage 1/2 flags)
  2. Temporal Consistency & Attention Saliency Check on a subsequent epoch
  3. Re-Inference Pass: compute p_i^(2) vs. τ_confirm,i
                               │
  ├─ Both gates pass    ──► Confirmed High-Confidence Alert + Saliency Evidence
  └─ Audit fails        ──► Suppressed / Downgraded + Prompt Electrode Re-Prep
```

---

## 8. Faculty Verification Checklist & Common Beginner Mistakes

### Lab Troubleshooting Table
| Symptom | Most Likely Cause | How to Fix |
| :--- | :--- | :--- |
| All channels read `0` or `-1` (`0xFFFFFF`) | Loose SPI wire, swapped `MISO`/`MOSI`, or `CS` not toggling | Verify `GPIO 12/13/11/10` continuity with a multimeter. |
| Huge 50/60 Hz sine wave dominating screen | Poor skin prep or detached Bias/REF electrode | Re-run Nuprep + 70% alcohol prep; verify mastoid/earlobe lead. |
| Negative eye deflections jump to huge positive spikes | Missing 24-bit sign extension | Ensure `if (raw & 0x800000) raw \|= 0xFF000000;` is present. |
| Data freezes after startup | `DRDY` not connected or stuck HIGH | Verify `GPIO 15` wiring and that `START` (`GPIO 14`) is HIGH. |
| Unstable baseline wandering off-screen | Electrode drying out or patient moving | Replace dried Ag/AgCl wet electrodes; check 10–47 kΩ resistors. |

### Privacy & Ethics Reminder (Teach Every Cohort)
- Raw EOG/EEG/ECG/EMG waveforms are **biometric data** capable of re-identifying a person.
- Enforce **encryption in transit/at rest** and **access logging**.
- Strictly prohibit **secondary use** (e.g., insurance underwriting) and **auxiliary use** (e.g., combining with social media/browsing data).
- Always provide **patient opt-out and complete deletion** of both raw waveforms and derived model insights.

### Final Sign-Off Milestones for Students
- [ ] Student can explain why an external 5V battery + 2× MOPP USB isolator are mandatory.
- [ ] Student wired all 7 SPI/control pins + power rails correctly and verified continuity.
- [ ] Student performed Nuprep + 70% alcohol skin prep and verified lead-off status.
- [ ] Student ran the firmware and verified live serial CSV output with correct sign extension.
- [ ] Student can trace how raw EOG flows through Stage 1/2 denoising, `EEGNet + BiLSTM + Attention`, and Gate 1/2 verification.
