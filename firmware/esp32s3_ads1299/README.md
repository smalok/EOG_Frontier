# ESP32-S3-N16R8 + TI ADS1299-MMB0 Firmware

Dual-mode PlatformIO firmware skeleton for the **EOG Frontier** rural telehealth biopotential prototype (`CH1 = H-EOG`, `CH2 = V-EOG`, `CH3–CH8` powered down `0x81`, default **250 SPS** via `CONFIG1 = 0x96`).

> **Safety Disclaimer (Read Before Every Lab):**
> Per Texas Instruments documentation, the **ADS1299EEGFE-PDK + MMB0** stack is an **engineering evaluation kit**, **NOT** an IEC 60601-1 certified medical device. See [`../../docs/IEC_60601_SAFETY_BOUNDARIES.md`](../../docs/IEC_60601_SAFETY_BOUNDARIES.md) for safety boundaries and [`../../docs/IEC_60601_PHYSICAL_TEST_AND_HIL_RUNBOOK.md`](../../docs/IEC_60601_PHYSICAL_TEST_AND_HIL_RUNBOOK.md) for physical IEC 60601-1 bench tests and the ADS1299 HIL verification runbook.

## Mandatory IEC 60601-1 Safety Checklist

| Operating Mode | Topology | Mandatory Rule |
| :--- | :--- | :--- |
| **Mode 1: Tethered USB Bridge** | ADS1299-MMB0 ↔ ESP32-S3 ↔ **2× MOPP USB Isolator** ↔ Laptop | Insert a certified **2× MOPP USB isolator** (**4000 VAC** dielectric withstand, **~8 mm** creepage at 250 VAC working voltage). Never plug non-isolated USB into a mains-powered PC while electrodes touch skin. |
| **Mode 2: Untethered Wireless** | ADS1299-MMB0 ↔ ESP32-S3 (**external 5V battery only**) ↔ Wi-Fi/BLE | Strictly **battery-only**: zero pass-through charging, no mains wall-wart, no grounded oscilloscope probes attached. |

Additional required hardware protections:
- **Type BF (Body Floating) leakage limits:** **≤ 100 µA** (normal condition) and **≤ 500 µA** (single-fault condition).
- **Series patient-protection resistors:** **10–47 kΩ** current-limiting resistors on every electrode lead.
- **ESD/TVS clamping & RFI filtering:** Low-leakage ESD/TVS diodes and differential/common-mode RFI filtering before the ADS1299 analog inputs.
- **Over-current protection:** Fuse or PTC on the external 5V battery rail.
- **Regulatory path:** Clinical trials or rural deployment require a custom medical PCB with reinforced 2× MOPP isolation and full ISO 14971 risk management documentation.

## Verified Pinout (`ESP32-S3-N16R8` ↔ `ADS1299-MMB0`)

| Signal | ESP32-S3 Pin | Direction | Notes |
| :--- | :--- | :--- | :--- |
| `SCLK` | `GPIO 12` | ESP32 → ADS1299 | 4 MHz SPI clock (max 20 MHz), `SPI_MODE1` |
| `DIN (MOSI)` | `GPIO 11` | ESP32 → ADS1299 | Commands & register writes |
| `DOUT (MISO)` | `GPIO 13` | ADS1299 → ESP32 | 24-bit ADC frames |
| `CS` | `GPIO 10` | ESP32 → ADS1299 | Active LOW |
| `START` | `GPIO 14` | ESP32 → ADS1299 | Conversion start control |
| `PWDN / RESET` | `GPIO 21` | ESP32 → ADS1299 | Hardware reset (`LOW 10 ms → HIGH 500 ms`) |
| `DRDY` | `GPIO 15` | ADS1299 → ESP32 | Active LOW data ready |
| `LED_CARDIAC` | `GPIO 2` | ESP32 → LED | Offline Red LED bradycardia alert (`R-R > 1.2 s`) |
| `LED_LOFF` | `GPIO 4` | ESP32 → LED | Offline CH1/CH2 lead-off / skin-prep indicator |

## Clinical Skin Preparation SOP & Acquisition Window

1. **Exfoliate:** Apply conductive skin prep gel (e.g., **Nuprep**) to remove dead *stratum corneum* cells.
2. **Abrasive Rub:** Gently rub each target electrode site to clear surface debris.
3. **Chemical Clean:** Wipe with **70% Isopropyl Alcohol (IPA)** to remove skin oils; let dry completely before placing wet Ag/AgCl electrodes.
4. **Impedance Verification:** Confirm solid contact using ADS1299 lead-off status (`PIN_LED_LOFF` OFF, `loff_ok = 1`).
5. **Valid Acquisition Window:** Record **1 to 4 minutes** continuously (under 1 min lacks sufficient saccades/fixations; over 4 min risks ocular fatigue).

## Build Environments (PlatformIO)

```bash
# Default Mode 1: Isolated USB Serial CSV at 250 SPS (CONFIG1 = 0x96)
pio run -e esp32s3_mode1_usb

# Mode 2: Battery-Only Wi-Fi WebSocket/JSON batching stub
pio run -e esp32s3_mode2_wifi

# 1 Hz internal square-wave self-test (CONFIG2 = 0xD0, CH1/CH2 = 0x55, Gain 12x)
pio run -e esp32s3_selftest_1hz
```

Mode 1 serial output format (`115200` baud):
```text
DATA:<millis>,<loff_ok>,<ch0>,<ch1>,<ch2>,<ch3>,<ch4>,<ch5>,<ch6>,<ch7>
```

Mode 2 credentials and host placeholders (`EOG_WIFI_SSID`, `EOG_WIFI_PASSWORD`, `EOG_WS_HOST`, `EOG_WS_PORT`, `EOG_WS_PATH`) must be supplied via untracked build flags or NVS — never commit secrets.

> **Sampling Rate Note:** Production firmware defaults to **250 SPS (`CONFIG1 = 0x96`, `4000 µs` interval)** to align with `EOG_Datasets_And_Clinical_Sources.md` and the comment in `Build_And_Learning_Guide_For_Beginners.md:158`. Pass `-DEOG_BENCH_500SPS=1` only for optional 500 SPS (`CONFIG1 = 0x95`) bench tests.

## Troubleshooting Table

| Symptom | Most Likely Cause | How to Fix |
| :--- | :--- | :--- |
| All channels read `0` or `-1` (`0xFFFFFF`) | Loose SPI wire, swapped `MISO`/`MOSI`, or `CS` not toggling | Verify `GPIO 12/13/11/10` continuity with a multimeter. |
| Huge 50/60 Hz sine wave dominating screen | Poor skin prep or detached Bias/REF electrode | Re-run Nuprep + 70% IPA prep; verify mastoid/earlobe lead. |
| Negative eye deflections jump to huge positive spikes | Missing 24-bit sign extension | Ensure `if (raw & 0x800000) raw \|= 0xFF000000;` is present. |
| Data freezes after startup | `DRDY` not connected or stuck HIGH | Verify `GPIO 15` wiring and that `START` (`GPIO 14`) is HIGH. |
| Unstable baseline wandering off-screen | Electrode drying out or patient moving | Replace dried Ag/AgCl wet electrodes; check 10–47 kΩ resistors. |
