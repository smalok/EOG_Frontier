#ifndef EOG_ADS1299_CONFIG_H
#define EOG_ADS1299_CONFIG_H

// ============================================================================
// EOG Frontier - TI ADS1299-MMB0 + ESP32-S3-N16R8 Hardware & Register Config
// ============================================================================
// SAFETY DISCLAIMER:
//   Evaluation kit prototype ONLY — NOT IEC 60601-1 certified for clinical
//   diagnosis or unmitigated human-subject recording. See README.md for
//   mandatory 2x MOPP isolation, battery-only Mode 2, Type BF leakage limits,
//   and 10-47 kOhm series resistor requirements.
// ============================================================================

#include <Arduino.h>
#include <SPI.h>
#include <stdint.h>

// ----------------------------------------------------------------------------
// Build-time operating mode & sampling rate options
// ----------------------------------------------------------------------------
// EOG_OPERATING_MODE:
//   1 = Mode 1: Tethered USB Serial CSV (requires 2x MOPP USB isolator)
//   2 = Mode 2: Untethered Battery-Only Wi-Fi WebSocket + UDP LAN discovery
//   3 = Unified: Mode 1 USB Serial + Mode 2 Battery Wi-Fi (Core 0 non-blocking)
#ifndef EOG_OPERATING_MODE
#define EOG_OPERATING_MODE 1
#endif

#define EOG_ENABLE_USB_SERIAL ((EOG_OPERATING_MODE == 1) || (EOG_OPERATING_MODE == 3))
#define EOG_ENABLE_WIFI       ((EOG_OPERATING_MODE == 2) || (EOG_OPERATING_MODE == 3))

// Production EOG pipeline is strictly locked to 250 SPS (CONFIG1 = 0x96, 4000 us).
// Set EOG_BENCH_500SPS to 1 ONLY for non-production bench experiments (CONFIG1 = 0x95).
#ifndef EOG_BENCH_500SPS
#define EOG_BENCH_500SPS 0
#endif

#if (EOG_BENCH_500SPS != 0) && (EOG_BENCH_500SPS != 1)
#error "EOG_BENCH_500SPS must be strictly 0 (production 250 SPS) or 1 (bench 500 SPS)."
#endif

#if EOG_BENCH_500SPS
#pragma message("WARNING: EOG_BENCH_500SPS=1 enabled — bench-only 500 SPS build, NOT locked to 250 SPS production pipeline.")
#endif

// Set EOG_SELF_TEST_MODE to 1 to route the ADS1299 internal 1 Hz square-wave
// calibration signal (CONFIG2 = 0xD0, CHxSET = 0x55, Gain = 12x) to CH1/CH2.
#ifndef EOG_SELF_TEST_MODE
#define EOG_SELF_TEST_MODE 0
#endif

// Strictly gated auxiliary cardiac R-peak mode (0 in production EOG builds).
// When 1 (dedicated auxiliary ECG session only), feeds auxiliary channel counts
// into AuxEcgRPeakDetector to trigger PIN_LED_CARDIAC when R-R > 1200 ms.
#ifndef EOG_AUX_ECG_MODE
#define EOG_AUX_ECG_MODE 0
#endif

// ----------------------------------------------------------------------------
// Verified ESP32-S3-DevKitC-1 v1.1 (MCN8R8) <-> ADS1299-MMB0 Pinout
// Reserved/avoided GPIOs:
//   - 35, 36, 37: Octal/OPI PSRAM (MCN8R8 / N8R8 internal bus)
//   - 19, 20:     Native USB D-/D+
//   - 38:         Onboard RGB LED (RGB@IO38 on v1.1)
//   - 0, 3, 45, 46: Boot-sensitive strapping pins
//   - 43, 44:     UART0 TX/RX (CP2102N USB-to-UART bridge)
// ----------------------------------------------------------------------------
constexpr int PIN_SCLK        = 12;  // SPI clock (ESP32 -> ADS1299)
constexpr int PIN_MOSI        = 11;  // DIN       (ESP32 -> ADS1299)
constexpr int PIN_MISO        = 13;  // DOUT      (ADS1299 -> ESP32)
constexpr int PIN_CS          = 10;  // Chip Select, active LOW
constexpr int PIN_START       = 14;  // Conversion Start control
constexpr int PIN_PWDN        = 21;  // Hardware PWDN / RESET
constexpr int PIN_DRDY        = 15;  // Data Ready, active LOW (ADS1299 -> ESP32)

// Offline rural fail-safe indicator LEDs
constexpr int PIN_LED_CARDIAC = 2;   // Red LED: auxiliary R-R > 1.2 s alert
constexpr int PIN_LED_LOFF    = 4;   // Lead-off / skin-prep indicator LED

// ----------------------------------------------------------------------------
// SPI Bus Parameters (1 MHz gives wide margin over tSDECODE=4*tCLK~1.95 us & jumper wires)
// ----------------------------------------------------------------------------
constexpr uint32_t ADS1299_SPI_CLOCK_HZ = 1000000;  // 1 MHz (27B frame ~240 us << 4000 us)
constexpr uint8_t  ADS1299_SPI_MODE     = SPI_MODE1; // CPOL=0, CPHA=1
constexpr size_t   ADS1299_FRAME_BYTES  = 27;       // 3 status + 8 * 3 ch bytes
constexpr int      ADS1299_NUM_CHANNELS = 8;

// ----------------------------------------------------------------------------
// ADS1299 SPI Command Opcodes
// ----------------------------------------------------------------------------
constexpr uint8_t CMD_SDATAC = 0x11;  // Stop Read Data Continuously
constexpr uint8_t CMD_RDATAC = 0x10;  // Read Data Continuously
constexpr uint8_t CMD_RDATA  = 0x12;  // Read Data by command (sync-safe)
constexpr uint8_t CMD_START  = 0x08;  // Start conversions
constexpr uint8_t CMD_STOP   = 0x0A;  // Stop conversions
constexpr uint8_t CMD_WREG   = 0x40;  // Write Register base (OR with addr)
constexpr uint8_t CMD_RREG   = 0x20;  // Read Register base (OR with addr)

// ----------------------------------------------------------------------------
// ADS1299 Register Addresses
// ----------------------------------------------------------------------------
constexpr uint8_t REG_ID         = 0x00;  // Device ID (bits [4:0] = 0x1E for 8-ch ADS1299)
constexpr uint8_t REG_CONFIG1    = 0x01;
constexpr uint8_t REG_CONFIG2    = 0x02;
constexpr uint8_t REG_CONFIG3    = 0x03;
constexpr uint8_t REG_LOFF       = 0x04;
constexpr uint8_t REG_CH1SET     = 0x05;  // H-EOG (Horizontal)
constexpr uint8_t REG_CH2SET     = 0x06;  // V-EOG (Vertical)
constexpr uint8_t REG_CH3SET     = 0x07;  // Powered down in production
constexpr uint8_t REG_CH4SET     = 0x08;  // Powered down in production
constexpr uint8_t REG_CH5SET     = 0x09;  // Powered down in production
constexpr uint8_t REG_CH6SET     = 0x0A;  // Powered down in production
constexpr uint8_t REG_CH7SET     = 0x0B;  // Powered down in production
constexpr uint8_t REG_CH8SET     = 0x0C;  // Powered down in production
constexpr uint8_t REG_BIAS_SENSP = 0x0D;
constexpr uint8_t REG_BIAS_SENSN = 0x0E;
constexpr uint8_t REG_LOFF_SENSP = 0x0F;
constexpr uint8_t REG_LOFF_SENSN = 0x10;
constexpr uint8_t REG_MISC1      = 0x15;  // SRB1 control (bit 5 = 0 for differential INxN)
constexpr uint8_t REG_CONFIG4    = 0x17;  // Bit 1 = PD_LOFF_COMP (lead-off comparator enable)

// ----------------------------------------------------------------------------
// ADS1299 Register Configuration Values
// ----------------------------------------------------------------------------
constexpr uint8_t ADS1299_ID_MASK       = 0x1F;
constexpr uint8_t ADS1299_8CH_ID_SIG    = 0x1E;  // Bit4=1, DEV_ID=11, NU_CH=10 (8-ch)
constexpr uint8_t CONFIG1_250SPS        = 0x96;  // Default production EOG lock
constexpr uint8_t CONFIG1_500SPS        = 0x95;  // Optional bench experiment
constexpr uint8_t CONFIG2_NORMAL        = 0xC0;  // Test signal disabled
constexpr uint8_t CONFIG2_SELF_TEST_1HZ = 0xD0;  // 1 Hz internal square-wave
constexpr uint8_t CONFIG3_BIAS_REF      = 0xEC;  // Internal ref + bias buffer
// LOFF (0x04): [7:5]=COMP_TH(95%/5%), [4]=0, [3:2]=ILEAD_OFF(6 nA), [1:0]=FLEAD_OFF(00=DC).
// NOTE: 0x02 sets FLEAD_OFF=10 (31.25 Hz AC excitation) which corrupts EOG! Always keep 0x00.
constexpr uint8_t LOFF_DC_6NA           = 0x00;
constexpr uint8_t LOFF_DEFAULT          = LOFF_DC_6NA;
constexpr uint8_t CONFIG4_LOFF_COMP_OFF = 0x00;
constexpr uint8_t CONFIG4_LOFF_COMP_ON  = 0x02;  // PD_LOFF_COMP = 1 (DC lead-off comparators)
constexpr uint8_t MISC1_DIFFERENTIAL    = 0x00;  // SRB1 = 0 (true differential INxP - INxN)

constexpr uint8_t CHXSET_EOG_NORMAL_G12 = 0x50;  // Normal electrode, Gain = 12x
constexpr uint8_t CHXSET_SHORTED_G12    = 0x51;  // Internal input short, Gain = 12x (boot check)
constexpr uint8_t CHXSET_SELF_TEST_G12  = 0x55;  // 1 Hz internal test, Gain = 12x
constexpr uint8_t CHXSET_POWER_DOWN     = 0x81;  // Powered down & input shorted

// Active sampling rate selection (matches EOG_Datasets_And_Clinical_Sources.md)
#if EOG_BENCH_500SPS
constexpr uint32_t SAMPLING_RATE_SPS    = 500;
constexpr uint8_t  CONFIG1_ACTIVE       = CONFIG1_500SPS;
#else
constexpr uint32_t SAMPLING_RATE_SPS    = 250;
constexpr uint8_t  CONFIG1_ACTIVE       = CONFIG1_250SPS;
#endif
constexpr uint32_t SAMPLE_INTERVAL_US   = 1000000UL / SAMPLING_RATE_SPS;

// Active CH1/CH2 mask (bit 0 = CH1 H-EOG, bit 1 = CH2 V-EOG)
constexpr uint8_t ACTIVE_EOG_CHANNEL_MASK = 0x03;

// Offline auxiliary cardiac bradycardia threshold (1.2 seconds)
constexpr uint32_t BRADYCARDIA_RR_THRESHOLD_MS = 1200;

// ----------------------------------------------------------------------------
// Mode 2 / Unified Wi-Fi + UDP LAN Auto-Discovery Configuration
// ----------------------------------------------------------------------------
// Put real 2.4 GHz phone-hotspot credentials in git-ignored `include/wifi_secrets.h`
// (copied from `include/wifi_secrets.h.example`). Missing/placeholder credentials
// compile cleanly and fall back gracefully to USB-only operation.
#if __has_include("wifi_secrets.h")
#include "wifi_secrets.h"
#endif

#ifndef EOG_WIFI_SSID
#define EOG_WIFI_SSID ""
#endif

#ifndef EOG_WIFI_PASSWORD
#define EOG_WIFI_PASSWORD ""
#endif

#ifndef EOG_WS_HOST
#define EOG_WS_HOST ""
#endif

#ifndef EOG_WS_PORT
#define EOG_WS_PORT 8000
#endif

#ifndef EOG_WS_PATH
#define EOG_WS_PATH "/socket.io/?EIO=4&transport=websocket"
#endif

#ifndef EOG_DISCOVERY_PORT
#define EOG_DISCOVERY_PORT 4210
#endif

#ifndef EOG_DEVICE_ID
#define EOG_DEVICE_ID "esp32s3-ads1299-proto-01"
#endif

#ifndef EOG_SESSION_ID
#define EOG_SESSION_ID "live-eog-01"
#endif

// Stage 1 pure-raw chunk size (~40 ms at locked 250 SPS -> ~25 Hz live stream).
constexpr size_t WS_RAW_CHUNK_FRAMES = 10;
constexpr size_t WS_RAW_CHUNK_MAX_FRAMES = 25;
// Legacy 1.0 s epoch size retained for compatibility.
constexpr size_t WS_BATCH_FRAMES = 250;
constexpr float ADS1299_VREF_VOLTS = 4.5f;
constexpr float ADS1299_EOG_GAIN = 12.0f;
constexpr float ADS1299_MAX_24BIT = 8388607.0f;

// ----------------------------------------------------------------------------
// Runtime frame structure
// ----------------------------------------------------------------------------
struct EogSampleFrame {
  uint32_t timestampMs;
  uint8_t  loffOk;  // 1 = CH1 & CH2 contact OK, 0 = lead-off detected
  int32_t  channels[ADS1299_NUM_CHANNELS];
};

#endif  // EOG_ADS1299_CONFIG_H
