// ============================================================================
// EOG Frontier - Dual-Mode ESP32-S3-DevKitC-1 v1.1 (MCN8R8) + TI ADS1299-MMB0
// ============================================================================
// DISCLAIMER:
//   This firmware targets the TI ADS1299EEGFE-PDK + MMB0 engineering
//   evaluation kit. It is NOT an IEC 60601-1 certified medical device and must
//   NOT be used for direct clinical diagnosis or unmitigated human-subject
//   recording. Always apply the safety mitigations in README.md:
//     - Mode 1: Certified 2x MOPP USB isolator (4000 VAC, ~8 mm creepage)
//     - Mode 2: External 5V battery ONLY (no pass-through charging)
//     - Type BF leakage limits (<= 100 uA normal / <= 500 uA single-fault)
//     - 10-47 kOhm series resistors + ESD/TVS clamping on every lead
// ============================================================================

#include <Arduino.h>
#include <SPI.h>

#include "ads1299_config.h"

#if EOG_ENABLE_WIFI
#include <WiFi.h>
#include <WiFiUdp.h>
#include "engineio_ws_client.h"
#endif

#if EOG_AUX_ECG_MODE
#include "aux_ecg_rpeak.h"
#endif

namespace {

SPISettings gAdsSpiSettings(ADS1299_SPI_CLOCK_HZ, MSBFIRST, ADS1299_SPI_MODE);
uint32_t gLastSampleMicros = 0;
volatile bool gDrdyReady = false;
bool gLoggedFirstFrame = false;
uint32_t gBadHeaderCount = 0;
uint32_t gLastBadHeaderLogMs = 0;

void IRAM_ATTR onDrdyFalling() {
  gDrdyReady = true;
}

#if EOG_AUX_ECG_MODE
AuxEcgRPeakDetector gAuxRPeakDetector(SAMPLING_RATE_SPS);
#endif

#if EOG_ENABLE_WIFI
constexpr size_t NET_QUEUE_LEN = 128;  // ~0.5 s headroom @ 250 SPS (zero stall on Core 1)
QueueHandle_t gNetQueue = nullptr;
TaskHandle_t gWifiTaskHandle = nullptr;
#if EOG_OPERATING_MODE == 3
constexpr const char* EOG_FW_MODE_NAME = "unified";
#else
constexpr const char* EOG_FW_MODE_NAME = "mode2_wifi";
#endif
#endif

inline float rawCountToMicrovolts(int32_t raw) {
  return (static_cast<float>(raw) * ADS1299_VREF_VOLTS /
          (ADS1299_EOG_GAIN * ADS1299_MAX_24BIT)) *
         1000000.0f;
}

// Send a single-byte SPI command opcode enforcing ADS1299 tCSSC / tSCCS timing.
void sendCommand(uint8_t cmd) {
  SPI.beginTransaction(gAdsSpiSettings);
  digitalWrite(PIN_CS, LOW);
  delayMicroseconds(2);  // tCSSC (>= 6 ns)
  SPI.transfer(cmd);
  delayMicroseconds(4);  // tSCCS (>= 4 * tCLK ~ 1.95 us @ 2.048 MHz)
  digitalWrite(PIN_CS, HIGH);
  SPI.endTransaction();
  delayMicroseconds(4);  // tCSH / inter-command recovery
}

// Write one ADS1299 register via WREG (0x40 | addr) with tSDECODE & tSCCS delays.
void writeRegister(uint8_t regAddr, uint8_t value) {
  SPI.beginTransaction(gAdsSpiSettings);
  digitalWrite(PIN_CS, LOW);
  delayMicroseconds(2);
  SPI.transfer(static_cast<uint8_t>(CMD_WREG | (regAddr & 0x1F)));
  delayMicroseconds(4);  // tSDECODE (>= 4 * tCLK)
  SPI.transfer(0x00);
  delayMicroseconds(4);
  SPI.transfer(value);
  delayMicroseconds(4);  // tSCCS
  digitalWrite(PIN_CS, HIGH);
  SPI.endTransaction();
  delayMicroseconds(4);
}

// Read one ADS1299 register via RREG (0x20 | addr) with tSDECODE & tSCCS delays.
uint8_t readRegister(uint8_t regAddr) {
  SPI.beginTransaction(gAdsSpiSettings);
  digitalWrite(PIN_CS, LOW);
  delayMicroseconds(2);
  SPI.transfer(static_cast<uint8_t>(CMD_RREG | (regAddr & 0x1F)));
  delayMicroseconds(4);  // tSDECODE
  SPI.transfer(0x00);
  delayMicroseconds(4);  // tSDECODE before clocking register byte out
  uint8_t value = SPI.transfer(0x00);
  delayMicroseconds(4);  // tSCCS
  digitalWrite(PIN_CS, HIGH);
  SPI.endTransaction();
  delayMicroseconds(4);
  return value;
}

// Configure ADS1299 registers for locked 2-channel EOG (or 1 Hz self-test).
void configureAds1299() {
  digitalWrite(PIN_START, LOW);
  digitalWrite(PIN_PWDN, LOW);
  delay(10);
  digitalWrite(PIN_PWDN, HIGH);
  delay(500);

  sendCommand(CMD_SDATAC);
  delay(10);

  const uint8_t idReadback = readRegister(REG_ID);
  if ((idReadback & ADS1299_ID_MASK) == ADS1299_8CH_ID_SIG) {
    Serial.printf("INFO: ADS1299 ID=0x%02X (8-ch signature OK)\n", idReadback);
  } else {
    Serial.printf(
        "WARN: ADS1299 ID=0x%02X (expected (id & 0x1F)==0x1E; check SPI wiring/MMB0 contention)\n",
        idReadback);
  }

  // Enable internal 4.5V reference buffer + bias first and allow >= 150 ms VREF settle.
  writeRegister(REG_CONFIG3, CONFIG3_BIAS_REF);
  delay(200);

  // Write CH3-CH8 power-down first and disable SRB1 explicitly (true differential mode).
  for (uint8_t reg = REG_CH3SET; reg <= REG_CH8SET; ++reg) {
    writeRegister(reg, CHXSET_POWER_DOWN);
  }
  writeRegister(REG_MISC1, MISC1_DIFFERENTIAL);
  writeRegister(REG_CONFIG1, CONFIG1_ACTIVE);
  writeRegister(REG_CONFIG2, CONFIG2_NORMAL);
  writeRegister(REG_LOFF, LOFF_DC_6NA);
  writeRegister(REG_CONFIG4, CONFIG4_LOFF_COMP_OFF);
  writeRegister(REG_LOFF_SENSP, 0x00);
  writeRegister(REG_LOFF_SENSN, 0x00);
  writeRegister(REG_BIAS_SENSP, ACTIVE_EOG_CHANNEL_MASK);
  writeRegister(REG_BIAS_SENSN, ACTIVE_EOG_CHANNEL_MASK);

  // Brief internal input-short noise-floor sanity check (CH1/CH2 = 0x51) before live mux.
  writeRegister(REG_CH1SET, CHXSET_SHORTED_G12);
  writeRegister(REG_CH2SET, CHXSET_SHORTED_G12);
  sendCommand(CMD_SDATAC);
  delay(4);
  digitalWrite(PIN_START, HIGH);
  delay(30);
  double sum1 = 0.0, sum2 = 0.0;
  float min1 = 1e9f, max1 = -1e9f, min2 = 1e9f, max2 = -1e9f;
  int goodShort = 0;
  for (int k = 0; k < 20; ++k) {
    const uint32_t waitStart = millis();
    while (digitalRead(PIN_DRDY) == HIGH && (millis() - waitStart) < 20U) {
      delayMicroseconds(50);
    }
    uint8_t sb[3] = {0, 0, 0};
    int32_t ch[2] = {0, 0};
    SPI.beginTransaction(gAdsSpiSettings);
    digitalWrite(PIN_CS, LOW);
    delayMicroseconds(2);
    SPI.transfer(CMD_RDATA);
    delayMicroseconds(4);
    for (int i = 0; i < 3; ++i) sb[i] = SPI.transfer(0x00);
    for (int c = 0; c < ADS1299_NUM_CHANNELS; ++c) {
      uint8_t b2 = SPI.transfer(0x00);
      uint8_t b1 = SPI.transfer(0x00);
      uint8_t b0 = SPI.transfer(0x00);
      int32_t raw = (static_cast<int32_t>(b2) << 16) |
                    (static_cast<int32_t>(b1) << 8) |
                    static_cast<int32_t>(b0);
      if (raw & 0x800000) raw |= 0xFF000000;
      if (c < 2) ch[c] = raw;
    }
    delayMicroseconds(4);
    digitalWrite(PIN_CS, HIGH);
    SPI.endTransaction();
    if (((sb[0] >> 4) & 0x0F) == 0x0C && k >= 4) {
      const float u1 = rawCountToMicrovolts(ch[0]);
      const float u2 = rawCountToMicrovolts(ch[1]);
      sum1 += u1;
      sum2 += u2;
      if (u1 < min1) min1 = u1;
      if (u1 > max1) max1 = u1;
      if (u2 < min2) min2 = u2;
      if (u2 > max2) max2 = u2;
      ++goodShort;
    }
  }
  digitalWrite(PIN_START, LOW);
  delay(4);
  if (goodShort > 0) {
    Serial.printf(
        "INFO: Internal short (0x51) n=%d | CH1 mean=%.1f uV pp=%.1f uV | CH2 mean=%.1f uV pp=%.1f uV\n",
        goodShort, sum1 / goodShort, max1 - min1, sum2 / goodShort, max2 - min2);
  } else {
    Serial.println("WARN: Internal short check captured 0 valid 0xCxxxxx frames.");
  }

  // Apply active acquisition registers (normal electrode inputs or 1 Hz self-test).
#if EOG_SELF_TEST_MODE
  const uint8_t expectedCfg2 = CONFIG2_SELF_TEST_1HZ;
  const uint8_t eogChConfig = CHXSET_SELF_TEST_G12;
  const uint8_t expectedCfg4 = CONFIG4_LOFF_COMP_OFF;
  const uint8_t expectedLoffMask = 0x00;
#else
  const uint8_t expectedCfg2 = CONFIG2_NORMAL;
  const uint8_t eogChConfig = CHXSET_EOG_NORMAL_G12;
  const uint8_t expectedCfg4 = CONFIG4_LOFF_COMP_ON;
  const uint8_t expectedLoffMask = ACTIVE_EOG_CHANNEL_MASK;
#endif
  writeRegister(REG_CONFIG2, expectedCfg2);
  writeRegister(REG_LOFF, LOFF_DC_6NA);
  writeRegister(REG_CONFIG4, expectedCfg4);
  writeRegister(REG_CH1SET, eogChConfig);
  writeRegister(REG_CH2SET, eogChConfig);
  writeRegister(REG_LOFF_SENSP, expectedLoffMask);
  writeRegister(REG_LOFF_SENSN, expectedLoffMask);

  // Verify ALL critical register readbacks.
  const uint8_t cfg1Readback = readRegister(REG_CONFIG1);
  const uint8_t cfg2Readback = readRegister(REG_CONFIG2);
  const uint8_t cfg3Readback = readRegister(REG_CONFIG3);
  const uint8_t cfg4Readback = readRegister(REG_CONFIG4);
  const uint8_t loffReadback = readRegister(REG_LOFF);
  const uint8_t misc1Readback = readRegister(REG_MISC1);
  const uint8_t ch1Readback  = readRegister(REG_CH1SET);
  const uint8_t ch2Readback  = readRegister(REG_CH2SET);
  const uint8_t ch3Readback  = readRegister(REG_CH3SET);
  const uint8_t ch8Readback  = readRegister(REG_CH8SET);
  const uint8_t biasP        = readRegister(REG_BIAS_SENSP);
  const uint8_t biasN        = readRegister(REG_BIAS_SENSN);
  const uint8_t loffP        = readRegister(REG_LOFF_SENSP);
  const uint8_t loffN        = readRegister(REG_LOFF_SENSN);

  Serial.printf(
      "INFO: Reg readback | CONFIG1=0x%02X CONFIG2=0x%02X CONFIG3=0x%02X CONFIG4=0x%02X LOFF=0x%02X MISC1=0x%02X\n",
      cfg1Readback, cfg2Readback, cfg3Readback, cfg4Readback, loffReadback, misc1Readback);
  Serial.printf(
      "INFO: Ch readback  | CH1=0x%02X CH2=0x%02X CH3=0x%02X CH8=0x%02X BIAS_P/N=0x%02X/0x%02X LOFF_P/N=0x%02X/0x%02X\n",
      ch1Readback, ch2Readback, ch3Readback, ch8Readback, biasP, biasN, loffP, loffN);

  if (cfg1Readback != CONFIG1_ACTIVE) {
    Serial.printf("WARN: CONFIG1 readback mismatch (got=0x%02X, expected=0x%02X)\n",
                  cfg1Readback, CONFIG1_ACTIVE);
  }
  if (cfg2Readback != expectedCfg2) {
    Serial.printf("WARN: CONFIG2 readback mismatch (got=0x%02X, expected=0x%02X)\n",
                  cfg2Readback, expectedCfg2);
  }
  if (cfg3Readback != CONFIG3_BIAS_REF) {
    Serial.printf("WARN: CONFIG3 readback mismatch (got=0x%02X, expected=0x%02X)\n",
                  cfg3Readback, CONFIG3_BIAS_REF);
  }
  if (loffReadback != LOFF_DC_6NA || cfg4Readback != expectedCfg4 || misc1Readback != MISC1_DIFFERENTIAL) {
    Serial.printf("WARN: LOFF/CONFIG4/MISC1 mismatch (LOFF=0x%02X CFG4=0x%02X MISC1=0x%02X)\n",
                  loffReadback, cfg4Readback, misc1Readback);
  }
  if (ch1Readback != eogChConfig || ch2Readback != eogChConfig) {
    Serial.printf(
        "WARN: CH1/CH2 readback mismatch (CH1=0x%02X CH2=0x%02X, expected=0x%02X)\n",
        ch1Readback, ch2Readback, eogChConfig);
  }
  if (ch3Readback != CHXSET_POWER_DOWN || ch8Readback != CHXSET_POWER_DOWN) {
    Serial.printf("WARN: CH3/CH8 not powered down (CH3=0x%02X CH8=0x%02X)\n",
                  ch3Readback, ch8Readback);
  }

  // Stay in SDATAC mode and fetch frames with explicit RDATA (0x12) on each DRDY edge.
  sendCommand(CMD_SDATAC);
  delay(4);
  gLoggedFirstFrame = false;
  gBadHeaderCount = 0;
  gLastBadHeaderLogMs = 0;
  gDrdyReady = false;
  attachInterrupt(digitalPinToInterrupt(PIN_DRDY), onDrdyFalling, FALLING);
  digitalWrite(PIN_START, HIGH);
}

// Read one 27-byte ADS1299 frame via RDATA (0x12): 3 status bytes + 8 x 24-bit signed channels.
// Returns false and drops the frame if the mandatory 0xCxxxxx status header nibble is corrupted.
bool readAds1299Frame(EogSampleFrame& frame) {
  frame.timestampMs = millis();

  uint8_t statusBytes[3] = {0, 0, 0};

  SPI.beginTransaction(gAdsSpiSettings);
  digitalWrite(PIN_CS, LOW);
  delayMicroseconds(2);  // tCSSC
  SPI.transfer(CMD_RDATA);
  delayMicroseconds(4);  // tSDECODE (>= 4 * tCLK)

  for (int i = 0; i < 3; ++i) {
    statusBytes[i] = SPI.transfer(0x00);
  }

  for (int ch = 0; ch < ADS1299_NUM_CHANNELS; ++ch) {
    uint8_t b2 = SPI.transfer(0x00);
    uint8_t b1 = SPI.transfer(0x00);
    uint8_t b0 = SPI.transfer(0x00);

    int32_t raw = (static_cast<int32_t>(b2) << 16) |
                  (static_cast<int32_t>(b1) << 8) |
                  static_cast<int32_t>(b0);

    // Exact 24-bit two's-complement sign extension to int32_t
    if (raw & 0x800000) {
      raw |= 0xFF000000;
    }
    frame.channels[ch] = raw;
  }

  delayMicroseconds(4);  // tSCCS
  digitalWrite(PIN_CS, HIGH);
  SPI.endTransaction();

  const uint32_t statusWord = (static_cast<uint32_t>(statusBytes[0]) << 16) |
                              (static_cast<uint32_t>(statusBytes[1]) << 8) |
                              static_cast<uint32_t>(statusBytes[2]);
  const uint8_t hdrNibble = static_cast<uint8_t>((statusWord >> 20) & 0x0F);

  if (!gLoggedFirstFrame) {
    gLoggedFirstFrame = true;
    Serial.printf(
        "INFO: First frame status=0x%06lX (hdr=0x%X, %s) | CH1=%ld CH2=%ld\n",
        static_cast<unsigned long>(statusWord),
        static_cast<unsigned int>(hdrNibble),
        hdrNibble == 0x0C ? "framing OK" : "framing BAD - expected 0xCxxxxx",
        static_cast<long>(frame.channels[0]),
        static_cast<long>(frame.channels[1]));
  }

  if (hdrNibble != 0x0C) {
    ++gBadHeaderCount;
    if (frame.timestampMs - gLastBadHeaderLogMs >= 5000UL) {
      gLastBadHeaderLogMs = frame.timestampMs;
      Serial.printf("WARN: Dropped bad SPI frame status=0x%06lX (total_bad=%lu)\n",
                    static_cast<unsigned long>(statusWord),
                    static_cast<unsigned long>(gBadHeaderCount));
    }
    return false;
  }

  const uint8_t loffStatP = static_cast<uint8_t>((statusWord >> 12) & 0xFF);
  const uint8_t loffStatN = static_cast<uint8_t>((statusWord >> 4) & 0xFF);
  const bool ch12LeadOff = ((loffStatP | loffStatN) & ACTIVE_EOG_CHANNEL_MASK) != 0;

  frame.loffOk = ch12LeadOff ? 0 : 1;
  digitalWrite(PIN_LED_LOFF, ch12LeadOff ? HIGH : LOW);

  return true;
}

// Offline auxiliary cardiac bradycardia alert: Red LED HIGH when R-R > 1200 ms.
void updateCardiacAlert(uint32_t rrIntervalMs) {
  digitalWrite(PIN_LED_CARDIAC, rrIntervalMs > BRADYCARDIA_RR_THRESHOLD_MS ? HIGH : LOW);
}

#if EOG_ENABLE_USB_SERIAL
void emitSerialCsv(const EogSampleFrame& frame) {
  // Compact 4-field frame (~24-30 B -> ~2.2-2.6 ms @ 115200 baud, safely < 4.0 ms @ 250 SPS).
  Serial.printf("DATA:%lu,%u,%ld,%ld\n",
                static_cast<unsigned long>(frame.timestampMs),
                static_cast<unsigned int>(frame.loffOk),
                static_cast<long>(frame.channels[0]),
                static_cast<long>(frame.channels[1]));
}
#endif

#if EOG_ENABLE_WIFI
bool isPlaceholderValue(const char* val) {
  if (!val || val[0] == '\0') return true;
  return strcmp(val, "<SET_WIFI_SSID>") == 0 ||
         strcmp(val, "<SET_WIFI_PASSWORD>") == 0 ||
         strcmp(val, "<BACKEND_HOST_OR_IP>") == 0 ||
         strcmp(val, "YOUR_HOTSPOT_SSID") == 0 ||
         strcmp(val, "YOUR_HOTSPOT_PASSWORD") == 0;
}

bool extractJsonString(const String& json, const char* key, String& out) {
  String needle = "\"";
  needle += key;
  needle += "\"";
  int idx = json.indexOf(needle);
  if (idx < 0) return false;
  idx = json.indexOf(':', idx + needle.length());
  if (idx < 0) return false;
  ++idx;
  while (idx < static_cast<int>(json.length()) &&
         (json[idx] == ' ' || json[idx] == '\t')) {
    ++idx;
  }
  if (idx >= static_cast<int>(json.length()) || json[idx] != '"') return false;
  const int end = json.indexOf('"', idx + 1);
  if (end < 0) return false;
  out = json.substring(idx + 1, end);
  out.trim();
  return out.length() > 0;
}

bool extractJsonUint(const String& json, const char* key, uint16_t& out) {
  String needle = "\"";
  needle += key;
  needle += "\"";
  int idx = json.indexOf(needle);
  if (idx < 0) return false;
  idx = json.indexOf(':', idx + needle.length());
  if (idx < 0) return false;
  ++idx;
  while (idx < static_cast<int>(json.length()) &&
         (json[idx] == ' ' || json[idx] == '\t')) {
    ++idx;
  }
  uint32_t acc = 0;
  bool anyDigit = false;
  while (idx < static_cast<int>(json.length()) && json[idx] >= '0' && json[idx] <= '9') {
    acc = acc * 10U + static_cast<uint32_t>(json[idx] - '0');
    anyDigit = true;
    ++idx;
  }
  if (!anyDigit || acc == 0 || acc > 65535U) return false;
  out = static_cast<uint16_t>(acc);
  return true;
}

void emitRawChunkJson(EngineIoSocketClient& ws,
                      const EogSampleFrame* frames,
                      size_t count,
                      uint32_t seq,
                      const String& localIp,
                      int32_t rssi) {
  if (count == 0) return;

  bool chunkLoffOk = true;
  String json;
  json.reserve(count * 20 + 220);
  json += "{\"session_id\":\"";
  json += EOG_SESSION_ID;
  json += "\",\"device_id\":\"";
  json += EOG_DEVICE_ID;
  json += "\",\"fw_mode\":\"";
  json += EOG_FW_MODE_NAME;
  json += "\",\"ip\":\"";
  json += localIp;
  json += "\",\"rssi\":";
  json += String(rssi);
  json += ",\"seq\":";
  json += String(seq);
  json += ",\"timestamp_ms\":";
  json += String(frames[count - 1].timestampMs);
  json += ",\"sample_rate_sps\":";
  json += String(SAMPLING_RATE_SPS);
  json += ",\"h_eog_uv\":[";
  for (size_t i = 0; i < count; ++i) {
    if (i > 0) json += ",";
    json += String(rawCountToMicrovolts(frames[i].channels[0]), 2);
    if (frames[i].loffOk == 0) chunkLoffOk = false;
  }
  json += "],\"v_eog_uv\":[";
  for (size_t i = 0; i < count; ++i) {
    if (i > 0) json += ",";
    json += String(rawCountToMicrovolts(frames[i].channels[1]), 2);
  }
  json += "],\"lead_off_ok\":";
  json += (chunkLoffOk ? "true" : "false");
  json += ",\"simulated\":false,\"source\":\"wifi\"}";

  ws.emitEvent("raw_chunk", json);
}

// Dedicated Core 0 task: manages phone-hotspot Wi-Fi, UDP 4210 backend discovery,
// Engine.IO v4 WebSocket reconnects, and pure-raw chunk transmission without ever
// blocking Core 1's 250 SPS DRDY ISR or Mode 1 USB DATA: stream.
void wifiTransportTask(void* /*pvParams*/) {
  if (isPlaceholderValue(EOG_WIFI_SSID)) {
    Serial.println("INFO: Wi-Fi credentials unset (copy include/wifi_secrets.h.example -> include/wifi_secrets.h); running USB-only.");
    EogSampleFrame discard{};
    for (;;) {
      while (gNetQueue != nullptr && xQueueReceive(gNetQueue, &discard, 0) == pdTRUE) {
      }
      vTaskDelay(pdMS_TO_TICKS(250));
    }
  }

  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);
  WiFi.setAutoReconnect(true);
  WiFi.begin(EOG_WIFI_SSID, EOG_WIFI_PASSWORD);
  Serial.printf("INFO: Wi-Fi connecting to SSID=%s (UDP discovery port=%u)\n",
                EOG_WIFI_SSID, static_cast<unsigned int>(EOG_DISCOVERY_PORT));

  const bool staticHostConfigured = !isPlaceholderValue(EOG_WS_HOST);
  String backendHost = staticHostConfigured ? String(EOG_WS_HOST) : String("");
  uint16_t backendPort = EOG_WS_PORT;
  bool hasBackend = staticHostConfigured;

  WiFiUDP udp;
  bool udpStarted = false;
  EngineIoSocketClient ws;

  bool wasWifiConnected = false;
  uint32_t lastWifiRetryMs = millis();
  uint32_t lastDiscoverTxMs = 0;
  uint32_t lastWsRetryMs = 0;
  uint32_t wsFailStreak = 0;
  uint32_t rawSeq = 0;

  EogSampleFrame rawBuf[WS_RAW_CHUNK_MAX_FRAMES];
  size_t rawCount = 0;

  for (;;) {
    // 1. Drain any buffered DRDY frames immediately so Core 1 never fills gNetQueue.
    if (gNetQueue != nullptr) {
      EogSampleFrame item{};
      while (xQueueReceive(gNetQueue, &item, 0) == pdTRUE) {
        if (ws.connected() && ws.namespaceJoined()) {
          if (rawCount < WS_RAW_CHUNK_MAX_FRAMES) {
            rawBuf[rawCount++] = item;
          }
          if (rawCount >= WS_RAW_CHUNK_MAX_FRAMES) {
            emitRawChunkJson(ws, rawBuf, rawCount, ++rawSeq, WiFi.localIP().toString(), WiFi.RSSI());
            rawCount = 0;
          }
        } else {
          rawCount = 0;
        }
      }
    }

    const uint32_t now = millis();
    if (WiFi.status() != WL_CONNECTED) {
      if (wasWifiConnected) {
        wasWifiConnected = false;
        ws.disconnect();
        if (udpStarted) {
          udp.stop();
          udpStarted = false;
        }
        if (!staticHostConfigured) hasBackend = false;
        Serial.println("WARN: Wi-Fi disconnected; waiting to reconnect (USB/ADS1299 unaffected).");
      }
      if (now - lastWifiRetryMs >= 5000UL) {
        lastWifiRetryMs = now;
        WiFi.reconnect();
      }
      vTaskDelay(pdMS_TO_TICKS(50));
      continue;
    }

    if (!wasWifiConnected) {
      wasWifiConnected = true;
      Serial.printf("INFO: Wi-Fi connected ip=%s rssi=%ld dBm\n",
                    WiFi.localIP().toString().c_str(),
                    static_cast<long>(WiFi.RSSI()));
    }

    // 2. UDP LAN auto-discovery (skips only if EOG_WS_HOST is explicitly pinned).
    if (!hasBackend) {
      if (!udpStarted) {
        udpStarted = udp.begin(0) == 1;
      }
      if (udpStarted && now - lastDiscoverTxMs >= 2000UL) {
        lastDiscoverTxMs = now;
        String beacon = "{\"type\":\"eog_discover\",\"device_id\":\"";
        beacon += EOG_DEVICE_ID;
        beacon += "\",\"session_id\":\"";
        beacon += EOG_SESSION_ID;
        beacon += "\",\"fw_mode\":\"";
        beacon += EOG_FW_MODE_NAME;
        beacon += "\"}";

        const IPAddress subnetBroadcast = WiFi.broadcastIP();
        udp.beginPacket(subnetBroadcast, EOG_DISCOVERY_PORT);
        udp.write(reinterpret_cast<const uint8_t*>(beacon.c_str()), beacon.length());
        udp.endPacket();

        const IPAddress globalBroadcast(255, 255, 255, 255);
        if (globalBroadcast != subnetBroadcast) {
          udp.beginPacket(globalBroadcast, EOG_DISCOVERY_PORT);
          udp.write(reinterpret_cast<const uint8_t*>(beacon.c_str()), beacon.length());
          udp.endPacket();
        }
      }
      if (udpStarted) {
        int pktLen = udp.parsePacket();
        if (pktLen > 0) {
          char rx[320];
          int n = udp.read(rx, sizeof(rx) - 1);
          if (n > 0) {
            rx[n] = '\0';
            String reply(rx);
            String hostOut;
            uint16_t portOut = EOG_WS_PORT;
            if (reply.indexOf("\"eog_backend\"") >= 0 &&
                extractJsonString(reply, "host", hostOut)) {
              extractJsonUint(reply, "port", portOut);
              backendHost = hostOut;
              backendPort = portOut;
              hasBackend = true;
              wsFailStreak = 0;
              Serial.printf("INFO: Discovered backend ws://%s:%u%s\n",
                            backendHost.c_str(),
                            static_cast<unsigned int>(backendPort),
                            EOG_WS_PATH);
            }
          }
        }
      }
      vTaskDelay(pdMS_TO_TICKS(25));
      continue;
    }

    // 3. Persistent Engine.IO v4 WebSocket connection & pure-raw chunk emission.
    ws.poll();
    if (!ws.connected()) {
      rawCount = 0;
      if (now - lastWsRetryMs >= 3000UL) {
        lastWsRetryMs = now;
        const String localIp = WiFi.localIP().toString();
        if (ws.connect(backendHost.c_str(),
                       backendPort,
                       EOG_WS_PATH,
                       EOG_SESSION_ID,
                       EOG_DEVICE_ID,
                       localIp.c_str(),
                       WiFi.RSSI(),
                       EOG_FW_MODE_NAME)) {
          wsFailStreak = 0;
          Serial.printf("INFO: Wi-Fi Socket.IO connected -> %s:%u\n",
                        backendHost.c_str(),
                        static_cast<unsigned int>(backendPort));
        } else {
          ++wsFailStreak;
          if (!staticHostConfigured && wsFailStreak >= 3) {
            // Backend restarted or laptop IP changed — re-run UDP discovery automatically.
            hasBackend = false;
            wsFailStreak = 0;
            lastDiscoverTxMs = 0;
          }
        }
      }
      vTaskDelay(pdMS_TO_TICKS(20));
      continue;
    }

    if (ws.namespaceJoined() && rawCount >= WS_RAW_CHUNK_FRAMES) {
      emitRawChunkJson(ws, rawBuf, rawCount, ++rawSeq, WiFi.localIP().toString(), WiFi.RSSI());
      rawCount = 0;
    }
    vTaskDelay(pdMS_TO_TICKS(8));
  }
}

void initWifiTransport() {
  if (gNetQueue == nullptr) {
    gNetQueue = xQueueCreate(NET_QUEUE_LEN, sizeof(EogSampleFrame));
  }
  if (gWifiTaskHandle == nullptr) {
    xTaskCreatePinnedToCore(
        wifiTransportTask,
        "eog_wifi_io",
        8192,
        nullptr,
        1,
        &gWifiTaskHandle,
        0);  // Core 0: Wi-Fi/TCP stack; keeps Core 1 free for 250 SPS DRDY ISR + USB
  }
}
#endif

}  // namespace

void setup() {
  Serial.begin(115200);
  delay(100);

  pinMode(PIN_CS, OUTPUT);
  pinMode(PIN_DRDY, INPUT);
  pinMode(PIN_START, OUTPUT);
  pinMode(PIN_PWDN, OUTPUT);
  pinMode(PIN_LED_CARDIAC, OUTPUT);
  pinMode(PIN_LED_LOFF, OUTPUT);

  digitalWrite(PIN_CS, HIGH);
  digitalWrite(PIN_PWDN, HIGH);
  digitalWrite(PIN_START, LOW);
  digitalWrite(PIN_LED_CARDIAC, LOW);
  digitalWrite(PIN_LED_LOFF, LOW);

  SPI.begin(PIN_SCLK, PIN_MISO, PIN_MOSI, PIN_CS);
  configureAds1299();

#if EOG_ENABLE_WIFI
  initWifiTransport();
#endif

  gLastSampleMicros = micros();

  Serial.printf(
      "INFO: EOG Frontier ADS1299 ready | board=DevKitC-1-v1.1-MCN8R8 | flash=%luMB | psram=%s (%lu bytes)\n",
      static_cast<unsigned long>(ESP.getFlashChipSize() / (1024UL * 1024UL)),
      psramFound() ? "OK" : "MISSING",
      static_cast<unsigned long>(ESP.getPsramSize()));
  Serial.printf(
      "INFO: mode=%d | sps=%lu (CONFIG1=0x%02X) | self_test=%d | aux_ecg=%d\n",
      EOG_OPERATING_MODE,
      static_cast<unsigned long>(SAMPLING_RATE_SPS),
      CONFIG1_ACTIVE,
      EOG_SELF_TEST_MODE,
      EOG_AUX_ECG_MODE);
}

void loop() {
  if (gDrdyReady) {
    gDrdyReady = false;
    gLastSampleMicros = micros();
    EogSampleFrame frame{};
    if (!readAds1299Frame(frame)) {
      return;
    }

#if EOG_AUX_ECG_MODE
    // Auxiliary ECG session ONLY: adaptive Pan-Tompkins R-peak detection on CH1.
    const uint32_t latestAuxRrIntervalMs = gAuxRPeakDetector.processSample(frame.channels[0]);
    if (latestAuxRrIntervalMs > 0) {
      updateCardiacAlert(latestAuxRrIntervalMs);
    }
#else
    // Production EOG mode: cardiac LED hook stays idle (no ECG inference on EOG lock).
    const uint32_t latestAuxRrIntervalMs = 0;
    if (latestAuxRrIntervalMs > 0) {
      updateCardiacAlert(latestAuxRrIntervalMs);
    }
#endif

#if EOG_ENABLE_USB_SERIAL
    emitSerialCsv(frame);
#endif
#if EOG_ENABLE_WIFI
    if (gNetQueue != nullptr) {
      xQueueSend(gNetQueue, &frame, 0);  // Non-blocking handoff to Core 0 Wi-Fi task
    }
#endif
  }
}
