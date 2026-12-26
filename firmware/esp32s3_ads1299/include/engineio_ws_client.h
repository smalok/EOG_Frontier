#pragma once
// ============================================================================
// Lightweight RFC 6455 WebSocket + Engine.IO v4 / Socket.IO v4 Client
// ============================================================================
// Uses only built-in ESP32 Arduino WiFiClient + mbedTLS (no external lib
// download required). Targets python-socketio AsyncServer on path /socket.io.
//
// SECURITY NOTE:
//   Uses plain WiFiClient for local isolated lab networks (ws://). Deploy
//   WiFiClientSecure with pinned TLS CA certificate (wss://) in production.
// ============================================================================

#include <Arduino.h>
#include <WiFi.h>
#include <WiFiClient.h>
#include "mbedtls/base64.h"
#include "mbedtls/sha1.h"

class EngineIoSocketClient {
 public:
  bool connected() { return wsOpen_ && client_.connected(); }
  bool namespaceJoined() const { return namespaceReady_; }

  bool connect(const char* host,
               uint16_t port,
               const char* path,
               const char* sessionId,
               const char* deviceId = "",
               const char* localIp = "",
               int32_t rssi = 0,
               const char* fwMode = "mode2_wifi") {
    disconnect();
    sessionId_ = sessionId;
    deviceId_ = deviceId ? deviceId : "";
    localIp_ = localIp ? localIp : "";
    rssi_ = rssi;
    fwMode_ = fwMode ? fwMode : "mode2_wifi";

    client_.setTimeout(1500);
    if (!client_.connect(host, port)) {
      return false;
    }

    // Generate 16-byte WebSocket nonce & base64-encode for Sec-WebSocket-Key.
    uint8_t nonce[16];
    for (size_t i = 0; i < sizeof(nonce); ++i) {
      nonce[i] = static_cast<uint8_t>(esp_random() & 0xFF);
    }
    unsigned char keyB64[32];
    size_t keyLen = 0;
    mbedtls_base64_encode(keyB64, sizeof(keyB64), &keyLen, nonce, sizeof(nonce));
    keyB64[keyLen] = '\0';

    client_.printf(
        "GET %s HTTP/1.1\r\n"
        "Host: %s:%u\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        "Sec-WebSocket-Key: %s\r\n"
        "Sec-WebSocket-Version: 13\r\n\r\n",
        path,
        host,
        static_cast<unsigned int>(port),
        reinterpret_cast<const char*>(keyB64));

    // Wait for HTTP 101 Switching Protocols response header.
    const uint32_t start = millis();
    String statusLine = "";
    bool headerDone = false;
    while (millis() - start < 4000) {
      if (client_.available()) {
        String line = client_.readStringUntil('\n');
        line.trim();
        if (statusLine.length() == 0) {
          statusLine = line;
        }
        if (line.length() == 0) {
          headerDone = true;
          break;
        }
      } else {
        delay(5);
      }
    }
    if (!headerDone || statusLine.indexOf("101") < 0) {
      client_.stop();
      return false;
    }

    wsOpen_ = true;
    namespaceReady_ = false;
    // Engine.IO v4: wait briefly for open packet "0{...}" then send Socket.IO connect "40".
    lastRxMs_ = millis();
    return true;
  }

  void disconnect() {
    if (client_.connected()) {
      client_.stop();
    }
    wsOpen_ = false;
    namespaceReady_ = false;
  }

  // Pump incoming RFC 6455 frames, answer Engine.IO pings ("2" -> "3"),
  // and complete Socket.IO namespace + join_session handshake.
  void poll() {
    if (!wsOpen_ || !client_.connected()) {
      wsOpen_ = false;
      namespaceReady_ = false;
      return;
    }
    // Engine.IO pings every ~25 s; treat >45 s of silence as a dead TCP link.
    if (millis() - lastRxMs_ > 45000UL) {
      disconnect();
      return;
    }
    while (client_.available() >= 2) {
      const uint8_t b0 = static_cast<uint8_t>(client_.read());
      const uint8_t b1 = static_cast<uint8_t>(client_.read());
      const uint8_t opcode = b0 & 0x0F;
      const bool masked = (b1 & 0x80) != 0;
      uint64_t payloadLen = b1 & 0x7F;

      if (payloadLen == 126) {
        if (!waitBytes(2)) break;
        payloadLen = (static_cast<uint64_t>(client_.read()) << 8) | client_.read();
      } else if (payloadLen == 127) {
        if (!waitBytes(8)) break;
        payloadLen = 0;
        for (int i = 0; i < 8; ++i) {
          payloadLen = (payloadLen << 8) | client_.read();
        }
      }

      uint8_t mask[4] = {0, 0, 0, 0};
      if (masked && waitBytes(4)) {
        for (int i = 0; i < 4; ++i) {
          mask[i] = static_cast<uint8_t>(client_.read());
        }
      }

      String msg;
      msg.reserve(payloadLen < 512 ? static_cast<size_t>(payloadLen) : 512);
      for (uint64_t i = 0; i < payloadLen; ++i) {
        if (!waitBytes(1)) break;
        uint8_t c = static_cast<uint8_t>(client_.read());
        if (masked) {
          c ^= mask[i & 3];
        }
        if (msg.length() < 1024) {
          msg += static_cast<char>(c);
        }
      }
      lastRxMs_ = millis();

      if (opcode == 0x08) {  // Close
        disconnect();
        return;
      }
      if (opcode == 0x09) {  // WebSocket ping -> pong
        sendFrame(0x0A, msg.c_str(), msg.length());
        continue;
      }
      if (opcode == 0x01 && msg.length() > 0) {
        handleEngineIoText(msg);
      }
    }
  }

  // Emit Socket.IO event: 42["<eventName>",<jsonPayload>]
  bool emitEvent(const char* eventName, const String& jsonPayload) {
    if (!connected() || !namespaceReady_) {
      return false;
    }
    String packet;
    packet.reserve(jsonPayload.length() + strlen(eventName) + 12);
    packet += "42[\"";
    packet += eventName;
    packet += "\",";
    packet += jsonPayload;
    packet += "]";
    return sendFrame(0x01, packet.c_str(), packet.length());
  }

 private:
  void handleEngineIoText(const String& msg) {
    if (msg.startsWith("0")) {
      // Engine.IO open -> connect Socket.IO default namespace
      sendFrame(0x01, "40", 2);
    } else if (msg == "2") {
      // Engine.IO ping -> pong
      sendFrame(0x01, "3", 1);
    } else if (msg.startsWith("40")) {
      namespaceReady_ = true;
      String joinJson;
      joinJson.reserve(160);
      joinJson += "{\"session_id\":\"";
      joinJson += sessionId_;
      joinJson += "\",\"role\":\"device\",\"device_id\":\"";
      joinJson += deviceId_;
      joinJson += "\",\"ip\":\"";
      joinJson += localIp_;
      joinJson += "\",\"rssi\":";
      joinJson += String(rssi_);
      joinJson += ",\"fw_mode\":\"";
      joinJson += fwMode_;
      joinJson += "\"}";
      emitEvent("join_session", joinJson);
    }
  }

  bool waitBytes(size_t count) {
    const uint32_t start = millis();
    while (static_cast<size_t>(client_.available()) < count) {
      if (millis() - start > 1000) return false;
      delay(1);
    }
    return true;
  }

  // RFC 6455 masked client frame transmission.
  bool sendFrame(uint8_t opcode, const char* data, size_t len) {
    if (!client_.connected()) return false;

    uint8_t header[14];
    size_t hdrLen = 0;
    header[hdrLen++] = static_cast<uint8_t>(0x80 | (opcode & 0x0F));  // FIN=1

    if (len <= 125) {
      header[hdrLen++] = static_cast<uint8_t>(0x80 | len);
    } else if (len <= 65535) {
      header[hdrLen++] = static_cast<uint8_t>(0x80 | 126);
      header[hdrLen++] = static_cast<uint8_t>((len >> 8) & 0xFF);
      header[hdrLen++] = static_cast<uint8_t>(len & 0xFF);
    } else {
      header[hdrLen++] = static_cast<uint8_t>(0x80 | 127);
      for (int i = 7; i >= 0; --i) {
        header[hdrLen++] = static_cast<uint8_t>((static_cast<uint64_t>(len) >> (i * 8)) & 0xFF);
      }
    }

    uint8_t mask[4];
    for (int i = 0; i < 4; ++i) {
      mask[i] = static_cast<uint8_t>(esp_random() & 0xFF);
      header[hdrLen++] = mask[i];
    }

    client_.write(header, hdrLen);

    // Send masked payload in 256-byte chunks to avoid large stack buffers.
    uint8_t chunk[256];
    size_t offset = 0;
    while (offset < len) {
      size_t n = len - offset;
      if (n > sizeof(chunk)) n = sizeof(chunk);
      for (size_t i = 0; i < n; ++i) {
        chunk[i] = static_cast<uint8_t>(data[offset + i]) ^ mask[(offset + i) & 3];
      }
      client_.write(chunk, n);
      offset += n;
    }
    return true;
  }

  WiFiClient client_;
  const char* sessionId_ = "live-eog-01";
  const char* deviceId_ = "";
  String localIp_ = "";
  int32_t rssi_ = 0;
  const char* fwMode_ = "mode2_wifi";
  bool wsOpen_ = false;
  bool namespaceReady_ = false;
  uint32_t lastRxMs_ = 0;
};
