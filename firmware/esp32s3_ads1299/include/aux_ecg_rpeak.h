#pragma once
// ============================================================================
// Auxiliary Cardiac R-Peak Detector (Lightweight Pan-Tompkins Style)
// ============================================================================
// IMPORTANT:
//   Strictly gated to auxiliary ECG evaluation sessions (EOG_AUX_ECG_MODE=1).
//   Production neurodegenerative EOG screening remains strictly locked to
//   CH1 (H-EOG) and CH2 (V-EOG) with CH3-CH8 powered down (0x81).
// ============================================================================

#include <stdint.h>
#include <stdlib.h>

class AuxEcgRPeakDetector {
 public:
  explicit AuxEcgRPeakDetector(uint32_t sampleRateSps = 250)
      : sampleRateSps_(sampleRateSps == 0 ? 250 : sampleRateSps),
        refractorySamples_((sampleRateSps_ * 200UL) / 1000UL),
        mwiWindow_(sampleRateSps_ >= 200 ? (sampleRateSps_ * 120UL) / 1000UL : 16) {
    if (mwiWindow_ > kMaxMwiWindow) {
      mwiWindow_ = kMaxMwiWindow;
    }
    reset();
  }

  void reset() {
    prevSample_ = 0;
    prevDiff_ = 0;
    mwiSum_ = 0;
    mwiIndex_ = 0;
    sampleIndex_ = 0;
    lastPeakSample_ = 0;
    hasPeak_ = false;
    signalPeak_ = 1000.0f;
    noisePeak_ = 100.0f;
    threshold_ = 400.0f;
    for (size_t i = 0; i < kMaxMwiWindow; ++i) {
      mwiBuf_[i] = 0.0f;
    }
  }

  // Feeds one auxiliary ECG sample (signed 24-bit ADC count).
  // Returns measured R-R interval in milliseconds when a valid R-peak is
  // detected, or 0 otherwise.
  uint32_t processSample(int32_t sample) {
    sampleIndex_++;

    // 1. High-pass / derivative accentuation of QRS slope
    const float diff = static_cast<float>(sample - prevSample_);
    prevSample_ = sample;

    // 2. Smooth 2-tap difference + squaring to emphasize QRS energy
    const float slope = 0.5f * (diff + prevDiff_);
    prevDiff_ = diff;
    const float squared = (slope * slope) * 1e-6f;  // Scale 24-bit counts safely

    // 3. Moving-window integration (~120 ms window)
    mwiSum_ -= mwiBuf_[mwiIndex_];
    mwiBuf_[mwiIndex_] = squared;
    mwiSum_ += squared;
    mwiIndex_ = (mwiIndex_ + 1) % mwiWindow_;
    const float integrated = mwiSum_ / static_cast<float>(mwiWindow_);

    // 4. Adaptive Pan-Tompkins threshold with 200 ms refractory period
    const bool pastRefractory =
        !hasPeak_ || ((sampleIndex_ - lastPeakSample_) >= refractorySamples_);

    if (integrated > threshold_ && pastRefractory) {
      signalPeak_ = 0.125f * integrated + 0.875f * signalPeak_;
      updateThreshold();

      uint32_t rrMs = 0;
      if (hasPeak_) {
        const uint32_t deltaSamples = sampleIndex_ - lastPeakSample_;
        rrMs = static_cast<uint32_t>(
            (static_cast<uint64_t>(deltaSamples) * 1000ULL) / sampleRateSps_);
      }
      hasPeak_ = true;
      lastPeakSample_ = sampleIndex_;
      return rrMs;
    }

    noisePeak_ = 0.125f * integrated + 0.875f * noisePeak_;
    updateThreshold();
    return 0;
  }

 private:
  void updateThreshold() {
    threshold_ = noisePeak_ + 0.25f * (signalPeak_ - noisePeak_);
    if (threshold_ < 1.0f) {
      threshold_ = 1.0f;
    }
  }

  static constexpr size_t kMaxMwiWindow = 64;

  uint32_t sampleRateSps_;
  uint32_t refractorySamples_;
  size_t mwiWindow_;
  int32_t prevSample_;
  float prevDiff_;
  float mwiBuf_[kMaxMwiWindow];
  float mwiSum_;
  size_t mwiIndex_;
  uint32_t sampleIndex_;
  uint32_t lastPeakSample_;
  bool hasPeak_;
  float signalPeak_;
  float noisePeak_;
  float threshold_;
};
