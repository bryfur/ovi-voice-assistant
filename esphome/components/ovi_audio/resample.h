#pragma once

#include <array>
#include <cmath>
#include <cstdint>

namespace esphome::ovi_audio {

inline int16_t to_int16(float x) { return static_cast<int16_t>(std::lround(std::fmax(-32768.0f, std::fmin(32767.0f, x)))); }

/// Windowed-sinc low-pass; cutoff is a fraction of the sample rate and the DC gain is `gain`.
template<int TAPS> std::array<float, TAPS> low_pass(float cutoff, float gain) {
  std::array<float, TAPS> h;
  float sum = 0;
  for (int i = 0; i < TAPS; i++) {
    float t = i - (TAPS - 1) / 2.0f;
    float sinc = t == 0 ? 2 * cutoff : std::sin(2 * float(M_PI) * cutoff * t) / (float(M_PI) * t);
    h[i] = sinc * (0.54f - 0.46f * std::cos(2 * float(M_PI) * i / (TAPS - 1)));
    sum += h[i];
  }
  for (float &v : h) v *= gain / sum;
  return h;
}

/// 48 kHz to 16 kHz, one sample out for every three in.
class Decimator {
 public:
  int16_t process(const int16_t *in, int stride) {
    for (int i = 0; i < 3; i++) {
      this->pos_ = (this->pos_ + 1) % TAPS;
      this->hist_[this->pos_] = this->hist_[this->pos_ + TAPS] = in[i * stride];
    }
    static const auto H = low_pass<TAPS>(7000.0f / 48000, 1);
    const float *x = &this->hist_[this->pos_ + 1];
    float y = 0;
    for (int i = 0; i < TAPS; i++) y += H[i] * x[i];
    return to_int16(y);
  }

 protected:
  static constexpr int TAPS = 60;
  float hist_[2 * TAPS]{};
  int pos_{0};
};

/// 16, 24 or 48 kHz to 48 kHz: `factor` samples out for every one in.
class Interpolator {
 public:
  void reset(int factor) {
    this->factor_ = factor;
    this->hist_ = {};
    this->h_ = low_pass<TAPS>(0.46f / factor, factor);
  }
  void process(float in, int16_t *out) {
    if (this->factor_ == 1) {
      *out = to_int16(in);
      return;
    }
    for (int i = PHASE - 1; i > 0; i--) this->hist_[i] = this->hist_[i - 1];
    this->hist_[0] = in;
    for (int p = 0; p < this->factor_; p++) {
      float y = 0;
      for (int i = 0; i * this->factor_ + p < TAPS; i++) y += this->h_[i * this->factor_ + p] * this->hist_[i];
      out[p] = to_int16(y);
    }
  }

 protected:
  static constexpr int TAPS = 48;
  static constexpr int PHASE = TAPS / 2;
  std::array<float, TAPS> h_{};
  std::array<float, PHASE> hist_{};
  int factor_{1};
};

}  // namespace esphome::ovi_audio
