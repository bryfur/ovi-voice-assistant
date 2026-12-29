#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace ovi_screens {

static constexpr int WIDTH = 1024, HEIGHT = 600;

// ---------------------------------------------------------------------------
// The platform: the panel, or a PC for pictures of the screens
// ---------------------------------------------------------------------------

uint32_t now_ms();
uint32_t now_us();
/// Room for bulk data.  Never internal RAM: WiFi and audio live there, and
/// malloc puts anything below 16 kB in it.
void *bulk_alloc(size_t bytes);
void bulk_free(void *data);

template<typename T> struct BulkAllocator {
  using value_type = T;
  BulkAllocator() = default;
  template<typename U> BulkAllocator(const BulkAllocator<U> &) {}
  T *allocate(size_t n) { return static_cast<T *>(bulk_alloc(n * sizeof(T))); }
  void deallocate(T *p, size_t) { bulk_free(p); }
  template<typename U> bool operator==(const BulkAllocator<U> &) const { return true; }
};
template<typename T> using Bulk = std::vector<T, BulkAllocator<T>>;

// ---------------------------------------------------------------------------
// Small types
// ---------------------------------------------------------------------------

struct Color {
  uint8_t r{255}, g{255}, b{255};
  bool operator==(const Color &) const = default;
};
constexpr Color hex(uint32_t c) { return {uint8_t(c >> 16), uint8_t(c >> 8), uint8_t(c)}; }
inline Color mix(Color a, Color b, float t) {
  t = std::clamp(t, 0.0f, 1.0f);
  return {uint8_t(a.r + (b.r - a.r) * t), uint8_t(a.g + (b.g - a.g) * t), uint8_t(a.b + (b.b - a.b) * t)};
}
inline float smooth(float from, float to, float x) {
  x = std::clamp((x - from) / (to - from), 0.0f, 1.0f);
  return x * x * (3 - 2 * x);
}

/// A rectangle; right and bottom are outside it.
struct Patch {
  int left{0}, top{0}, right{0}, bottom{0};
  int width() const { return this->right - this->left; }
  int height() const { return this->bottom - this->top; }
  int area() const { return this->empty() ? 0 : this->width() * this->height(); }
  bool empty() const { return this->left >= this->right || this->top >= this->bottom; }
  bool has(int x, int y) const { return x >= this->left && x < this->right && y >= this->top && y < this->bottom; }
  Patch cut(const Patch &o) const {
    return {std::max(this->left, o.left), std::max(this->top, o.top), std::min(this->right, o.right), std::min(this->bottom, o.bottom)};
  }
  Patch with(const Patch &o) const {
    if (this->empty()) return o;
    if (o.empty()) return *this;
    return {std::min(this->left, o.left), std::min(this->top, o.top), std::max(this->right, o.right), std::max(this->bottom, o.bottom)};
  }
  Patch moved(int x, int y) const { return {this->left + x, this->top + y, this->right + x, this->bottom + y}; }
  Patch grown(int by) const { return {this->left - by, this->top - by, this->right + by, this->bottom + by}; }
  bool operator==(const Patch &) const = default;
};
static constexpr Patch SCREEN{0, 0, WIDTH, HEIGHT};
inline Patch rect(int x, int y, int w, int h) { return {x, y, x + w, y + h}; }

/// A number on its way to another one.
struct Glide {
  float now{0}, to{0}, speed{12};  // speed: how much of the way per second, roughly
  Glide() = default;
  Glide(float value, float speed = 12) : now(value), to(value), speed(speed) {}
  void jump(float value) { this->now = this->to = value; }
  /// True while it moves.
  bool step(float seconds, float close = 0.01f) {
    if (this->now == this->to) return false;
    this->now += (this->to - this->now) * (1 - std::exp(-this->speed * seconds));
    if (std::fabs(this->to - this->now) < close) this->now = this->to;
    return true;
  }
  operator float() const { return this->now; }
};

// ---------------------------------------------------------------------------
// The look: one family of type, light on black
// ---------------------------------------------------------------------------

namespace look {
static constexpr Color WHITE{255, 255, 255}, SOFT = hex(0xB9C0D0), DIM = hex(0x70788E), FAINT = hex(0x3A4052), NIGHT = hex(0x04050A);
static constexpr Color MINT = hex(0x46FFB0), SKY = hex(0x3CBEFF), VIOLET = hex(0x9B7BFF), CORAL = hex(0xFF4860), AMBER = hex(0xFFA23C), ROSE = hex(0xFF5AA8);
}  // namespace look

}  // namespace ovi_screens
