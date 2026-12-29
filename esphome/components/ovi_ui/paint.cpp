#ifdef __riscv
#pragma GCC optimize("O3")
#endif

#include "paint.h"

#include <iterator>
#include <cstdlib>
#include <cstring>

namespace ovi_screens {

// ---------------------------------------------------------------------------
// Type
// ---------------------------------------------------------------------------

static const uint8_t *data_;
static Font fonts_[int(Face::PICTURE) + 1];

bool load_fonts(const uint8_t *data) {
  if (memcmp(data, "OVI1", 4) != 0) return false;
  data_ = data;
  int count = std::min<int>(data[4] | data[5] << 8, std::size(fonts_));
  for (int i = 0; i < count; i++) {
    const uint8_t *h = data + 6 + 12 * i;
    auto &f = fonts_[i];
    f.height = int16_t(h[2] | h[3] << 8), f.cap = int16_t(h[4] | h[5] << 8), f.count = h[6] | h[7] << 8;
    uint32_t offset = h[8] | h[9] << 8 | h[10] << 16 | uint32_t(h[11]) << 24;
    auto *table = static_cast<Glyph *>(bulk_alloc(sizeof(Glyph) * f.count));  // the data need not be aligned
    memcpy(table, data + offset, sizeof(Glyph) * f.count);
    f.glyphs = table;
  }
  return true;
}
const Font &font(Face face) { return fonts_[int(face)]; }
const uint8_t *bitmap_of(const Glyph &glyph) { return data_ + glyph.bitmap; }

const Glyph *Font::find(uint32_t code) const {
  int low = 0, high = this->count - 1;
  while (low <= high) {
    int middle = (low + high) / 2;
    if (this->glyphs[middle].code == code) return &this->glyphs[middle];
    if (this->glyphs[middle].code < code) low = middle + 1; else high = middle - 1;
  }
  return nullptr;
}

uint32_t next_letter(const char *&text) {
  uint8_t first = *text++;
  int more = first >= 0xF0 ? 3 : first >= 0xE0 ? 2 : first >= 0xC0 ? 1 : 0;
  uint32_t code = more == 0 ? first : first & (0x3F >> more);
  while (more-- > 0 && *text != '\0') code = code << 6 | (*text++ & 0x3F);
  return code;
}
std::string letter(uint32_t code) {
  std::string s;
  if (code < 0x80) return std::string(1, char(code));
  if (code < 0x800) {
    s += char(0xC0 | code >> 6);
  } else {
    s += char(0xE0 | code >> 12);
    s += char(0x80 | (code >> 6 & 0x3F));
  }
  return s += char(0x80 | (code & 0x3F));
}

int Font::width(const std::string &text) const {
  int width = 0;
  for (const char *c = text.c_str(); *c != '\0';) {
    if (const Glyph *g = this->find(next_letter(c))) width += g->advance;
  }
  return width;
}

std::vector<std::string> Font::wrap(const std::string &text, int width, int most) const {
  std::vector<std::string> lines;
  std::string line;
  size_t at = 0;
  bool more = false;
  auto cut = [&](std::string s, const char *end) {
    while (!s.empty() && this->width(s + end) > width) {
      do s.pop_back(); while (!s.empty() && (s.back() & 0xC0) == 0x80);
    }
    return s + end;
  };
  while (at <= text.size()) {
    size_t end = text.find_first_of(" \n", at);
    if (end == std::string::npos) end = text.size();
    std::string word = text.substr(at, end - at), tried = line.empty() ? word : line + " " + word;
    if (!line.empty() && this->width(tried) > width) {
      if ((int) lines.size() == most - 1) { more = true; break; }
      lines.push_back(line);
      line = word;
    } else {
      line = tried;
    }
    if (end < text.size() && text[end] == '\n') {
      if ((int) lines.size() == most - 1) { more = end + 1 < text.size(); break; }
      lines.push_back(line);
      line.clear();
    }
    at = end + 1;
  }
  lines.push_back(more ? cut(line, "…") : this->width(line) > width ? cut(line, "…") : line);
  return lines;
}

// ---------------------------------------------------------------------------
// Pixels
// ---------------------------------------------------------------------------

static constexpr uint8_t BAYER[8][8] = {
    {0, 32, 8, 40, 2, 34, 10, 42},    {48, 16, 56, 24, 50, 18, 58, 26}, {12, 44, 4, 36, 14, 46, 6, 38},
    {60, 28, 52, 20, 62, 30, 54, 22}, {3, 35, 11, 43, 1, 33, 9, 41},    {51, 19, 59, 27, 49, 17, 57, 25},
    {15, 47, 7, 39, 13, 45, 5, 37},   {63, 31, 55, 23, 61, 29, 53, 21}};
const uint8_t *noise_row(int y) { return BAYER[y & 7]; }

static uint8_t tone_[2048];
static uint16_t thin_[2 * 16 * 7], core_[2 * 16 * 12], wide_[2 * 16 * 72], spot_[256];
uint8_t tone(int light) { return tone_[std::clamp(light, 0, 2047)]; }

static float bell(float x, float width) { return std::exp(-0.5f * (x / width) * (x / width)); }

void setup_light() {
  for (int i = 0; i < 16 * 7; i++) {
    float d = i / 16.0f;
    thin_[2 * i] = 256 * (0.75f * bell(d, 0.75f) + 0.18f * bell(d, 2.7f)) * (1 - smooth(4.5f, 7, d));
  }
  for (int i = 0; i < 16 * 12; i++) {
    float d = i / 16.0f;
    core_[2 * i] = 256 * 1.1f * bell(d, 2.6f), core_[2 * i + 1] = 256 * 1.5f * bell(d, 1.15f);
  }
  for (int i = 0; i < 16 * 72; i++) {
    float d = i / 16.0f;
    wide_[2 * i] = 256 * (0.46f * bell(d, 8) + 0.19f * bell(d, 24)) * (1 - smooth(50, 72, d));
  }
  for (int i = 0; i < 256; i++) {  // by squared distance
    float d = std::sqrt(i / 255.0f);
    spot_[i] = 256 * (0.8f * bell(d, 0.36f) + 2.4f * bell(d, 0.085f)) * (1 - smooth(0.7f, 1, d));
  }
  for (int i = 0; i < 2048; i++) tone_[i] = std::lround(255 * (1 - std::exp(-i / 256.0f * 1.25f)));
}

// `a`: 0 to 256
static inline uint16_t cover(uint16_t under, int r, int g, int b, int a) {
  int ur = under >> 11, ug = under >> 5 & 63, ub = under & 31;
  return (ur + ((r - ur) * a + 128 >> 8)) << 11 | (ug + ((g - ug) * a + 128 >> 8)) << 5 | (ub + ((b - ub) * a + 128 >> 8));
}
static inline uint16_t shine(uint16_t pixel, int r, int g, int b, int noise) {
  int red = pixel >> 11 << 3, green = (pixel >> 5 & 63) << 2, blue = (pixel & 31) << 3;
  red += (tone_[r] * (256 - red) >> 8) + (noise >> 3);
  green += (tone_[g] * (256 - green) >> 8) + (noise >> 4);
  blue += (tone_[b] * (256 - blue) >> 8) + (noise >> 3);
  return std::min(red >> 3, 31) << 11 | std::min(green >> 2, 63) << 5 | std::min(blue >> 3, 31);
}

void Painter::fill(const Patch &box, Color color, float alpha) {
  Patch part = box.cut(this->clip);
  int a = 256 * std::min(alpha, 1.0f);
  if (part.empty() || a <= 0) return;
  int r = color.r >> 3, g = color.g >> 2, b = color.b >> 3;
  for (int y = part.top; y < part.bottom; y++) {
    uint16_t *p = this->at_(part.left, y);
    if (a >= 256) {
      std::fill(p, p + part.width(), uint16_t(r << 11 | g << 5 | b));
    } else {
      for (int x = part.width(); x > 0; x--, p++) *p = cover(*p, r, g, b, a);
    }
  }
}

// How far row y of a rounded box is pushed in, and how much of the pixel there is covered
static inline float inset(float radius, float from_edge) {
  float d = radius - from_edge;
  return d <= 0 ? 0 : radius - std::sqrt(std::max(0.0f, radius * radius - d * d));
}

void Painter::box(const Patch &box, float radius, Color color, float alpha, float fade) {
  Patch part = box.cut(this->clip);
  if (part.empty() || alpha <= 0) return;
  radius = std::min({radius, box.width() / 2.0f, box.height() / 2.0f});
  int r = color.r >> 3, g = color.g >> 2, b = color.b >> 3;
  for (int y = part.top; y < part.bottom; y++) {
    float along = float(y - box.top) / std::max(1, box.height()), a = 256 * alpha * (1 + (fade - 1) * along);
    float in = inset(radius, std::min(y - box.top, box.bottom - 1 - y) + 0.5f);
    int whole = std::ceil(in), edge = a * (whole - in), full = std::min(a, 256.0f);
    int from = box.left + whole, to = box.right - whole;
    if (edge > 0) {
      for (int x : {from - 1, to}) {
        if (x >= part.left && x < part.right) *this->at_(x, y) = cover(*this->at_(x, y), r, g, b, edge);
      }
    }
    from = std::max(from, part.left), to = std::min(to, part.right);
    if (from >= to) continue;
    uint16_t *p = this->at_(from, y);
    if (full >= 256) {
      std::fill(p, p + to - from, uint16_t(r << 11 | g << 5 | b));
    } else {
      const uint8_t *noise = BAYER[y & 7];
      for (int x = from; x < to; x++, p++) *p = cover(*p, r, g, b, std::max(0, full + (noise[x & 7] >> 4) - 2));
    }
  }
}

void Painter::outline(const Patch &box, float radius, Color color, float alpha, float width) {
  Patch part = box.cut(this->clip);
  if (part.empty() || alpha <= 0) return;
  radius = std::min({radius, box.width() / 2.0f, box.height() / 2.0f});
  int r = color.r >> 3, g = color.g >> 2, b = color.b >> 3;
  float hx = box.width() / 2.0f, hy = box.height() / 2.0f, cx = box.left + hx, cy = box.top + hy;
  int band = std::ceil(radius) + 1;
  for (int y = part.top; y < part.bottom; y++) {
    bool middle = y >= box.top + band && y < box.bottom - band;
    for (int x = part.left; x < part.right; x++) {
      if (middle && x > box.left + width + 1 && x < box.right - width - 2) x = std::min<int>(box.right - width - 2, part.right);
      if (x >= part.right) break;
      float dx = std::fabs(x + 0.5f - cx) - (hx - radius), dy = std::fabs(y + 0.5f - cy) - (hy - radius);
      float d = dx > 0 && dy > 0 ? std::sqrt(dx * dx + dy * dy) - radius : std::max(dx, dy) - radius;
      float in = std::min(0.5f - d, d + width + 0.5f);
      if (in > 0) *this->at_(x, y) = cover(*this->at_(x, y), r, g, b, 256 * alpha * std::min(in, 1.0f));
    }
  }
}

void Painter::text(const Font &font, const std::string &text, float x, float y, Color color, float alpha, int soft) {
  int a = 256 * std::min(alpha, 1.0f), top = std::lround(y);
  if (a <= 0 || top >= this->area.bottom || top + font.height * 5 / 4 < this->area.top) return;
  int r = color.r >> 3, g = color.g >> 2, b = color.b >> 3, at = std::lround(x);
  for (const char *c = text.c_str(); *c != '\0';) {
    const Glyph *glyph = font.find(next_letter(c));
    if (glyph == nullptr) continue;
    int left = at + glyph->x, above = top + glyph->y, stride = (glyph->w + 1) / 2;
    at += glyph->advance;
    Patch part = Patch{left, above, left + glyph->w, above + glyph->h}.cut(this->clip).cut(this->area);
    if (part.empty()) continue;
    const uint8_t *bits = bitmap_of(*glyph);
    for (int row = part.top; row < part.bottom; row++) {
      int strength = a;
      if (soft > 0) strength = strength * std::clamp(std::min(row - this->clip.top + 1, this->clip.bottom - row), 0, soft) / soft;
      const uint8_t *line = bits + (row - above) * stride;
      uint16_t *p = this->at_(part.left, row);
      for (int i = part.left - left; i < part.right - left; i++, p++) {
        int v = i & 1 ? line[i >> 1] & 15 : line[i >> 1] >> 4;
        if (v != 0) *p = cover(*p, r, g, b, v * 17 * strength + 255 >> 8);
      }
    }
  }
}

void Painter::icon(Face size, uint32_t code, float cx, float cy, Color color, float alpha) {
  const Font &f = font(size);
  const Glyph *g = f.find(code);
  if (g == nullptr) return;
  this->text(f, letter(code), cx - g->advance / 2.0f, cy - g->y - g->h / 2.0f, color, alpha);
}

void Painter::ring(float cx, float cy, float radius, float width, float from, float to, Color color, float alpha) {
  float outer = radius + width / 2 + 1, inner = radius - width / 2 - 1;
  Patch part = Patch{int(cx - outer), int(cy - outer), int(cx + outer) + 2, int(cy + outer) + 2}.cut(this->clip);
  if (part.empty() || alpha <= 0 || to <= from) return;
  int r = color.r >> 3, g = color.g >> 2, b = color.b >> 3;
  bool whole = to - from >= 1;
  constexpr float TURN = 6.2831853f;
  float ends[2][2] = {{cx + radius * std::sin(from * TURN), cy - radius * std::cos(from * TURN)},
                      {cx + radius * std::sin(to * TURN), cy - radius * std::cos(to * TURN)}};
  for (int y = part.top; y < part.bottom; y++) {
    float dy = y + 0.5f - cy, o = outer * outer - dy * dy, i = inner * inner - dy * dy;
    if (o <= 0) continue;
    o = std::sqrt(o), i = inner > 0 && i > 0 ? std::sqrt(i) : 0;
    for (int side = 0; side < (i > 0 ? 2 : 1); side++) {
      int left = i > 0 ? (side == 0 ? std::floor(cx - o) : std::floor(cx + i)) : std::floor(cx - o);
      int right = i > 0 ? (side == 0 ? std::ceil(cx - i) : std::ceil(cx + o)) : std::ceil(cx + o);
      for (int x = std::max(left, part.left); x < std::min(right, part.right); x++) {
        float dx = x + 0.5f - cx, d = width / 2 + 0.5f - std::fabs(std::sqrt(dx * dx + dy * dy) - radius);
        if (d <= 0) continue;
        if (!whole) {
          float angle = std::atan2(dx, -dy) / TURN;
          if (angle < 0) angle += 1;
          if (angle < from || angle > to) {  // round ends
            float best = 1e9f;
            for (auto &e : ends) best = std::min(best, (x + 0.5f - e[0]) * (x + 0.5f - e[0]) + (y + 0.5f - e[1]) * (y + 0.5f - e[1]));
            d = width / 2 + 0.5f - std::sqrt(best);
            if (d <= 0) continue;
          }
        }
        *this->at_(x, y) = cover(*this->at_(x, y), r, g, b, 256 * alpha * std::min(d, 1.0f));
      }
    }
  }
}

void Painter::image(const Image &image, int left, int top, float radius, float alpha) {
  Patch box = rect(left, top, image.width, image.height), part = box.cut(this->clip);
  if (part.empty() || image.pixels.empty() || alpha <= 0) return;
  int a = 256 * std::min(alpha, 1.0f);
  for (int y = part.top; y < part.bottom; y++) {
    float in = radius > 0 ? inset(radius, std::min(y - box.top, box.bottom - 1 - y) + 0.5f) : 0;
    int whole = std::ceil(in), edge = a * (whole - in);
    const uint16_t *source = image.pixels.data() + (y - top) * image.width - left;
    auto lay = [&](int x, int amount) {
      uint16_t s = source[x], *p = this->at_(x, y);
      *p = cover(*p, s >> 11, s >> 5 & 63, s & 31, amount);
    };
    int from = box.left + whole, to = box.right - whole;
    if (edge > 0 && from - 1 >= part.left && from - 1 < part.right) lay(from - 1, edge);
    if (edge > 0 && to >= part.left && to < part.right) lay(to, edge);
    from = std::max(from, part.left), to = std::min(to, part.right);
    if (from >= to) continue;
    if (a >= 256) {
      memcpy(this->at_(from, y), source + from, (to - from) * 2);
    } else {
      for (int x = from; x < to; x++) lay(x, a);
    }
  }
}

void Painter::glow(float cx, float cy, float size, Color color, float amount) {
  Patch part = Patch{int(cx - size), int(cy - size), int(cx + size) + 2, int(cy + size) + 2}.cut(this->clip);
  int strength = 256 * amount;
  if (part.empty() || strength <= 0) return;
  int r = color.r, g = color.g, b = color.b;
  float square = size * size, inverse = 256 * 255 / square;
  for (int y = part.top; y < part.bottom; y++) {
    float dy = y - cy, left = square - dy * dy;
    if (left <= 0) continue;
    left = std::sqrt(left);
    int from = std::max(part.left, (int) std::ceil(cx - left)), to = std::min(part.right, (int) (cx + left) + 1);
    const uint8_t *noise = BAYER[y & 7];
    uint16_t *p = this->at_(from, y);
    for (int x = from; x < to; x++, p++) {
      float dx = x - cx;
      int light = spot_[std::min(int((dx * dx + dy * dy) * inverse) >> 8, 255)] * strength >> 8, white = std::max(light - 230, 0);
      *p = shine(*p, std::min((light * r >> 8) + white, 2047), std::min((light * g >> 8) + white, 2047),
                 std::min((light * b >> 8) + white, 2047), noise[x & 7]);
    }
  }
}

void Painter::beam(int left, const float *heights, int count, Color color, const Beam &beam) {
  int first = std::max(this->clip.left, left), last = std::min(this->clip.right, left + count);
  int stride = this->area.width();
  auto at = [&](int i) { return heights[std::clamp(i, 0, count - 1)]; };
  for (int x = first; x < last; x++) {
    int i = x - left;
    float along = count > 1 ? float(i) / (count - 1) : 1;
    int amount = 256 * beam.strength * (beam.along ? beam.along[i] : beam.fade_from + (1 - beam.fade_from) * along * std::sqrt(along));
    if (beam.ends > 0) amount *= smooth(-4, 26, std::min(i, count - 1 - i));
    if (amount <= 0) continue;
    const uint8_t *noise = BAYER[x & 7];
    float y = at(i);
    auto stroke = [&](float middle, float slope, const uint16_t *profile, int radius) {
      float lean = std::max(1 / std::sqrt(1 + slope * slope), 0.1f);  // a steep line covers more of a column
      int from = std::max(this->clip.top, (int) std::ceil(middle - radius / lean));
      int to = std::min(this->clip.bottom - 1, (int) (middle + radius / lean));
      int d = (from - middle) * lean * 4096, step = lean * 4096, limit = radius * 16 - 1;
      if (from > to) return;
      uint16_t *p = this->at_(x, from);
      for (int row = from; row <= to; row++, d += step, p += stride) {
        int k = std::min(std::abs(d) >> 8, limit), colored = profile[2 * k] * amount >> 8, white = profile[2 * k + 1] * amount >> 8;
        if ((colored | white) != 0) {
          *p = shine(*p, (colored * color.r >> 8) + white, (colored * color.g >> 8) + white, (colored * color.b >> 8) + white, noise[row & 7]);
        }
      }
    };
    if (beam.fill_to >= 0) {
      float to = beam.fill_to, length = std::max(1.0f, std::fabs(y - to));
      int from = std::max<int>(std::min(y, to), this->clip.top), end = std::min<int>(std::max(y, to), this->clip.bottom - 1);
      int spill = 62 * amount / 256;
      if (beam.ends > 0) spill *= smooth(0, beam.ends, std::min(i, count - 1 - i));
      int t = 65536 * (1 - std::fabs(from - y) / length), step = (y < to ? -65536 : 65536) / length;
      uint16_t *p = from <= end ? this->at_(x, from) : nullptr;
      for (int row = from; row <= end; row++, t += step, p += stride) {
        int part = std::clamp(t, 0, 65535) >> 8, light = spill * part * part >> 16;
        if (light > 0) *p = shine(*p, light * color.r >> 8, light * color.g >> 8, light * color.b >> 8, noise[row & 7]);
      }
    }
    if (beam.lit) {
      stroke((at(i + 5) + y + at(i - 5)) / 3, (at(i + 16) - at(i - 16)) / 32, wide_, 72);
      stroke(y, (at(i + 1) - at(i - 1)) / 2, core_, 12);
    } else {
      stroke(y, (at(i + 1) - at(i - 1)) / 2, thin_, 7);
    }
  }
}

}  // namespace ovi_screens
