#pragma once

#include "base.h"

namespace ovi_screens {

// ---------------------------------------------------------------------------
// Type
// ---------------------------------------------------------------------------

enum class Face : uint8_t { CLOCK, PRICE, CENTS, HUGE_, TITLE, HEAD, BODY, TEXT, STRONG, ICON_HUGE, ICON_BIG, ICON, PICTURE };

struct Glyph {
  uint32_t code, bitmap;
  int16_t advance, x, y, w, h, unused;
};

class Font {
 public:
  const Glyph *find(uint32_t code) const;
  int width(const std::string &text) const;
  /// Breaks the text into lines no wider than `width`; the last of `most` lines ends in "…" if there is more.
  std::vector<std::string> wrap(const std::string &text, int width, int most = 99) const;
  int height{0}, cap{0};  // the line, and where its capitals start

  const Glyph *glyphs{nullptr};
  int count{0};
};

/// The fonts, in the data that bake.py made.  It stays in use.
bool load_fonts(const uint8_t *data);
const Font &font(Face face);
const uint8_t *bitmap_of(const Glyph &glyph);
uint32_t next_letter(const char *&text);
std::string letter(uint32_t code);

/// A picture in memory, 16 bits a pixel.
struct Image {
  int width{0}, height{0};
  Bulk<uint16_t> pixels;
};

// ---------------------------------------------------------------------------
// Painting
// ---------------------------------------------------------------------------

/// Paints on a tile: a part of the screen held in internal RAM.  Everything is
/// given in screen coordinates and cut to the tile.  Alpha: 0 to 1.
class Painter {
 public:
  Painter(uint16_t *pixels, const Patch &area) : pixels(pixels), area(area), clip(area) {}

  void fill(const Patch &box, Color color, float alpha = 1);
  /// A rounded box; `fade` is its alpha at the bottom, as a part of that at the top.
  void box(const Patch &box, float radius, Color color, float alpha = 1, float fade = 1);
  void outline(const Patch &box, float radius, Color color, float alpha, float width = 1.5f);
  /// `soft`: rows over which the letters fade at the top and bottom of the clip.
  void text(const Font &font, const std::string &text, float x, float y, Color color, float alpha = 1, int soft = 0);
  void icon(Face size, uint32_t code, float cx, float cy, Color color, float alpha = 1);
  /// Part of a ring, clockwise from the top: 0 to 1.
  void ring(float cx, float cy, float radius, float width, float from, float to, Color color, float alpha = 1);
  void image(const Image &image, int x, int y, float radius = 0, float alpha = 1);
  /// Light falls on what is there.  256 = 1.0, tone mapped so that lights add up.
  void glow(float cx, float cy, float size, Color color, float amount);
  /// A line of light through heights given a column at a time, starting at `left`.
  struct Beam {
    float strength{1};
    bool lit{false};       // white hot with a wide glow, else thin
    float fill_to{-1};     // light spills to this height
    float fade_from{0};    // strength at the left end
    float ends{0};         // columns over which what spills fades in and out
    const float *along{nullptr};  // strength of every column, instead
  };
  void beam(int left, const float *heights, int count, Color color, const Beam &beam);

  uint16_t *pixels;
  Patch area, clip;

 protected:
  uint16_t *at_(int x, int y) const { return this->pixels + (y - this->area.top) * this->area.width() + x - this->area.left; }
};

/// Tables for light.  In internal RAM, as they are read for every pixel.
void setup_light();
const uint8_t *noise_row(int y);
uint8_t tone(int light);

}  // namespace ovi_screens
