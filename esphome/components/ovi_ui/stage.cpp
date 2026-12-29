#ifdef __riscv
#pragma GCC optimize("O3")
#endif

#include "stage.h"
#include "icons.h"

#include <cstring>

namespace ovi_screens {

const char *const PAGES[] = {"alarms", "timers", "weather", "home", "stocks", "music", nullptr};

// ---------------------------------------------------------------------------
// Items
// ---------------------------------------------------------------------------

void Text::set(const std::string &text) {
  if (text == this->text && !this->lines.empty()) return;
  this->text = text;
  const Font &f = font(this->face);
  this->lines = this->width > 0 ? f.wrap(text, this->width, this->most) : std::vector<std::string>{text};
  this->widths.clear();
  for (auto &line : this->lines) this->widths.push_back(f.width(line));
  this->stale = true;
}
Patch Text::box() const {
  if (this->text.empty()) return {};
  int widest = 0;
  for (int w : this->widths) widest = std::max(widest, w);
  int left = -this->anchor * widest;
  return {left - 4, -2, left + widest + 6, int(this->lines.size() - 1) * this->pitch() + font(this->face).height + 4};
}
void Text::paint(Painter &p, float x, float y, float alpha) {
  for (size_t i = 0; i < this->lines.size(); i++) {
    p.text(font(this->face), this->lines[i], x - this->anchor * this->widths[i], y + i * this->pitch(), this->color, alpha);
  }
}

void Speech::set(const std::string &sure, const std::string &guess) {
  if (sure == this->sure_ && guess == this->guess_) return;
  this->sure_ = sure, this->guess_ = guess;
  const Font &f = font(this->face);
  std::vector<Word> words;
  int x = 0, line = 0, space = f.width(" ");
  for (int part = 0; part < 2; part++) {
    const std::string &from = part ? guess : sure;
    for (size_t at = 0; at < from.size();) {
      size_t end = std::min(from.find(' ', at), from.size());
      if (end > at) {
        Word w{from.substr(at, end - at), 0, 0, 0};
        w.width = f.width(w.text);
        if (x > 0 && x + w.width > this->width) x = 0, line++;
        w.x = x, w.line = line, x += w.width + space;
        if (size_t i = words.size(); i < this->words_.size()) {  // a word that changes does so in its place
          w.seen = this->words_[i].seen, w.sure = this->words_[i].sure;
          if (this->words_[i].text != w.text) w.seen.now = std::min(w.seen.now, 0.35f);
        }
        w.seen.to = 1, w.sure.to = part == 0;
        words.push_back(std::move(w));
      }
      at = end + 1;
    }
  }
  if (words.empty()) this->first_.jump(0);
  this->first_.to = words.empty() ? 0 : std::max(0, words.back().line - this->most + 1);
  this->words_ = std::move(words);
  this->stale = true;
}
Patch Speech::box() const {
  if (this->words_.empty()) return {};
  int last = this->words_.back().line - int(this->first_);
  return {-4, -2, this->width + 8, std::min(last, this->most) * this->pitch_() + font(this->face).height + 4};
}
bool Speech::step(float seconds) {
  this->moved_ = {};
  if (this->first_.step(seconds, 0.004f)) this->stale = true;
  int top = 1 << 20, bottom = 0, left = 1 << 20, right = 0;
  for (auto &w : this->words_) {
    bool moves = w.seen.step(seconds, 0.02f);
    moves |= w.sure.step(seconds, 0.02f);
    if (!moves) continue;
    int y = (w.line - this->first_) * this->pitch_();
    top = std::min(top, y), bottom = std::max(bottom, y + font(this->face).height), left = std::min(left, w.x), right = std::max(right, w.x + w.width);
  }
  if (bottom == 0) return false;
  this->moved_ = Patch{left - 4, top - 2, right + 6, bottom + 4}.cut(this->box());
  return true;
}
void Speech::paint(Painter &p, float x, float y, float alpha) {
  for (auto &w : this->words_) {
    float at = w.line - this->first_, shown = std::clamp(1 + at, 0.0f, 1.0f) * std::clamp(this->most - at, 0.0f, 1.0f);
    if (shown > 0) p.text(font(this->face), w.text, x + w.x, y + at * this->pitch_(), mix(look::DIM, look::WHITE, w.sure), alpha * w.seen * shown);
  }
}

Patch Icon::box() const {
  int r = std::max<int>(this->back + 3, font(this->size).height * 0.62f);
  return {-r, -r, r, r};
}
void Icon::paint(Painter &p, float x, float y, float alpha) {
  if (this->back > 0) {
    int r = this->back;
    Patch round = rect(std::lround(x) - r, std::lround(y) - r, 2 * r, 2 * r);
    p.box(round, r, this->plate, alpha * (this->plate_alpha + 0.24f * this->press), 0.6f);
    p.outline(round, r, this->plate, alpha * 0.14f);
  }
  p.icon(this->size, this->code, x, y, mix(this->color, look::WHITE, this->press * 0.6f), alpha);
}

void Plate::paint(Painter &p, float x, float y, float alpha) {
  Patch b = rect(std::lround(x), std::lround(y), this->width, this->height);
  p.box(b, this->radius, this->color, alpha * (this->strength + 0.24f * this->press), 0.55f);
  if (this->rim) p.outline(b, this->radius, this->color, alpha * (this->strength + 0.05f));
}

Button::Button(uint32_t code, const std::string &label, Color color, int height) : Plate(0, height, height / 2.0f) { this->set(code, label, color); }
void Button::set(uint32_t code, const std::string &label, Color color) {
  this->code = code, this->label = label, this->ink = color, this->stale = true;
  int text = label.empty() ? 0 : font(this->face).width(label);
  this->width = label.empty() ? this->height : 26 + (code != 0 ? 48 : 4) + text + 30;
}
void Button::paint(Painter &p, float x, float y, float alpha) {
  Plate::paint(p, x, y, alpha);
  float middle = y + this->height / 2.0f;
  if (this->label.empty()) return p.icon(Face::ICON, this->code, x + this->width / 2.0f, middle, this->ink, alpha);
  if (this->code != 0) p.icon(Face::ICON, this->code, x + 42, middle, this->ink, alpha);
  const Font &f = font(this->face);
  p.text(f, this->label, x + (this->code != 0 ? 74 : 30), middle - f.height / 2.0f, this->ink, alpha);
}

void Rolling::set(const std::string &text, bool up, Color tint) {
  if (text == this->text_) return;
  this->text_ = text;
  const Font &f = font(this->face);
  float x = 0;
  size_t i = 0;
  int rolled = 0;
  auto change = [&](uint32_t wanted) {
    if (i == this->cells_.size()) this->cells_.emplace_back().x = x;
    Cell &cell = this->cells_[i++];
    cell.goal = x;
    if (cell.now == 0 && cell.before == 0) cell.x = x;
    if (wanted == cell.now) return;
    cell.before = cell.now, cell.now = wanted, cell.up = up, cell.tint = tint, cell.heat = 1, cell.roll = -0.08f * rolled++;
  };
  for (const char *c = text.c_str(); *c != '\0';) {
    uint32_t code = next_letter(c);
    change(code);
    if (const Glyph *g = f.find(code)) x += g->advance;
  }
  this->end_ = x;
  while (i < this->cells_.size()) change(0);
  this->stale = true;
}
Patch Rolling::box() const {
  const Font &f = font(this->face);
  const Glyph *zero = f.find('0');
  int h = zero ? zero->h : f.height;
  float right = this->end_;
  for (auto &c : this->cells_) if (c.now != 0 || c.before != 0) right = std::max(right, c.x + h * 0.75f);
  return {-6, -14, int(right) + 10, h + 14};
}
bool Rolling::step(float seconds) {
  bool moved = false;
  for (auto &c : this->cells_) {
    if (c.roll >= 1 && (c.heat <= 0 || c.tint == this->color) && c.x == c.goal) continue;
    moved = true;
    c.roll = std::min(1.0f, c.roll + 2.4f * seconds);
    if (c.roll >= 1) c.heat = std::max(0.0f, c.heat - 1.3f * seconds), c.before = 0;
    c.x += (c.goal - c.x) * (1 - std::exp(-16 * seconds));
    if (std::fabs(c.goal - c.x) < 0.4f) c.x = c.goal;
  }
  return moved;
}
void Rolling::paint(Painter &p, float x, float y, float alpha) {
  const Font &f = font(this->face);
  const Glyph *zero = f.find('0');
  if (zero == nullptr) return;
  Patch clip = p.clip, window = this->box().moved(std::lround(x), std::lround(y));
  p.clip = clip.cut(window);
  Patch inner = p.clip;
  if (!inner.empty()) {
    for (auto &c : this->cells_) {
      float t = 1 - std::clamp(c.roll, 0.0f, 1.0f), eased = 1 - t * t * t;
      int turn = window.height(), way = c.up ? 1 : -1;
      bool rolling = c.roll < 1;
      auto write = [&](uint32_t code, float offset, Color color) {
        if (code == 0) return;
        // The fade is that of the whole window, whatever tile this is
        Patch part = p.clip;
        if (rolling) p.clip = window.cut({part.left, window.top, part.right, window.bottom});
        p.text(f, letter(code), x + c.x, y - zero->y + offset, color, alpha, rolling ? 18 : 0);
        p.clip = part;
      };
      write(c.now, way * turn * (1 - eased), mix(this->color, c.tint, std::min(1.0f, c.heat * 1.5f)));
      if (rolling) write(c.before, -way * turn * eased, this->color);
    }
  }
  p.clip = clip;
}

void Ring::paint(Painter &p, float x, float y, float alpha) {
  p.ring(x, y, this->radius, this->width, 0, 1, look::WHITE, alpha * 0.08f);
  float part = std::clamp<float>(this->part, 0, 1);
  if (part <= 0.001f) return;
  p.ring(x, y, this->radius, this->width, 0, part, this->color, alpha);
  p.glow(x + this->radius * std::sin(part * 6.2831853f), y - this->radius * std::cos(part * 6.2831853f), this->width * 2.2f + 12, this->color, alpha);
}

// Around the end of the ring, between where it was and where it is
Patch Ring::stepped() const {
  Patch out;
  float from = std::min<float>(this->was_, this->part), to = std::max<float>(this->was_, this->part);
  int reach = this->width * 2.2f + 16, steps = 1 + (to - from) * 40;
  if (steps > 14) return this->box();
  for (int i = 0; i <= steps; i++) {
    float a = (from + (to - from) * i / steps) * 6.2831853f;
    int x = this->radius * std::sin(a), y = -this->radius * std::cos(a);
    out = out.with({x - reach, y - reach, x + reach, y + reach});
  }
  return out.cut(this->box());
}

void Curve::set(const std::vector<float> &values, bool sweep, float low, float high) {
  this->y_.assign(this->width + 1, this->height / 2.0f);
  if (values.empty()) return;
  if (std::isnan(low)) low = *std::min_element(values.begin(), values.end());
  if (std::isnan(high)) high = *std::max_element(values.begin(), values.end());
  float range = std::max(high - low, 1e-6f);
  int n = values.size();
  for (int x = 0; x <= this->width; x++) {
    float at = n > 1 ? float(x) / this->width * (n - 1) : 0;
    int i = std::min<int>(at, std::max(0, n - 2));
    auto v = [&](int k) { return values[std::clamp(k, 0, n - 1)]; };
    float t = at - i, a = v(i - 1), b = v(i), c = v(i + 1), d = v(i + 2);  // Catmull-Rom
    float y = b + 0.5f * t * (c - a + t * (2 * a - 5 * b + 4 * c - d + t * (3 * (b - c) + d - a)));
    this->y_[x] = std::clamp((high - y) / range, -0.05f, 1.05f) * this->height;
  }
  if (sweep) this->shown.jump(0), this->shown.to = 1;
  this->stale = true;
}
float Curve::y_at(float part) const { return this->y_.empty() ? 0 : this->y_[std::clamp<int>(part * this->width, 0, this->width)]; }
void Curve::paint(Painter &p, float x, float y, float alpha) {
  if (this->y_.empty()) return;
  int count = (this->width + 1) * this->shown, left = std::lround(x);
  if (count < 2) return;
  int first = std::max(0, p.clip.left - left), last = std::min(count, p.clip.right - left);
  if (first >= last) return;
  static thread_local Bulk<float> line;
  line.resize(this->y_.size());
  int from = std::max(0, first - 20), to = std::min<int>(this->y_.size(), last + 20);
  for (int i = from; i < to; i++) line[i] = this->y_[i] + y;
  // In parts, for the color along the way
  constexpr int PART = 24;
  Patch clip = p.clip;
  for (int at = first / PART * PART; at < last; at += PART) {
    p.clip = clip.cut({left + at, clip.top, left + std::min(at + PART, last), clip.bottom});
    Painter::Beam beam;
    beam.strength = alpha, beam.lit = this->lit, beam.fade_from = this->fade;
    if (this->fill) beam.fill_to = y + this->height + 40;
    beam.ends = 90;
    p.beam(left, line.data(), this->width + 1, mix(this->color, this->color_end, float(at) / this->width), beam);
  }
  p.clip = clip;
  if (this->dot || this->shown < 1) p.glow(left + count - 1, this->y_[count - 1] + y, 32, mix(this->color, this->color_end, this->shown), alpha);
}

// ---------------------------------------------------------------------------
// The stage
// ---------------------------------------------------------------------------

Stage::Stage(Model &model) : model(model) {
  this->add("home", make_home(*this));
  this->add("voice", make_voice(*this));
  this->add("music", make_music(*this));
  this->add("timers", make_timers(*this));
  this->add("alarms", make_alarms(*this));
  this->add("weather", make_weather(*this));
  this->add("stocks", make_stocks(*this));
  this->add("settings", make_settings(*this));
  this->add("canvas", make_canvas(*this));
}
Stage::~Stage() = default;

Screen *Stage::find(const std::string &name) {
  for (auto &s : this->screens_) if (s.first == name) return s.second.get();
  return nullptr;
}

void Stage::dirty(const Patch &patch) {
  if (Patch p = patch.cut(SCREEN); !p.empty()) this->dirty_.push_back(p);
}

void Stage::go(const std::string &name) {
  if (this->find(name) != nullptr) this->wanted_ = name;
}
void Stage::back() { this->go(this->before_.empty() || this->before_ == this->name_ || this->before_ == "voice" ? "home" : this->before_); }

void Stage::model_changed() {
  if (this->screen_ != nullptr) this->screen_->update();
}

// Light in the dark, worked out once for a screen
bool Stage::backdrop_(Screen &screen, int rows) {
  if (screen.backdrop_ready) return false;
  screen.making.resize(WIDTH * HEIGHT);
  const Ambience &a = screen.ambience();
  static Bulk<uint16_t> fall;  // by squared distance
  if (fall.empty()) {
    fall.resize(1024);
    for (int i = 0; i < 1024; i++) fall[i] = 65535 * std::exp(-4.2f * i / 1024) * (1 - i / 1024.0f);
  }
  float size = a.size * WIDTH, scale = 65536.0f * 1024 / (size * size);
  int x1 = a.x1 * WIDTH, y1 = a.y1 * HEIGHT, x2 = a.x2 * WIDTH, y2 = a.y2 * HEIGHT;
  int s = 256 * a.strength, per = scale;
  auto light = [&](int square) { return fall[std::min<uint32_t>(uint64_t(square) * per >> 16, 1023)] * s >> 11; };
  int end = std::min(HEIGHT, screen.rows_made + rows);
  for (int y = screen.rows_made; y < end; y++) {
    const uint8_t *noise = noise_row(y);
    uint16_t *p = screen.making.data() + y * WIDTH;
    int d1 = (y - y1) * (y - y1), d2 = (y - y2) * (y - y2);
    for (int x = 0; x < WIDTH; x += 4) {  // the light changes slowly, the noise does not
      int one = light((x + 2 - x1) * (x + 2 - x1) + d1), two = light((x + 2 - x2) * (x + 2 - x2) + d2);
      int r = 32 + (one * a.one.r + two * a.two.r >> 11), g = 2 * (40 + (one * a.one.g + two * a.two.g >> 11));
      int b = 72 + (one * a.one.b + two * a.two.b >> 11);  // eighths of a step in 256
      for (int i = x; i < x + 4; i++) {
        int n = noise[i & 7];
        p[i] = std::min(r + n >> 6, 31) << 11 | std::min(g + n >> 6, 63) << 5 | std::min(b + n >> 6, 31);
      }
    }
  }
  screen.rows_made = end;
  if (end < HEIGHT) return false;
  uint32_t seed = 77;
  for (int i = 0; a.stars && i < 130; i++) {
    seed = seed * 1664525 + 1013904223;
    int x = (seed >> 8) % WIDTH, y = (seed >> 18) % (HEIGHT * 2 / 3), v = 6 + (seed >> 28);
    uint16_t &p = screen.making[y * WIDTH + x];
    p = std::min((p >> 11) + v, 31) << 11 | std::min((p >> 5 & 63) + 2 * v, 63) << 5 | std::min((p & 31) + v + 2, 31);
  }
  screen.backdrop.swap(screen.making);
  screen.making = {};
  screen.backdrop_ready = true;
  screen.dress();
  return true;
}

void Screen::header(const std::string &title) {
  auto *back = this->add<Icon>(Face::ICON, icon::BACK, look::SOFT);
  back->place(56, 58);
  back->tap = [this]() { this->stage.go("home"); };
  auto *text = this->add<Text>(Face::HEAD, look::SOFT);
  text->place(84, 34);
  text->set(title);
}

void Stage::collect_(Screen &screen, float seconds) {
  bool scrolled = screen.scroll.step(seconds, 0.3f);
  for (auto &item : screen.items) {
    bool changed = item->stale;
    if (item->wait > 0) {
      item->wait -= seconds;
    } else {
      changed |= item->x.step(seconds, 0.3f);
      changed |= item->y.step(seconds, 0.3f);
      changed |= item->alpha.step(seconds, 0.004f);
    }
    changed |= item->press.step(seconds, 0.01f);
    changed |= scrolled && item->scrolls;
    bool stepped = item->step(seconds);
    if (!changed && stepped && item->alpha > 0) {  // it moved within itself
      this->dirty(item->stepped().moved(std::lround(item->x), std::lround(item->y - (item->scrolls ? screen.scroll.now : 0))).cut(item->drawn));
      continue;
    }
    if (!changed && !stepped) continue;
    item->stale = false;
    this->dirty(item->drawn);
    item->drawn = {};
    if (item->alpha <= 0) continue;
    Patch b = item->box();
    if (b.empty()) continue;
    b = b.moved(std::lround(item->x), std::lround(item->y - (item->scrolls ? screen.scroll.now : 0)));
    item->drawn = item->scrolls ? b.cut(screen.view) : b;
    this->dirty(item->drawn);
  }
}

void Stage::paint_(Screen &screen, std::vector<Patch> &patches, Page page) {
  // Join parts where that paints less than both alone
  for (size_t i = 0; i < patches.size(); i++) {
    for (size_t j = i + 1; j < patches.size();) {
      Patch both = patches[i].with(patches[j]);
      if (both.area() <= patches[i].area() + patches[j].area() + 1500) {
        patches[i] = both;
        patches.erase(patches.begin() + j);
        j = i + 1;
      } else {
        j++;
      }
    }
  }
  uint16_t *tile = tile_memory();
  for (auto &patch : patches) {
    int wide = std::min(patch.width(), patch.height() > 60 ? 320 : 512), high = TILE / wide;
    for (int top = patch.top; top < patch.bottom; top += high) {
      for (int left = patch.left; left < patch.right; left += wide) {
        Patch part{left, top, std::min(left + wide, patch.right), std::min(top + high, patch.bottom)};
        int w = part.width();
        for (int y = part.top; y < part.bottom; y++) memcpy(tile + (y - part.top) * w, screen.backdrop.data() + y * WIDTH + part.left, w * 2);
        Painter painter(tile, part);
        screen.under(painter);
        for (auto &item : screen.items) {
          if (item->drawn.cut(part).empty()) continue;
          painter.clip = item->scrolls ? part.cut(screen.view) : part;
          if (painter.clip.empty()) continue;
          item->paint(painter, item->x, item->y - (item->scrolls ? screen.scroll.now : 0), item->alpha);
        }
        if (screen.scroll > 1 && screen.view.top > 0) {
          for (int y = std::max(part.top, screen.view.top); y < std::min(part.bottom, screen.view.top + 32); y++) {
            const uint16_t *under = screen.backdrop.data() + y * WIDTH + part.left;
            uint16_t *p = tile + (y - part.top) * w;
            int a = 32 - (y - screen.view.top);
            for (int x = 0; x < w; x++) {  // both colors at once
              uint32_t p32 = (p[x] | p[x] << 16) & 0x07E0F81F, u32 = (under[x] | under[x] << 16) & 0x07E0F81F;
              p32 = (p32 + ((u32 - p32) * a >> 5)) & 0x07E0F81F;
              p[x] = p32 | p32 >> 16;
            }
          }
        }
        if (this->aura_ > 0.01f) {
          painter.clip = part;
          for (auto &a : this->auras_) painter.glow(a.x, HEIGHT + 14, a.size, a.color, 1.1f * this->aura_);
        }
        put_tile(tile, part, page);
      }
    }
  }
  patches.clear();
}

// Timers and songs go on between two messages from the server
void Stage::tick_(float seconds) {
  bool changed = false;
  for (auto &t : this->model.timers) {
    int before = std::ceil(t.left);
    if (t.left > 0) t.left = std::max(0.0f, t.left - seconds);
    changed |= int(std::ceil(t.left)) != before;
  }
  auto &m = this->model.music;
  if (m.on && !m.paused && this->model.voice == Model::Voice::OFF) {
    int before = m.position;
    m.position = std::min(m.position + seconds, m.length > 0 ? m.length : 1e9f);
    changed |= int(m.position) != before;
  }
  if (changed) this->model_changed();
}

// Paints on a layer of a screen's own, a tile at a time
void Stage::paint_layer(const Bulk<uint16_t> &from, Bulk<uint16_t> &to, Patch patch, const std::function<void(Painter &)> &paint) {
  patch = patch.cut(SCREEN);
  if (patch.empty()) return;
  uint16_t *tile = tile_memory();
  int step = std::max(1, TILE / patch.height());
  for (int left = patch.left; left < patch.right; left += step) {
    Patch part{left, patch.top, std::min(left + step, patch.right), patch.bottom};
    int w = part.width();
    for (int y = part.top; y < part.bottom; y++) memcpy(tile + (y - part.top) * w, from.data() + y * WIDTH + left, w * 2);
    Painter p(tile, part);
    paint(p);
    for (int y = part.top; y < part.bottom; y++) memcpy(to.data() + y * WIDTH + left, tile + (y - part.top) * w, w * 2);
  }
}

void Stage::frame(float seconds) {
  this->idle += seconds;
  if (!this->wanted_.empty() && this->fade_ >= 1) {
    std::string name = std::move(this->wanted_);
    this->wanted_.clear();
    if (name != this->name_) {
      if (this->screen_ != nullptr) this->screen_->leave();
      this->before_ = this->name_, this->name_ = name;
      this->screen_ = this->find(name);
      this->pressed_ = nullptr, this->gesture_ = GONE, this->fling_ = 0;
      this->screen_->scroll.jump(0);
      this->screen_->enter();
      this->screen_->update();
      if (this->screen_->backdrop.empty()) this->backdrop_(*this->screen_, HEIGHT);
      for (auto &item : this->screen_->items) item->stale = true;
      this->dirty_.clear();
      this->collect_(*this->screen_, 0);
      std::vector<Patch> all{SCREEN};
      this->paint_(*this->screen_, all, Page::NEXT);
      this->dirty_.clear();
      keep_panel();
      this->fade_ = 0;
    }
  }
  if (this->screen_ == nullptr) return;
  if (this->fade_ < 1) {
    this->fade_ = std::min(1.0f, this->fade_ + seconds / 0.22f);
    fade_panel(smooth(0, 1, this->fade_));
    return;
  }
  this->tick_(seconds);
  Screen &screen = *this->screen_;
  if (!screen.backdrop_ready) {
    if (this->backdrop_(screen, 16)) this->repaint();
  } else if (this->dirty_.empty()) {  // time to get another screen ready
    for (auto &s : this->screens_) if (!s.second->backdrop_ready) { this->backdrop_(*s.second, 12); break; }
  }
  if (this->fling_ != 0) {
    float to = std::clamp<float>(screen.scroll.to + this->fling_ * seconds, 0, std::max(0.0f, screen.length - screen.view.height()));
    screen.scroll.to = to;
    this->fling_ *= std::exp(-3.5f * seconds);
    if (std::fabs(this->fling_) < 20) this->fling_ = 0;
  }
  screen.step(seconds);
  this->aura_step_(seconds);
  this->collect_(screen, seconds);
  if (!this->dirty_.empty()) this->paint_(screen, this->dirty_, Page::PANEL);
  screen.perform(seconds);
}

void Stage::aura_step_(float seconds) {
  using V = Model::Voice;
  V voice = this->model.voice;
  if (voice == V::SPEAKING) this->answered_();
  if (this->waiting_ > 0 && (this->waiting_ -= seconds) <= 0) this->answered_();
  if (this->waiting_ > 0 && voice == V::OFF) voice = V::THINKING;
  this->aura_.to = voice != V::OFF && this->name_ != "voice";
  this->aura_.step(seconds, 0.01f);
  auto dirty = [&]() { for (auto &a : this->auras_) this->dirty({int(a.x - a.size) - 1, int(HEIGHT + 14 - a.size) - 1, int(a.x + a.size) + 2, HEIGHT}); };
  if (this->aura_ <= 0.01f && this->aura_.to == 0) {
    if (this->aura_time_ > 0) dirty();
    this->aura_time_ = 0;
    return;
  }
  if (this->aura_time_ > 0) dirty();
  float t = this->aura_time_ += seconds;
  Color colors[] = {voice == V::LISTENING ? look::MINT : voice == V::THINKING ? look::VIOLET : look::SKY, voice == V::THINKING ? look::ROSE : look::SKY, look::VIOLET};
  for (int i = 0; i < 3; i++) this->auras_[i] = {WIDTH * (0.5f + 0.34f * std::sin(t * (0.7f + 0.23f * i) + 2.1f * i)), 58 + 46 * this->model.level + 10 * std::sin(t * 2 + i), colors[i]};
  dirty();
}

void Stage::answered_() {
  this->waiting_ = 0;
  if (this->screen_ != nullptr) for (auto &item : this->screen_->items) if (item.get() != this->pressed_) item->press.to = 0;
}

void Stage::touch(const Touch &t) {
  this->idle = 0;
  if (this->screen_ == nullptr) return;
  Screen &s = *this->screen_;
  auto under = [&](Item &item) {
    if (item.alpha.to < 0.3f || item.box().empty()) return false;
    if (item.scrolls && !s.view.has(t.x, t.y)) return false;
    return item.box().moved(item.x, item.y - (item.scrolls ? s.scroll.now : 0)).grown(10).has(t.x, t.y);
  };
  auto let_go = [&]() { if (this->pressed_ != nullptr) this->pressed_->press.to = 0; };
  switch (t.kind) {
    case Touch::DOWN:
      this->gesture_ = PRESS, this->pressed_ = nullptr, this->fling_ = 0;
      this->down_x_ = t.x, this->down_y_ = this->last_y_ = t.y;
      if (s.touch(t)) { this->gesture_ = GONE; break; }
      for (auto it = s.items.rbegin(); it != s.items.rend(); ++it) {
        if (!under(**it)) continue;
        Item &item = **it;
        if (item.drag(t, t.x - item.x, t.y - item.y + (item.scrolls ? s.scroll.now : 0))) { this->pressed_ = &item, this->gesture_ = ITEM; break; }
        if (item.tap) { this->pressed_ = &item, item.press.to = 1; break; }
      }
      break;
    case Touch::MOVE: {
      int dx = t.x - this->down_x_, dy = t.y - this->down_y_;
      if (this->gesture_ == PRESS && std::max(std::abs(dx), std::abs(dy)) > 14) {
        let_go();
        this->gesture_ = std::abs(dy) > std::abs(dx) && s.length > s.view.height() ? SCROLL : SWIPE;
      }
      if (this->gesture_ == SCROLL) {
        int moved = this->last_y_ - t.y;
        s.scroll.to = std::clamp<float>(s.scroll.to + moved, 0, std::max(0.0f, s.length - s.view.height()));
        s.scroll.now = s.scroll.to - moved * 0.3f;
        this->fling_ = this->fling_ * 0.6f + moved * 60 * 0.4f;
      } else if (this->gesture_ == ITEM) {
        this->pressed_->drag(t, t.x - this->pressed_->x, t.y - this->pressed_->y + (this->pressed_->scrolls ? s.scroll.now : 0));
      } else if (this->gesture_ == GONE) {
        s.touch(t);
      }
      this->last_y_ = t.y;
      break;
    }
    case Touch::UP: {
      let_go();
      int dx = this->last_y_ == t.y && t.x == 0 ? 0 : t.x - this->down_x_;
      auto gesture = this->gesture_;
      this->gesture_ = NONE;
      if (gesture == PRESS && this->pressed_ != nullptr) {
        auto tap = this->pressed_->tap;  // may change the items
        Item *item = this->pressed_;
        this->pressed_ = nullptr;
        bool waited = this->waiting();
        tap();
        if (!waited && this->waiting())  // it stays lit until there is an answer
          for (auto &i : s.items) if (i.get() == item) item->press.to = 1;
      } else if (gesture == PRESS || gesture == GONE) {
        s.touch(t);
      } else if (gesture == ITEM) {
        this->pressed_->drag(t, t.x - this->pressed_->x, t.y - this->pressed_->y + (this->pressed_->scrolls ? s.scroll.now : 0));
      } else if (gesture == SWIPE && std::abs(dx) > 80) {
        int at = -1, count = 0;
        for (; PAGES[count] != nullptr; count++) if (this->name_ == PAGES[count]) at = count;
        if (at < 0) this->back();
        else if (int next = at + (dx < 0 ? 1 : -1); next >= 0 && next < count) this->go(PAGES[next]);
      }
      break;
    }
  }
}

}  // namespace ovi_screens
