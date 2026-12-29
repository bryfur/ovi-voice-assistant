#ifdef __riscv
#pragma GCC optimize("O3")
#endif

#include "icons.h"
#include "stage.h"
#include "words.h"

#include <numeric>

namespace ovi_screens {

using namespace look;

static constexpr int NOW = 728;  // where the day has got to
static constexpr int TIP = 856;  // where a curve meets its name
static constexpr int TOP = 36, BOTTOM = 564, TAIL = NOW - 44;
static constexpr float REVEAL_SPEED = 1250, SWEEP_SPEED = 1900, SPARK_SPEED = 430;  // px/s
static constexpr float TOUR = 12, REST = 45;  // seconds on a stock; after a touch it waits

static float reach(float percent) { return std::asinh(percent / 0.8f); }  // so that calm stocks keep their shape
// Mint to sky for gains, coral to amber for losses: the stronger, the purer
static Color color_of(float percent) {
  if (percent > 0.005f) return mix(MINT, SKY, 0.55f - percent / 2);
  if (percent < -0.005f) return mix(CORAL, hex(0xFF963C), 0.6f + percent / 2);
  return hex(0x96A0B4);
}
static std::string signed_text(float value, const char *unit = "") {
  value = std::round(value * 100) / 100;
  char text[24];
  snprintf(text, sizeof(text), "%s%.2f%s", value > 0 ? "+" : value < 0 ? "−" : "", std::fabs(value), unit);
  return text;
}

/// The market day: every stock a line of light from the opening bell to now,
/// measured from yesterday's close, that ends at its name, best first.
class Stocks : public Screen {
 public:
  explicit Stocks(Stage &stage) : Screen(stage) {
    Ambience a;
    a.strength = 0;
    this->ambience(a);
    this->header("");
    this->title_ = static_cast<Text *>(this->items.back().get()), this->title_->tint(WHITE);
    this->whole_ = this->add<Rolling>(Face::PRICE), this->whole_->place(40, 98);
    this->cents_ = this->add<Rolling>(Face::CENTS), this->cents_->place(200, 98);
    this->change_ = this->add<Text>(Face::HEAD, WHITE), this->change_->place(48, 250);
    this->status_ = this->add<Text>(Face::HEAD, DIM), this->status_->place(48, 508);
    this->time_ = this->add<Text>(Face::HEAD, WHITE, 0, 1, 0.5f);
    for (auto &h : this->hours_) h = this->add<Text>(Face::TEXT, DIM, 0, 1, 0.5f), h->alpha.jump(0.6f);
    for (int x = 0; x <= TIP; x++) {
      this->age_[x] = x < NOW ? 0.05f + 0.95f * std::pow(float(x) / NOW, 1.5f) : (1 - 0.45f * smooth(NOW, TIP, x)) * (1 - smooth(TIP - 14, TIP, x));
    }
  }

  void enter() override {
    this->reveal_ = 0, this->sweep_ = -20, this->last_ = this->focus_, this->spark_ = -1, this->beat_ = 0, this->toured_ = 0, this->rested_ = REST;
    this->scrub_ = -1, this->tail_ = TIP + 1, this->refresh_ = WIDTH;
    send("{\"t\":\"watch\",\"what\":\"stocks\",\"on\":true}");
    if (this->backdrop_ready) this->dark_();
  }
  void leave() override { send("{\"t\":\"watch\",\"what\":\"stocks\",\"on\":false}"); }
  void dress() override { this->dusk_ = this->backdrop, this->crowd_ = this->backdrop; }

  void update() override {
    auto &m = this->stage.model;
    size_t n = std::min<size_t>(m.stocks.size(), 18);
    this->status_->set(!m.connected ? "No connection" : n == 0 ? "Waiting for the market" : m.session == "pre" ? "Pre-market" : m.session == "post" ? "After hours" : m.session == "closed" ? "Closed" : "");
    if (n == 0) return;
    bool first = this->curves_.size() != n;
    if (first) {
      this->curves_.assign(n, {});
      while (this->names_.size() < n) {
        this->names_.push_back(this->add<Text>(Face::TEXT, SOFT));
        this->changes_.push_back(this->add<Text>(Face::TEXT, SOFT, 0, 1, 1));
      }
      this->order_.resize(n);
      std::iota(this->order_.begin(), this->order_.end(), 0);
      this->days_ = -1;
    }
    for (size_t i = 0; i < n; i++) {
      float target = reach(m.stocks[i].change());
      auto &c = this->curves_[i];
      if (!first && target != c.target && c.trade > 1) c.trade = 0;
      c.target = target, c.color = color_of(m.stocks[i].change());
    }
    std::stable_sort(this->order_.begin(), this->order_.end(), [&](int a, int b) { return m.stocks[a].change() > m.stocks[b].change(); });
    for (size_t i = 0; i < n; i++) this->curves_[this->order_[i]].place = TOP + (n > 1 ? i * (BOTTOM - TOP) / float(n - 1) : 0);
    if (first) {
      this->focus_ = this->last_ = this->order_[0];
      for (auto &c : this->curves_) c.end = c.target, c.name_y = c.place;
    }
    this->shape_();
    this->price_(m.stocks[this->focus_].price >= this->price_shown_);
  }

  bool touch(const Touch &t) override {
    if (this->curves_.empty() || this->reveal_ < WIDTH) return false;
    this->rested_ = 0;
    if (t.kind == Touch::DOWN) {
      if (t.x < 400 && t.y < 90) return false;
      this->down_ = t.x;
      return true;
    }
    if (t.kind == Touch::MOVE) {
      if (this->scrub_ < 0 && (std::abs(t.x - this->down_) < 14 || this->down_ > TIP)) return true;
      this->scrub_to_(std::clamp(t.x, 0, NOW));
    } else if (this->scrub_ >= 0) {
      this->scrub_to_(-1);
    } else {
      int best = -1;
      float least = 46;
      for (size_t i = 0; i < this->curves_.size(); i++) {
        float d = std::fabs((t.x > TIP - 10 ? this->curves_[i].name_y : this->curves_[i].y[std::clamp(t.x, 0, TIP)]) - t.y);
        if (d < least) least = d, best = i;
      }
      if (best >= 0) this->turn_(best);
    }
    return true;
  }

  void step(float seconds) override {
    if (this->curves_.empty() || this->dusk_.empty()) return;
    for (auto &g : this->glows_) this->stage.dirty(g.patch());
    this->glows_.clear();
    if (this->reveal_ < WIDTH + 260) this->unveil_(seconds); else this->move_(seconds);
    for (auto &g : this->glows_) this->stage.dirty(g.patch());
    this->words_();
  }
  void under(Painter &p) override {
    for (auto &g : this->glows_) p.glow(g.x, g.y, g.size, g.color, g.amount);
    if (this->scrub_ >= 0) p.fill({this->scrub_ - 1, 16, this->scrub_ + 1, 540}, WHITE, 0.35f);
  }

 protected:
  struct Line {
    float end{0}, target{0}, name_y{0}, place{0}, trade{2};
    Color color;
    Bulk<float> level, y;
  };
  struct Glow {
    float x, y, size, amount;
    Color color;
    Patch patch() const { return {int(this->x - this->size) - 1, int(this->y - this->size) - 1, int(this->x + this->size) + 2, int(this->y + this->size) + 2}; }
  };

  float scale_() const { return (BOTTOM - TOP - 48) / (this->high_ - this->low_); }
  float zero_() const { return TOP + 24 + this->high_ * this->scale_(); }
  void dark_() {  // before the curves draw themselves
    this->stage.paint_layer(this->dusk_, this->backdrop, SCREEN, [](Painter &) {});
  }

  void bend_(int from, int to) {
    float scale = this->scale_(), zero = this->zero_();
    for (auto &c : this->curves_) {
      c.y.resize(TIP + 2);
      float end = zero - c.end * scale;
      for (int x = from; x < to; x++) {
        if (x > NOW || c.level.empty()) {
          c.y[x] = x > NOW ? end + (c.name_y - end) * smooth(NOW, TIP, x) : end;
          continue;
        }
        float level = c.level[x];
        if (x > TAIL) level += (c.end - level) * smooth(TAIL, NOW, x);  // the last minutes lean towards now
        c.y[x] = zero - level * scale;
      }
    }
  }

  void shape_() {
    auto &m = this->stage.model;
    if (m.days != this->days_) {
      this->days_ = m.days;
      for (size_t i = 0; i < this->curves_.size(); i++) {
        auto &from = m.stocks[i].curve;
        auto &level = this->curves_[i].level;
        if (from.size() < 2) { level.clear(); continue; }
        level.resize(NOW + 1);
        for (int x = 0; x <= NOW; x++) {
          float at = float(x) / NOW * (from.size() - 1);
          int k = std::min<int>(at, from.size() - 2);
          float t = at - k;
          t = t * t * (3 - 2 * t);
          level[x] = reach((from[k] * (1 - t) + from[k + 1] * t) / 100);
        }
      }
      this->hour_step_ = NOW / std::max(m.day_length, 0.002f) / 6.5f;
      this->refresh_ = std::min(this->refresh_, 0);
    }
    float high = 0.35f, low = -0.35f;
    for (auto &c : this->curves_) {
      for (float v : c.level) high = std::max(high, v), low = std::min(low, v);
      high = std::max(high, c.target), low = std::min(low, c.target);
    }
    high = std::ceil(high * 12) / 12, low = std::floor(low * 12) / 12;  // in steps, so the picture rarely moves
    if (high != this->high_ || low != this->low_) this->high_ = high, this->low_ = low, this->refresh_ = 0;
    if (this->refresh_ == 0) this->bend_(0, TIP + 2);
  }

  // The still picture between two columns: all curves, then the one in focus
  void draw_(int from, int to, bool crowd) {
    from = std::max(from, 0), to = std::min(to, WIDTH);
    if (from >= to) return;
    Patch patch{from, 0, to, HEIGHT};
    float zero = this->zero_();
    if (crowd) {
      this->stage.paint_layer(this->dusk_, this->crowd_, patch, [&](Painter &p) {
        Painter::Beam line;
        line.along = this->age_, line.strength = 0.20f;
        static float flat[NOW + 1];
        std::fill(std::begin(flat), std::end(flat), zero);
        p.beam(0, flat, NOW + 1, hex(0xAAC3FF), line);
        line.strength = 0.95f;
        for (auto &c : this->curves_) p.beam(0, c.y.data(), TIP + 1, c.color, line);
        for (auto &c : this->curves_) p.glow(NOW, c.y[NOW], 6, c.color, 0.8f);
        for (float x = this->hour_step_ / 2; x < NOW - 8; x += this->hour_step_) p.glow(x, zero, 7, hex(0xAAC3FF), 0.6f * this->age_[int(x)]);
      });
    }
    this->stage.paint_layer(this->crowd_, this->backdrop, patch, [&](Painter &p) {
      static float along[TIP + 1];
      for (int k = 0; k < (this->focus_ == this->last_ ? 1 : 2); k++) {
        auto &c = this->curves_[k == 0 ? this->focus_ : this->last_];
        for (int x = std::max(0, from); x < std::min(to, TIP + 1); x++) {
          float turned = this->focus_ == this->last_ ? 1 : smooth(this->sweep_ - 14, this->sweep_ + 14, x);
          along[x] = this->age_[x] * (k == 0 ? turned : 1 - turned);
        }
        Painter::Beam lit;
        lit.along = along, lit.lit = true, lit.fill_to = zero;
        p.beam(0, c.y.data(), TIP + 1, c.color, lit);
      }
      auto &c = this->curves_[this->focus_];
      if (this->sweep_ < NOW) p.glow(NOW, c.y[NOW], 40, c.color, 0.9f);
      // Dark behind the price
      if (p.area.left < 420) {
        for (int band = 0; band < 7; band++) p.box({-60, 60 + band * 8, 400 - band * 26, 300 - band * 6}, 60, NIGHT, 0.17f);
      }
    });
    this->stage.dirty(patch);
  }

  void unveil_(float seconds) {
    if (this->reveal_ == 0) this->bend_(0, TIP + 2), this->price_(true);
    int from = this->reveal_;
    this->reveal_ += REVEAL_SPEED * seconds;
    this->draw_(from, this->reveal_, true);
    if (from < WIDTH && this->reveal_ >= WIDTH) this->refresh_ = WIDTH;
    if (this->reveal_ < TIP) for (auto &c : this->curves_) this->glows_.push_back({this->reveal_, c.y[int(this->reveal_)], 15, 1.2f, c.color});
  }

  void move_(float seconds) {
    // Prices glide to where they are now, names to their new rank
    float ease = 1 - std::exp(-9 * seconds), scale = this->scale_();
    for (auto &c : this->curves_) {
      if (c.end == c.target && c.name_y == c.place) continue;
      this->stale_ = true;
      c.end = std::fabs(c.target - c.end) * scale > 0.7f ? c.end + (c.target - c.end) * ease : c.target;
      c.name_y = std::fabs(c.place - c.name_y) > 0.7f ? c.name_y + (c.place - c.name_y) * ease : c.place;
    }
    // In slices, so that no frame is long
    if (this->tail_ > TIP && this->stale_) this->stale_ = false, this->tail_ = TAIL, this->bend_(TAIL, TIP + 2);
    if (this->tail_ <= TIP) {
      this->draw_(this->tail_, std::min(this->tail_ + 32, TIP + 1), true), this->tail_ += 32;
    } else if (this->refresh_ < WIDTH) {
      this->draw_(this->refresh_, this->refresh_ + 24, true), this->refresh_ += 24;
    }
    if (this->sweep_ > -20) {
      int from = this->sweep_;
      this->sweep_ -= SWEEP_SPEED * seconds;
      this->draw_(this->sweep_ - 15, from + 15, false);
      if (from >= NOW - 60 && this->sweep_ < NOW) this->draw_(NOW - 42, NOW + 42, false);
      if (this->sweep_ <= -20) this->last_ = this->focus_;
    }

    auto &c = this->curves_[this->focus_];
    auto on = [&](const Line &l, float x, float size, float amount) { if (x >= 0 && x <= TIP && amount > 0) this->glows_.push_back({x, l.y[int(x)], size, amount, l.color}); };
    if (this->sweep_ > 0) on(c, this->sweep_, 40, 1.3f);
    auto &m = this->stage.model;
    if (this->spark_ >= 0) {
      this->spark_ += SPARK_SPEED * seconds;
      if (this->spark_ >= NOW) this->spark_ = -1, this->beat_ = 1;
    } else if (m.session != "closed" && m.connected && this->scrub_ < 0 && this->sweep_ <= -20 && (this->spark_wait_ -= seconds) < 0) {
      this->spark_wait_ = 2.4f, this->spark_ = 90;
    }
    if (this->spark_ >= 0) {  // a comet with its tail
      float rise = std::min(1.0f, (this->spark_ - 90) / 220);
      on(c, this->spark_, 28, 1.25f * rise);
      for (int i = 1; i <= 4; i++) on(c, this->spark_ - 13 * i, 20 - 3 * i, rise * (0.55f - 0.1f * i));
    }
    if (this->beat_ > 0) on(c, NOW, 38 + 26 * (1 - this->beat_), 1.3f * this->beat_ * this->beat_), this->beat_ -= 1.4f * seconds;
    for (auto &l : this->curves_) {
      if (l.trade > 1) continue;
      on(l, NOW + (TIP - 8 - NOW) * l.trade, 12, 1.25f * (1 - 0.6f * l.trade)), l.trade += 1.6f * seconds;
    }
    if (this->scrub_ >= 0) this->glows_.push_back({float(this->scrub_), c.y[this->scrub_], 40, 1.2f, WHITE});
    this->rested_ += seconds, this->toured_ += seconds;
    if (this->rested_ > REST && this->toured_ > TOUR && this->sweep_ <= -20) {
      size_t at = std::find(this->order_.begin(), this->order_.end(), this->focus_) - this->order_.begin();
      this->turn_(this->order_[(at + 1) % this->order_.size()]);
    }
  }

 public:
  /// A stock by its symbol or part of its name.
  void look_at(const std::string &what) {
    auto &stocks = this->stage.model.stocks;
    for (size_t i = 0; i < this->curves_.size(); i++) if (stocks[i].symbol == what || stocks[i].name == what) this->rested_ = 0, this->turn_(i);
  }

 protected:
  void turn_(int index) {
    this->toured_ = 0;
    if (index == this->focus_) return;
    if (this->sweep_ > -20) {  // finish the one that is on its way
      this->last_ = this->focus_, this->sweep_ = -20;
      this->refresh_ = std::min(this->refresh_, 0);
    }
    this->last_ = this->focus_, this->focus_ = index, this->sweep_ = TIP, this->spark_ = -1, this->beat_ = 0;
    this->price_(true);
  }
  void scrub_to_(int x) {
    if (x == this->scrub_) return;
    for (int at : {this->scrub_, x}) if (at >= 0) this->stage.dirty({at - 2, 0, at + 2, HEIGHT});
    this->scrub_ = x;
    this->price_(true);
  }

  void price_(bool up) {
    auto &m = this->stage.model;
    auto &s = m.stocks[this->focus_];
    float price = s.price;
    std::string time;
    if (this->scrub_ >= 0 && s.curve.size() > 1) {
      float part = float(this->scrub_) / NOW;
      price = s.close * (1 + s.curve[std::lround(part * (s.curve.size() - 1))] / 10000.0f);
      int minutes = 570 + std::lround(part * m.day_length * 390);
      time = clock_text(minutes / 60, minutes % 60, m.h24);
      this->time_->place(std::clamp(this->scrub_, 50, NOW - 40), 544);
    }
    this->time_->set(time);
    bool ticked = this->shown_ == this->focus_ && this->scrub_ < 0;
    this->shown_ = this->focus_, this->price_shown_ = s.price;
    char text[16];
    snprintf(text, sizeof(text), "%.2f", price);
    std::string whole(text);
    size_t dot = whole.find('.');
    Color tint = !ticked ? WHITE : up ? MINT : CORAL;
    this->whole_->set(whole.substr(0, dot), up, tint);
    this->cents_->x.to = 40 + this->whole_->end() + 4;
    this->cents_->set(whole.substr(dot), up, tint);
    float percent = s.close > 0 ? (price / s.close - 1) * 100 : 0;
    this->title_->set(s.name.empty() ? s.symbol : s.name);
    this->change_->set(signed_text(price - s.close) + "   " + signed_text(percent, "%")), this->change_->tint(color_of(percent));
  }

  void words_() {
    auto &stocks = this->stage.model.stocks;
    for (size_t place = 0; place < this->order_.size(); place++) {
      int i = this->order_[place];
      bool focused = i == this->focus_;
      Face face = focused ? Face::STRONG : Face::TEXT;
      float percent = stocks[i].change(), y = std::round(this->curves_[i].name_y - font(face).height / 2.0f);
      float shown = std::clamp((this->reveal_ - TIP - 9 * float(place)) / 110, 0.0f, 1.0f), slide = 14 * (1 - shown) * (1 - shown);
      for (Text *t : {this->names_[i], this->changes_[i]}) {
        if (t->face != face) t->face = face, t->lines.clear();
        float x = (t == this->names_[i] ? 868 : 1006) + slide;
        if (t->x != x || t->y != y || t->alpha != shown) t->place(x, y), t->alpha.jump(shown);
      }
      this->names_[i]->set(stocks[i].symbol), this->names_[i]->tint(focused ? WHITE : SOFT);
      this->changes_[i]->set(signed_text(percent)), this->changes_[i]->tint(color_of(percent));
    }
    for (int i = 0; i < 7; i++) {
      float x = this->hour_step_ * (i + 0.5f);
      bool there = this->hour_step_ > 0 && x < NOW - 20 && x < this->reveal_;
      this->hours_[i]->set(there ? clock_text(10 + i, -1, this->stage.model.h24) : "");
      if (there && this->hours_[i]->x != std::round(x)) this->hours_[i]->place(std::round(x), 566);
    }
  }

  Bulk<uint16_t> dusk_, crowd_;
  std::vector<Line> curves_;
  std::vector<int> order_;
  std::vector<Glow> glows_;
  std::vector<Text *> names_, changes_;
  Rolling *whole_, *cents_;
  Text *title_, *change_, *status_, *time_, *hours_[7];
  float age_[TIP + 1];
  float high_{0}, low_{0}, hour_step_{0}, reveal_{0}, sweep_{-20}, spark_{-1}, spark_wait_{1}, beat_{0}, toured_{0}, rested_{REST}, price_shown_{0};
  int focus_{0}, last_{0}, days_{-1}, tail_{TIP + 1}, refresh_{WIDTH}, scrub_{-1}, down_{0}, shown_{-1};
  bool stale_{false};
};
std::unique_ptr<Screen> make_stocks(Stage &stage) { return std::make_unique<Stocks>(stage); }
void look_at_stock(Screen *screen, const std::string &what) { static_cast<Stocks *>(screen)->look_at(what); }

}  // namespace ovi_screens
