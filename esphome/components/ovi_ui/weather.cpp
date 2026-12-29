#ifdef __riscv
#pragma GCC optimize("O3")
#endif

#include "icons.h"
#include "stage.h"
#include "words.h"

namespace ovi_screens {

using namespace look;

/// A day's lowest to highest, within the week's.
class Span : public Item {
 public:
  Patch box() const override { return {-8, -8, this->width + 8, 14}; }
  void paint(Painter &p, float x, float y, float alpha) override {
    int l = std::lround(x), t = std::lround(y);
    p.box(rect(l, t, this->width, 6), 3, WHITE, alpha * 0.10f);
    int from = l + this->from * this->width, to = std::max<int>(l + this->to * this->width, from + 8);
    Patch clip = p.clip;
    for (int at = from; at < to; at += 12) {
      p.clip = clip.cut({at, t - 1, std::min(at + 12, to), t + 7});
      p.box({from, t, to, t + 6}, 3, mix(SKY, AMBER, float(at - l) / this->width), alpha);
    }
    p.clip = clip;
  }
  int width{190};
  float from{0}, to{1};
};

class WeatherScreen : public Screen {
 public:
  explicit WeatherScreen(Stage &stage) : Screen(stage) {
    this->header("Weather");
    this->icon_ = this->add<Icon>(Face::ICON_HUGE, icon::CLOUD, SOFT);
    this->icon_->place(134, 186);
    this->temperature_ = this->add<Rolling>(Face::PRICE);
    this->temperature_->place(228, 116);
    this->name_ = this->add<Text>(Face::TITLE, WHITE);
    this->name_->place(60, 274);
    this->more_ = this->add<Text>(Face::BODY, SOFT);
    this->more_->place(60, 332);
    this->curve_ = this->add<Curve>(880, 50);
    this->curve_->place(72, 470);
    for (int i = 0; i < 12; i++) this->hours_[i] = this->add<Text>(Face::TEXT, DIM, 0, 1, 0.5f), this->temps_[i] = this->add<Text>(Face::TEXT, WHITE, 0, 1, 0.5f);
    for (int i = 0; i < 6; i++) {
      auto &d = this->days_[i];
      float y = 88 + i * 50;
      d.name = this->add<Text>(Face::BODY, i == 0 ? WHITE : SOFT), d.name->place(560, y);
      d.icon = this->add<Icon>(Face::ICON, icon::CLOUD, SOFT), d.icon->place(668, y + 20);
      d.low = this->add<Text>(Face::BODY, DIM, 0, 1, 1), d.low->place(748, y);
      d.span = this->add<Span>(), d.span->place(762, y + 18), d.span->width = 150;
      d.high = this->add<Text>(Face::BODY, WHITE, 0, 1, 1), d.high->place(968, y);
    }
  }
  void enter() override {
    for (int i = 0; i < 6; i++) for (Item *t : std::initializer_list<Item *>{this->days_[i].name, this->days_[i].icon, this->days_[i].low, this->days_[i].span, this->days_[i].high}) t->rise(0.03f * i, 14);
    this->line_.clear();
  }
  void update() override {
    auto &m = this->stage.model;
    auto &w = m.weather;
    if (!w.known) { this->name_->set("No weather yet"); return; }
    Color c = weather_color(w.code, w.day);
    this->icon_->set(weather_icon(w.code, w.day), c);
    this->temperature_->set(degrees(w.temperature));
    this->name_->set(weather_name(w.code, w.day) + (w.place.empty() ? std::string() : " in " + w.place));
    this->more_->set("Feels " + degrees(w.feels) + "   Wind " + std::to_string((int) std::lround(w.wind)) + "   Humidity " + std::to_string((int) std::lround(w.humidity)) + "%");
    std::vector<float> line;
    int n = std::min<int>(12, w.hours.size());
    for (int i = 0; i < n; i++) line.push_back(w.hours[i].temperature);
    if (line != this->line_) this->curve_->set(line, true), this->line_ = line;
    this->curve_->color = c, this->curve_->color_end = n ? weather_color(w.hours[n - 1].code, w.hours[n - 1].day) : SKY;
    for (int i = 0; i < n; i++) {
      float part = n > 1 ? float(i) / (n - 1) : 0, x = 72 + 880 * part;
      bool rain = w.hours[i].rain >= 20;
      this->temps_[i]->set(degrees(line[i])), this->temps_[i]->place(x, 470 + this->curve_->y_at(part) - 42);
      this->hours_[i]->set(rain ? std::to_string((int) w.hours[i].rain) + "%" : i == 0 ? "Now" : clock_text(w.hours[i].hour, -1, m.h24, true));
      this->hours_[i]->tint(rain ? SKY : DIM), this->hours_[i]->place(x, 556);
    }
    float low = 1e9f, high = -1e9f;
    for (auto &d : w.days) low = std::min(low, d.low), high = std::max(high, d.high);
    for (int i = 0; i < 6; i++) {
      auto &d = this->days_[i];
      bool on = i < (int) w.days.size();
      if (!on) { for (Item *t : std::initializer_list<Item *>{d.name, d.icon, d.low, d.span, d.high}) t->show(false); continue; }
      auto &day = w.days[i];
      d.name->set(i == 0 ? "Today" : day.name), d.icon->set(weather_icon(day.code, true), weather_color(day.code, true));
      d.low->set(degrees(day.low)), d.high->set(degrees(day.high));
      float range = std::max(1.0f, high - low);
      d.span->from = (day.low - low) / range, d.span->to = (day.high - low) / range, d.span->stale = true;
    }
    Ambience a;
    bool wet = w.code > 48;
    a.one = w.day ? wet ? hex(0x2F5AA8) : hex(0x2F7BFF) : hex(0x5A3CE0), a.two = c, a.x1 = 0.75f, a.y1 = 1.1f, a.x2 = 0.1f, a.y2 = 0.1f;
    a.strength = 0.62f, a.stars = !w.day && w.code <= 2;
    this->ambience(a);
  }

 protected:
  Icon *icon_;
  Rolling *temperature_;
  Text *name_, *more_, *hours_[12], *temps_[12];
  Curve *curve_;
  struct { Text *name, *low, *high; Icon *icon; Span *span; } days_[6];
  std::vector<float> line_;
};
std::unique_ptr<Screen> make_weather(Stage &stage) { return std::make_unique<WeatherScreen>(stage); }

}  // namespace ovi_screens
