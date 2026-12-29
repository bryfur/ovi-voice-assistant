#ifdef __riscv
#pragma GCC optimize("O3")
#endif

#include "icons.h"
#include "stage.h"
#include "words.h"

namespace ovi_screens {

using namespace look;

class Home : public Screen {
 public:
  explicit Home(Stage &stage) : Screen(stage) {
    this->date_ = this->add<Text>(Face::HEAD, SOFT);
    this->date_->place(56, 34);
    this->clock_ = this->add<Rolling>(Face::CLOCK);
    this->clock_->place(48, 104);
    this->half_ = this->add<Text>(Face::HEAD, DIM);
    this->icon_ = this->add<Icon>(Face::ICON_HUGE, icon::CLOUD, SOFT);
    this->icon_->place(880, 176);
    this->icon_->tap = [&stage]() { stage.go("weather"); };
    this->temperature_ = this->add<Rolling>(Face::CENTS);
    this->sky_ = this->add<Text>(Face::HEAD, WHITE, 0, 1, 1);
    this->sky_->place(968, 338);
    this->range_ = this->add<Text>(Face::TEXT, SOFT, 0, 1, 1);
    this->range_->place(968, 382);
    this->curve_ = this->add<Curve>(880, 56);
    this->curve_->place(72, 470);
    this->curve_->tap = [&stage]() { stage.go("weather"); };
    for (int i = 0; i < 8; i++) {
      this->hours_[i] = this->add<Text>(Face::TEXT, DIM, 0, 1, 0.5f);
      this->temps_[i] = this->add<Text>(Face::BODY, WHITE, 0, 1, 0.5f);
    }
    struct { uint32_t code; const char *to; } dock[] = {{icon::CHART, "stocks"}, {icon::MUSIC, "music"}, {icon::TIMER, "timers"}, {icon::GEAR, "settings"}};
    for (int i = 0; i < 4; i++) {
      auto *item = this->add<Icon>(Face::ICON, dock[i].code, DIM);
      item->place(776 + 64 * i, 54);
      item->tap = [&stage, to = dock[i].to]() { stage.go(to); };
    }
    this->timer_ = this->add<Button>(icon::TIMER, "0:00", AMBER, 56);
    this->timer_->tap = [&stage]() { stage.go("timers"); };
    this->alarm_ = this->add<Button>(icon::BELL, "", hex(0xB9A8FF), 56);
    this->alarm_->tap = [&stage]() { stage.go("alarms"); };
    this->alarm_->alpha.jump(0);
    this->music_ = this->add<Button>(icon::MUSIC, "", ROSE, 56);
    this->music_->tap = [&stage]() { stage.go("music"); };
    this->offline_ = this->add<Text>(Face::TEXT, DIM);
    this->offline_->place(56, 372);
    this->timer_->alpha.jump(0), this->music_->alpha.jump(0);
  }

  void update() override {
    const Model &m = this->stage.model;
    static const char *const DAYS[] = {"Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"};
    static const char *const MONTHS[] = {"January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"};
    if (m.time_known) {
      this->date_->set(std::string(DAYS[m.weekday % 7]) + ", " + MONTHS[(m.month + 11) % 12] + " " + std::to_string(m.day));
      this->clock_->set(clock_text(m.hour, m.minute, m.h24));
      this->half_->set(m.h24 ? "" : m.hour < 12 ? "AM" : "PM");
      this->half_->place(48 + this->clock_->end() + 14, 104 + 148);
    }
    auto &w = m.weather;
    Ambience a;
    a.strength = 0.42f;
    if (w.known) {
      this->icon_->set(weather_icon(w.code, w.day), weather_color(w.code, w.day));
      this->temperature_->set(degrees(w.temperature));
      this->temperature_->place(968 - this->temperature_->end(), 262);
      this->sky_->set(weather_name(w.code, w.day));
      this->range_->set("Feels " + degrees(w.feels) + "   " + degrees(w.high) + " / " + degrees(w.low));
      std::vector<float> line;
      int n = std::min<int>(8, w.hours.size());
      for (int i = 0; i < n; i++) line.push_back(w.hours[i].temperature);
      if (line != this->line_) this->curve_->set(line, true), this->line_ = line;
      this->curve_->color = weather_color(w.code, w.day), this->curve_->color_end = n ? weather_color(w.hours[n - 1].code, w.hours[n - 1].day) : SKY;
      for (int i = 0; i < n; i++) {
        float part = n > 1 ? float(i) / (n - 1) : 0, x = 72 + 880 * part, y = 470 + this->curve_->y_at(part);
        this->temps_[i]->set(degrees(line[i])), this->temps_[i]->place(x, y - 48);
        this->hours_[i]->set(i == 0 ? "Now" : clock_text(w.hours[i].hour, -1, m.h24, true)), this->hours_[i]->place(x, 556);
      }
      bool wet = w.code > 48;
      a.one = w.day ? wet ? hex(0x3A62A8) : hex(0x2F7BFF) : hex(0x5A3CE0), a.two = weather_color(w.code, w.day);
      a.stars = !w.day && w.code <= 2;
    }
    this->ambience(a);

    float x = 56;
    const Model::Timer *first = nullptr;
    for (auto &t : m.timers) if (first == nullptr || t.left < first->left) first = &t;
    if (first != nullptr) {
      this->timer_->set(icon::TIMER, duration(first->left) + (first->label.empty() ? "" : "  " + first->label), AMBER);
      this->timer_->place(x, 352), x += this->timer_->width + 14;
    }
    this->timer_->show(first != nullptr);
    const Model::Alarm *next = m.alarms.empty() || (first != nullptr && m.music.on) ? nullptr : &m.alarms[0];
    if (next != nullptr && next->days == 0 && next->when != "Today" && next->when != "Tomorrow" && next->when.rfind("Snoozed", 0) != 0) next = nullptr;
    if (next != nullptr) {
      this->alarm_->set(icon::BELL, clock_text(next->hour, next->minute, m.h24, true), hex(0xB9A8FF));
      this->alarm_->place(x, 352), x += this->alarm_->width + 14;
    }
    this->alarm_->show(next != nullptr);
    if (m.music.on) {
      std::string title = m.music.title;
      if (font(Face::BODY).width(title) > 300) title = font(Face::BODY).wrap(title, 300, 1)[0];
      this->music_->set(m.music.paused ? icon::PAUSE : icon::MUSIC, title, m.music.one);
      this->music_->place(x, 352);
    }
    this->music_->show(m.music.on);
    this->offline_->set(m.connected || first != nullptr || next != nullptr || m.music.on ? "" : "Ovi is not connected");
  }

 protected:
  Text *date_, *half_, *sky_, *range_, *hours_[8], *temps_[8], *offline_;
  Rolling *clock_, *temperature_;
  Icon *icon_;
  Curve *curve_;
  Button *timer_, *alarm_, *music_;
  std::vector<float> line_;
};
std::unique_ptr<Screen> make_home(Stage &stage) { return std::make_unique<Home>(stage); }

}  // namespace ovi_screens
