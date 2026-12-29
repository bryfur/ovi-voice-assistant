#ifdef __riscv
#pragma GCC optimize("O3")
#endif

#include "icons.h"
#include "stage.h"
#include "words.h"

#include <cmath>

namespace ovi_screens {

using namespace look;

/// Alarms and reminders: a list of them, a clock to set one, and the screen
/// that rings.
class Alarms : public Screen {
 public:
  explicit Alarms(Stage &stage) : Screen(stage) {
    this->view = {0, 92, WIDTH, HEIGHT};
    this->header("Alarms");
    this->timers_ = this->add<Icon>(Face::ICON, icon::TIMER, DIM);
    this->timers_->place(904, 54);
    this->timers_->tap = [&stage]() { stage.go("timers"); };
    this->new_ = this->add<Icon>(Face::ICON, icon::PLUS, WHITE);
    this->new_->place(968, 54);
    this->new_->tap = [this]() { this->mode_ = SET, this->hour_ = 7, this->minute_ = 0, this->days_ = 0, this->update(); };

    this->none_ = this->add<Text>(Face::HUGE_, SOFT, 0, 1, 0.5f);
    this->none_->place(512, 214), this->none_->set("No alarms");
    this->hint_ = this->add<Text>(Face::HEAD, DIM, 0, 1, 0.5f);
    this->hint_->place(512, 300), this->hint_->set("“Wake me up at seven”");
    for (auto &r : this->rows_) {
      r.plate = this->add<Plate>(912, 108);
      r.time = this->add<Text>(Face::HUGE_, WHITE);
      r.half = this->add<Text>(Face::BODY, DIM);
      r.when = this->add<Text>(Face::BODY, WHITE, 0, 1, 1);
      r.label = this->add<Text>(Face::TEXT, SOFT, 0, 1, 1);
      r.off = this->add<Icon>(Face::ICON, icon::CLOSE, DIM);
      for (Item *i : r.all()) i->scrolls = true;
    }

    // Setting one
    this->clock_ = this->add<Rolling>(Face::CLOCK);
    this->half_ = this->add<Text>(Face::HEAD, SOFT);
    for (int i = 0; i < 4; i++) {
      auto *b = this->turn_[i] = this->add<Icon>(Face::ICON, i % 2 ? icon::CARET_DOWN : icon::CARET_UP, WHITE);
      b->back = 34;
      b->tap = [this, i]() {
        int by = i % 2 ? -1 : 1;
        if (i < 2) this->hour_ = (this->hour_ + by + 24) % 24; else this->minute_ = (this->minute_ + 5 * by + 60) % 60;
        this->up_ = by > 0, this->update();
      };
    }
    static const char *const DAYS[] = {"S", "M", "T", "W", "T", "F", "S"};
    for (int i = 0; i < 7; i++) {
      auto *b = this->day_[i] = this->add<Icon>(Face::ICON, 0, WHITE);
      b->back = 30, b->place(512 + (i - 3) * 76, 440);
      b->tap = [this, i]() { this->days_ ^= 1 << i, this->update(); };
      this->letter_[i] = this->add<Text>(Face::BODY, WHITE, 0, 1, 0.5f);
      this->letter_[i]->place(512 + (i - 3) * 76, 440 - font(Face::BODY).height / 2), this->letter_[i]->set(DAYS[i]);
    }
    this->cancel_ = this->add<Button>(0, "Cancel", SOFT, 64);
    this->cancel_->tap = [this]() { this->mode_ = LIST, this->update(); };
    this->set_ = this->add<Button>(icon::BELL, "Set alarm", WHITE, 64);
    this->set_->color = VIOLET, this->set_->strength = 0.45f;
    this->set_->tap = [this]() {
      send("{\"t\":\"alarm\",\"do\":\"set\",\"hour\":" + std::to_string(this->hour_) + ",\"minute\":" + std::to_string(this->minute_) + ",\"days\":" + std::to_string(this->days_) + "}");
      this->mode_ = LIST, this->update();
    };

    // Ringing
    this->bell_ = this->add<Icon>(Face::ICON_BIG, icon::BELL, AMBER);
    this->bell_->place(512, 92);
    this->what_ = this->add<Text>(Face::HUGE_, WHITE, 860, 2, 0.5f);
    this->snooze_ = this->add<Button>(icon::MOON, "Snooze", WHITE, 92);
    this->snooze_->tap = []() { send("{\"t\":\"alarm\",\"do\":\"snooze\"}"); };
    this->stop_ = this->add<Button>(icon::CHECK, "Stop", WHITE, 92);
    this->stop_->color = CORAL, this->stop_->strength = 0.55f, this->snooze_->strength = 0.14f;
    for (auto &i : this->items) i->alpha.jump(0);
  }
  void leave() override { this->mode_ = LIST; }

  void update() override {
    const Model &m = this->stage.model;
    const Model::Alarm *ringing = nullptr;
    for (auto &a : m.alarms) if (a.ringing) { ringing = &a; break; }
    this->rings_ = ringing != nullptr;
    bool list = !ringing && this->mode_ == LIST, set = !ringing && this->mode_ == SET;
    Ambience a;
    a.one = ringing ? AMBER : hex(0x5A3CE0), a.two = ringing ? CORAL : hex(0x2F5BFF);
    a.x1 = 0.5f, a.y1 = 1.15f, a.x2 = 0.5f, a.y2 = -0.35f, a.strength = ringing ? 0.95f : 0.5f, a.stars = !ringing;
    this->ambience(a);

    for (int i = 0; i < 2; i++) this->items[i]->show(!ringing);  // the header
    this->timers_->show(list), this->new_->show(list);
    int n = list ? std::min<int>(m.alarms.size(), ROWS) : 0;
    this->none_->show(list && n == 0), this->hint_->show(list && n == 0);
    this->length = 24 + n * 122;
    for (int i = 0; i < ROWS; i++) {
      auto &r = this->rows_[i];
      for (Item *item : r.all()) item->show(i < n);
      if (i >= n) continue;
      auto &alarm = m.alarms[i];
      float y = 104 + i * 122;
      Color color = alarm.reminder ? SKY : i == 0 ? AMBER : WHITE;
      if (!(r.plate->color == color)) r.plate->color = color, r.plate->stale = true;
      r.plate->place(56, y);
      r.time->set(clock_text(alarm.hour, alarm.minute, m.h24)), r.time->tint(color);
      r.time->place(88, y + 54 - font(Face::HUGE_).height / 2.0f);
      r.half->set(m.h24 ? "" : alarm.hour < 12 ? "AM" : "PM");
      r.half->place(88 + font(Face::HUGE_).width(r.time->text) + 12, y + 54 - 4);
      bool named = !alarm.label.empty();
      std::string label = alarm.label;
      if (named && font(Face::BODY).width(label) > 520) label = font(Face::BODY).wrap(label, 520, 1)[0];
      if (named) label[0] = std::toupper(label[0]);
      r.when->set(named ? label : alarm.when), r.when->place(860, named ? y + 18 : y + 54 - font(Face::BODY).height / 2.0f);
      r.label->set(named ? alarm.when : ""), r.label->place(860, y + 60);
      r.off->place(918, y + 54);
      r.off->tap = [id = alarm.id]() { send("{\"t\":\"alarm\",\"do\":\"cancel\",\"number\":" + std::to_string(id) + "}"); };
    }

    // The clock is the one being set, or the time while it rings
    bool worded = ringing && ringing->reminder;
    int hour = set ? this->hour_ : m.hour, minute = set ? this->minute_ : m.minute;
    if (set || ringing) {
      this->clock_->set(clock_text(hour, minute, m.h24), this->up_);
      float left = 512 - this->clock_->end() / 2, top = set ? 112 : 130;
      this->clock_->place(left, top);
      this->half_->set(m.h24 ? "" : hour < 12 ? "AM" : "PM");
      this->half_->place(left + this->clock_->end() + 18, top + 148);
      float edge = this->clock_->end() / 2 + (m.h24 ? 70 : 140);
      for (int i = 0; i < 4; i++) this->turn_[i]->place(i < 2 ? 512 - this->clock_->end() / 2 - 70 : 512 + edge, top + (i % 2 ? 190 : 90));
    }
    this->clock_->show(set || (ringing && !worded)), this->half_->show(set || (ringing && !worded));
    for (auto *t : this->turn_) t->show(set);
    for (int i = 0; i < 7; i++) {
      bool on = this->days_ >> i & 1;
      this->day_[i]->show(set), this->letter_[i]->show(set);
      this->day_[i]->plate = on ? VIOLET : WHITE, this->day_[i]->plate_alpha = on ? 0.6f : 0.07f, this->day_[i]->stale = true;
      this->letter_[i]->tint(on ? WHITE : DIM);
    }
    this->cancel_->show(set), this->set_->show(set);
    float wide = this->cancel_->width + 16 + this->set_->width;
    this->cancel_->place(512 - wide / 2, 508), this->set_->place(512 - wide / 2 + this->cancel_->width + 16, 508);

    this->bell_->show(this->rings_), this->what_->show(this->rings_), this->snooze_->show(this->rings_), this->stop_->show(this->rings_);
    if (ringing) {
      std::string label = ringing->label;
      if (!label.empty()) label[0] = std::toupper(label[0]);
      this->what_->set(label);
      this->what_->place(512, worded ? 262 - this->what_->height() / 2.0f : 368);
      this->stop_->set(icon::CHECK, worded ? "Done" : "Stop", WHITE);
      this->stop_->tap = [id = ringing->id]() { send("{\"t\":\"alarm\",\"do\":\"cancel\",\"number\":" + std::to_string(id) + "}"); };
      float wide = this->snooze_->width + 24 + this->stop_->width;
      this->snooze_->place(512 - wide / 2, 470), this->stop_->place(512 - wide / 2 + this->snooze_->width + 24, 470);
    }
  }
  void step(float seconds) override {
    if (!this->rings_) return;
    this->time_ += seconds;
    float swing = std::fmod(this->time_, 2.4f);  // in time with the chime
    this->bell_->place(512 + (swing < 1 ? 10 * (1 - swing) * std::sin(swing * 40) : 0), 92);
  }

 protected:
  static constexpr int ROWS = 8;
  struct Row {
    Plate *plate;
    Text *time, *half, *when, *label;
    Icon *off;
    std::vector<Item *> all() const { return {plate, time, half, when, label, off}; }
  } rows_[ROWS];
  enum { LIST, SET } mode_{LIST};
  int hour_{7}, minute_{0}, days_{0};
  bool up_{true}, rings_{false};
  float time_{0};
  Icon *timers_, *new_, *turn_[4], *day_[7], *bell_;
  Text *none_, *hint_, *half_, *letter_[7], *what_;
  Rolling *clock_;
  Button *cancel_, *set_, *snooze_, *stop_;
};
std::unique_ptr<Screen> make_alarms(Stage &stage) { return std::make_unique<Alarms>(stage); }

}  // namespace ovi_screens
