#ifdef __riscv
#pragma GCC optimize("O3")
#endif

#include "icons.h"
#include "stage.h"
#include "words.h"

#include <cmath>

namespace ovi_screens {

using namespace look;

class Timers : public Screen {
 public:
  explicit Timers(Stage &stage) : Screen(stage) {
    this->header("Timers");
    auto *alarms = this->add<Icon>(Face::ICON, icon::BELL, DIM);
    alarms->place(968, 54), alarms->tap = [&stage]() { stage.go("alarms"); };
    for (auto &d : this->dials_) {
      d.ring = this->add<Ring>(170, 10, AMBER);
      d.time = this->add<Text>(Face::CENTS, WHITE, 0, 1, 0.5f);
      d.label = this->add<Text>(Face::HEAD, SOFT, 0, 1, 0.5f);
      d.more = this->add<Button>(0, "+1 min", SOFT, 60);
      d.stop = this->add<Button>(0, "Cancel", CORAL, 60);
    }
    this->ask_ = this->add<Text>(Face::HUGE_, SOFT, 0, 1, 0.5f);
    this->ask_->place(512, 150);
    this->ask_->set("How long?");
    int minutes[] = {1, 3, 5, 10, 15, 30}, x = 512 - 5 * 75;
    for (int i = 0; i < 6; i++) {
      auto *b = this->quick_[i] = this->add<Icon>(Face::ICON, 0, WHITE);
      b->back = 62, b->plate = AMBER, b->plate_alpha = 0.14f;
      b->place(x + i * 150, 340);
      b->tap = [m = minutes[i]]() { send("{\"t\":\"timer\",\"do\":\"set\",\"seconds\":" + std::to_string(60 * m) + "}"); };
      this->numbers_[i] = this->add<Text>(Face::HUGE_, WHITE, 0, 1, 0.5f);
      this->numbers_[i]->place(x + i * 150, 292);
      this->numbers_[i]->set(std::to_string(minutes[i]));
      this->units_[i] = this->add<Text>(Face::TEXT, DIM, 0, 1, 0.5f);
      this->units_[i]->place(x + i * 150, 412);
      this->units_[i]->set("min");
    }
  }
  void update() override {
    auto &timers = this->stage.model.timers;
    int n = std::min<int>(timers.size(), 3);
    bool ringing = false;
    for (auto &t : timers) ringing |= t.ringing;
    Ambience a;
    a.one = ringing ? CORAL : AMBER, a.two = hex(0x8A3CFF), a.x1 = 0.5f, a.y1 = 1.2f, a.x2 = 0.5f, a.y2 = -0.4f, a.strength = ringing ? 0.95f : 0.55f;
    this->ambience(a);
    this->ask_->show(n == 0);
    for (int i = 0; i < 6; i++) this->quick_[i]->show(n == 0), this->numbers_[i]->show(n == 0), this->units_[i]->show(n == 0);
    float radius = n == 1 ? 196 : n == 2 ? 170 : 136, gap = n == 3 ? 322 : 420;
    for (int i = 0; i < 3; i++) {
      auto &d = this->dials_[i];
      bool on = i < n;
      for (Item *item : std::initializer_list<Item *>{d.ring, d.time, d.label, d.more, d.stop}) item->show(on);
      if (!on) { d.ring->part.jump(0); continue; }
      auto &t = timers[i];
      float x = 512 + (i - (n - 1) / 2.0f) * gap, y = 284;
      if (radius != d.ring->radius || x != d.ring->x.to) d.ring->radius = radius, d.ring->place(x, y), d.time->place(x, 0), d.label->place(x, 0);
      d.ring->color = t.ringing ? CORAL : AMBER, d.ring->width = n == 3 ? 8 : 10;
      d.ring->part.to = t.ringing ? 1 : t.total > 0 ? t.left / t.total : 0;
      d.time->face = n == 3 ? Face::HUGE_ : Face::CENTS;
      std::string text = t.ringing ? "0:00" : duration(t.left);
      if (d.time->text != text) d.time->set(text);
      d.time->y.jump(y - font(d.time->face).height / 2.0f - 6);
      d.label->set(t.ringing ? "Time's up" : t.label.empty() ? "Timer" : t.label);
      d.label->tint(t.ringing ? CORAL : SOFT);
      d.label->y.jump(y + (n == 3 ? 34 : 50));
      auto act = [name = quoted(t.label)](const char *what) { send(std::string("{\"t\":\"timer\",\"do\":\"") + what + "\",\"label\":" + name + "}"); };
      d.stop->set(0, t.ringing ? "Stop" : "Cancel", t.ringing ? WHITE : CORAL);
      d.stop->color = CORAL, d.stop->strength = t.ringing ? 0.5f : 0.10f;
      d.more->tap = [act]() { act("more"); }, d.stop->tap = [act]() { act("cancel"); };
      float wide = d.more->width + 12 + d.stop->width, top = n == 3 ? 452 : 512;
      d.more->place(x - wide / 2, top), d.stop->place(x - wide / 2 + d.more->width + 12, top);
    }
  }
  void step(float seconds) override {
    this->time_ += seconds;
    auto &timers = this->stage.model.timers;
    for (size_t i = 0; i < std::min<size_t>(timers.size(), 3); i++) {
      if (!timers[i].ringing) continue;
      this->dials_[i].ring->width = 12 + 5 * std::sin(this->time_ * 7), this->dials_[i].ring->stale = true;
    }
  }

 protected:
  struct Dial { Ring *ring; Text *time, *label; Button *more, *stop; } dials_[3];
  Text *ask_, *numbers_[6], *units_[6];
  Icon *quick_[6];
  float time_{0};
};
std::unique_ptr<Screen> make_timers(Stage &stage) { return std::make_unique<Timers>(stage); }

}  // namespace ovi_screens
