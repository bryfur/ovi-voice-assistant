#ifdef __riscv
#pragma GCC optimize("O3")
#endif

#include "icons.h"
#include "stage.h"

#include <cstring>

namespace ovi_screens {

using namespace look;

class Slider : public Item {
 public:
  Slider(uint32_t code, const char *key, Color color) : code(code), key(key), color(color) {}
  static constexpr int WIDE = 780;
  Patch box() const override { return {-34, -34, WIDE + 92, 34}; }
  void paint(Painter &p, float x, float y, float alpha) override {
    int l = std::lround(x) + 34, t = std::lround(y), at = this->part * WIDE;
    p.icon(Face::ICON, this->code, x - 10, y, SOFT, alpha);
    p.box({l, t - 3, l + WIDE, t + 3}, 3, WHITE, alpha * 0.14f);
    p.box({l, t - 3, l + at, t + 3}, 3, this->color, alpha);
    p.glow(l + at, y, 30, this->color, alpha);
    p.box({l + at - 11, t - 11, l + at + 11, t + 11}, 11, WHITE, alpha);
  }
  bool step(float seconds) override { return this->part.step(seconds, 0.001f); }
  bool drag(const Touch &t, float x, float) override {
    float part = std::clamp((x - 34) / WIDE, 0.0f, 1.0f);
    this->part.to = part;
    int value = std::lround(part * 100);
    if (value != this->value) this->value = value, change_setting(this->key, std::max(value, this->least));
    return true;
  }
  uint32_t code;
  const char *key;
  Color color;
  Glide part{0, 26};
  int value{-1}, least{0};
};

class Toggle : public Item {
 public:
  Patch box() const override { return {-4, -4, 80, 48}; }
  void paint(Painter &p, float x, float y, float alpha) override {
    Patch b = rect(std::lround(x), std::lround(y), 76, 44);
    p.box(b, 22, mix(hex(0x3A4052), MINT, this->part), alpha * (0.55f + 0.35f * this->part));
    p.box(rect(b.left + 4 + std::lround(32 * this->part), b.top + 4, 36, 36), 18, WHITE, alpha);
  }
  bool step(float seconds) override { return this->part.step(seconds, 0.01f); }
  Glide part{0, 16};
};

/// Letters to touch.
class Keys : public Item {
 public:
  std::function<void(uint32_t)> typed;  // 8 erases, 13 is done
  Patch box() const override { return {0, 0, 960, 300}; }
  void paint(Painter &p, float x, float y, float alpha) override {
    this->each([&](Patch b, uint32_t code, const std::string &label) {
      b = b.moved(std::lround(x), std::lround(y));
      if (b.cut(p.clip).empty()) return;
      bool down = code == this->down;
      p.box(b, 14, code == 13 ? SKY : WHITE, alpha * (code == 13 ? 0.45f : down ? 0.35f : 0.09f), 0.6f);
      float cx = (b.left + b.right) / 2.0f, cy = (b.top + b.bottom) / 2.0f;
      if (code == 8) return p.icon(Face::ICON, icon::ERASE, cx, cy, WHITE, alpha);
      if (code == 1) return p.icon(Face::ICON, icon::SHIFT, cx, cy, this->upper ? SKY : WHITE, alpha);
      const Font &f = font(Face::BODY);
      p.text(f, label, cx - f.width(label) / 2.0f, cy - f.height / 2.0f, WHITE, alpha);
    });
  }
  bool drag(const Touch &t, float x, float y) override {
    uint32_t hit = 0;
    this->each([&](Patch b, uint32_t code, const std::string &) { if (b.grown(5).has(x, y)) hit = code; });
    if (hit != this->down) this->stale = true;
    this->down = t.kind == Touch::UP ? 0 : hit;
    if (t.kind == Touch::UP && hit != 0) {
      if (hit == 1) this->upper = !this->upper;
      else if (hit == 2) this->signs = !this->signs;
      else if (this->typed) this->typed(hit);
    }
    return true;
  }
  bool upper{false}, signs{false};
  uint32_t down{0};

 protected:
  void each(const std::function<void(Patch, uint32_t, const std::string &)> &key) const {
    static const char *const LETTERS[] = {"1234567890", "qwertyuiop", "asdfghjkl", "zxcvbnm"};
    static const char *const SIGNS[] = {"1234567890", "!@#$%^&*()", "-_=+[]{};", ":'\",.?/"};
    for (int r = 0; r < 4; r++) {
      const char *row = (this->signs ? SIGNS : LETTERS)[r];
      int n = strlen(row), left = (960 - n * 96 + 8) / 2;
      for (int i = 0; i < n; i++) {
        char c = this->upper && !this->signs && row[i] >= 'a' ? row[i] - 32 : row[i];
        key(rect(left + i * 96, r * 60, 88, 52), c, std::string(1, c));
      }
      if (r == 3) key(rect(0, 180, 128, 52), 1, ""), key(rect(832, 180, 128, 52), 8, "");
    }
    key(rect(0, 240, 128, 52), 2, this->signs ? "abc" : "#+=");
    key(rect(144, 240, 560, 52), ' ', "space");
    key(rect(720, 240, 240, 52), 13, "Join");
  }
};

class Settings : public Screen {
 public:
  explicit Settings(Stage &stage) : Screen(stage) {
    Ambience a;
    a.one = hex(0x3C5AFF), a.two = VIOLET, a.x1 = 0.0f, a.y1 = 1.1f, a.x2 = 1.0f, a.y2 = -0.2f, a.strength = 0.5f;
    this->ambience(a);
    this->view = {0, 96, WIDTH, HEIGHT};
  }
  void enter() override { this->page_ = 0, this->build_(); }
  void update() override {
    if (this->page_ == 1 && this->stage.model.networks.size() != this->shown_) this->build_();
    if (this->message_ != nullptr) this->message_->set(this->stage.model.network_message);
  }

 protected:
  template<typename T> T *row_(T *item, float x, float y) { item->place(x, y), item->scrolls = true; return item; }
  void label_(const std::string &text, float y, Color color = WHITE, float x = 72) { this->row_(this->add<Text>(Face::BODY, color, 800, 1), x, y)->set(text); }
  void switch_(const std::string &text, const char *key, int &value, float y) {
    this->label_(text, y);
    auto *plate = this->row_(this->add<Plate>(880, 64, 20), 56, y - 12);
    plate->strength = 0.0f, plate->rim = false;
    auto *t = this->row_(this->add<Toggle>(), 852, y - 2);
    t->part.jump(value);
    plate->tap = t->tap = [t, key, &value]() { value = !value, t->part.to = value, change_setting(key, value); };
  }
  void build_() {
    auto &m = this->stage.model;
    auto &s = m.settings;
    this->items.clear(), this->message_ = nullptr, this->entry_ = nullptr;
    this->stage.repaint();
    float y = 118;
    if (this->page_ == 0) {
      this->header("Settings");
      this->label_("Brightness", y, DIM), y += 62;
      auto *b = this->row_(this->add<Slider>(icon::SUN_DIM, "brightness", AMBER), 92, y);
      b->part.jump(s.brightness / 100.0f), b->least = 5, y += 50;
      this->label_("Volume", y, DIM), y += 62;
      auto *v = this->row_(this->add<Slider>(icon::SPEAKER, "volume", SKY), 92, y);
      v->part.jump(s.volume / 100.0f), y += 62;
      auto *wifi = this->row_(this->add<Plate>(912, 72, 22), 56, y);
      wifi->tap = [this]() { this->page_ = 1, this->build_(); change_setting("scan", 1); };
      this->label_("WiFi", y + 18, WHITE, 84);
      auto *n = this->row_(this->add<Text>(Face::BODY, DIM, 0, 1, 1), 940, y + 18);
      n->set(m.network), y += 100;
      this->label_("Screen off after", y);
      int minutes[] = {0, 1, 5, 15};
      float x = 494;
      for (int i = 0; i < 4; i++) {
        auto *c = this->row_(this->add<Button>(0, minutes[i] == 0 ? "Never" : std::to_string(minutes[i]) + " min", s.sleep == minutes[i] ? WHITE : DIM, 52), x, y - 6);
        if (s.sleep == minutes[i]) c->color = SKY, c->strength = 0.3f;
        c->tap = [this, value = minutes[i]]() { this->stage.model.settings.sleep = value; change_setting("sleep", value); float at = this->scroll; this->build_(); this->scroll.jump(at); };
        x += c->width + 12;
      }
      y += 80;
      this->switch_("Microphone", "microphone", s.microphone, y), y += 72;
      this->switch_("Wake with \"Hey Ovi\"", "wake_word", s.wake_word, y), y += 72;
      this->switch_("24-hour clock", "clock24", s.clock24, y), y += 72;
      this->switch_("Turn the screen around", "flip", s.flip, y), y += 90;
      this->label_("Address   " + m.address, y, DIM), y += 40;
      this->label_("Version   " + m.firmware, y, DIM), y += 70;
    } else if (this->page_ == 1) {
      this->header("WiFi");
      this->items.front()->tap = [this]() { this->page_ = 0, this->build_(); };
      this->message_ = this->row_(this->add<Text>(Face::BODY, AMBER, 880, 1), 72, y);
      this->message_->set(m.network_message);
      if (!m.network_message.empty()) y += 50;
      this->shown_ = m.networks.size();
      if (m.networks.empty()) this->label_("Looking for networks", y, DIM);
      for (auto &n : m.networks) {
        auto *plate = this->row_(this->add<Plate>(912, 66, 22), 56, y);
        plate->tap = [this, n]() {
          if (n.name == this->stage.model.network) return;
          this->chosen_ = n.name;
          if (n.locked) this->page_ = 2, this->build_(); else change_setting("join:" + n.name + "\n", 1);
        };
        this->label_(n.name, y + 15, n.name == m.network ? SKY : WHITE, 84);
        this->row_(this->add<Icon>(Face::ICON, icon::WIFI, n.signal > -60 ? WHITE : n.signal > -72 ? SOFT : DIM), 930, y + 33);
        if (n.locked) this->row_(this->add<Icon>(Face::ICON, icon::LOCK, DIM), 880, y + 33);
        y += 78;
      }
    } else {
      this->header(this->chosen_);
      this->items.front()->tap = [this]() { this->page_ = 1, this->build_(); };
      auto *plate = this->add<Plate>(880, 74, 22);
      plate->place(72, 130);
      this->entry_ = this->add<Text>(Face::HEAD, DIM, 820, 1);
      this->entry_->place(100, 146);
      this->entry_->set("Password");
      this->typed_.clear();
      auto *keys = this->add<Keys>();
      keys->place(32, 272);
      keys->typed = [this](uint32_t code) {
        if (code == 13) {
          if (this->typed_.size() < 8) return;  // too short for any network
          change_setting("join:" + this->chosen_ + "\n" + this->typed_, 1);
          this->page_ = 1, this->build_();
          return;
        }
        if (code == 8) { if (!this->typed_.empty()) this->typed_.pop_back(); } else if (this->typed_.size() < 63) this->typed_ += char(code);
        this->entry_->tint(this->typed_.empty() ? DIM : WHITE);
        this->entry_->set(this->typed_.empty() ? "Password" : this->typed_);
      };
      y = 0;
    }
    this->length = this->page_ == 2 ? 0 : y - this->view.top + 20;
  }
  int page_{0};
  size_t shown_{0};
  std::string chosen_, typed_;
  Text *message_{nullptr}, *entry_{nullptr};
};
std::unique_ptr<Screen> make_settings(Stage &stage) { return std::make_unique<Settings>(stage); }

}  // namespace ovi_screens
