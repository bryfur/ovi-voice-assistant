#ifdef __riscv
#pragma GCC optimize("O3")
#endif

#include "icons.h"
#include "stage.h"
#include "words.h"

namespace ovi_screens {

using namespace look;

/// How far the song is: a thread of light.
class Thread : public Item {
 public:
  explicit Thread(int width) : width(width) {}
  Patch box() const override { return {-24, -24, this->width + 24, 24}; }
  void paint(Painter &p, float x, float y, float alpha) override {
    int left = std::lround(x), top = std::lround(y), at = this->width * std::clamp<float>(this->part, 0, 1);
    p.box({left, top - 2, left + this->width, top + 2}, 2, WHITE, alpha * 0.14f);
    p.box({left, top - 2, left + at, top + 2}, 2, this->color, alpha);
    p.glow(left + at, y, 20, this->color, alpha * 0.95f);
  }
  bool step(float seconds) override { return this->part.step(seconds, 0.0004f); }
  int width;
  Color color{ROSE};
  Glide part{0, 8};
};

class Music : public Screen {
 public:
  explicit Music(Stage &stage) : Screen(stage) {
    this->header("Music");
    this->shadow_ = this->add<Plate>(376, 376, 30);
    this->shadow_->place(56, 116);
    this->note_ = this->add<Icon>(Face::ICON_HUGE, icon::MUSIC, DIM);
    this->note_->place(244, 304);
    this->art_ = this->add<Picture>();
    this->art_->place(64, 124);
    this->title_ = this->add<Text>(Face::HUGE_, WHITE, 484, 2);
    this->artist_ = this->add<Text>(Face::HEAD, ROSE, 484, 1);
    this->next_ = this->add<Text>(Face::TEXT, DIM, 484, 1);
    this->next_->place(484, 538);
    this->thread_ = this->add<Thread>(484);
    this->thread_->place(484, 372);
    this->at_ = this->add<Text>(Face::TEXT, SOFT);
    this->at_->place(484, 386);
    this->length_ = this->add<Text>(Face::TEXT, DIM, 0, 1, 1);
    this->length_->place(968, 386);
    struct { uint32_t code; float x, back; const char *what; } buttons[] = {{icon::PAUSE, 726, 46, "toggle"}, {icon::NEXT, 836, 34, "next"}, {icon::STOP, 616, 34, "stop"}};
    for (int i = 0; i < 3; i++) {
      auto *b = this->buttons_[i] = this->add<Icon>(Face::ICON, buttons[i].code, WHITE);
      b->back = buttons[i].back, b->place(buttons[i].x, 468);
      b->tap = [this, what = std::string(buttons[i].what)]() {
        auto &m = this->stage.model.music;
        std::string act = what == "toggle" ? m.paused ? "resume" : "pause" : what;
        send("{\"t\":\"music\",\"do\":\"" + act + "\"}");
        if (what == "toggle") m.paused = !m.paused, this->update();  // at once
      };
    }
    this->none_ = this->add<Text>(Face::HUGE_, SOFT, 480, 3);
    this->none_->place(484, 200);
    this->none_->set("Say \"Hey Ovi, play some Miles Davis\"");
  }
  void enter() override {
    this->art_->rise(0, 16);
    this->title_->rise(0.04f), this->artist_->rise(0.08f);
    this->thread_->part.jump(0);
  }
  void update() override {
    auto &m = this->stage.model.music;
    this->none_->show(!m.on);
    for (Item *i : std::initializer_list<Item *>{this->title_, this->artist_, this->next_, this->thread_, this->at_, this->length_}) i->show(m.on);
    for (auto *b : this->buttons_) b->show(m.on);
    auto art = m.on ? this->stage.model.image(m.art) : nullptr;
    if (art != this->art_->image) this->art_->image = art, this->art_->stale = true;
    this->art_->show(art != nullptr);
    Color one = m.on ? m.one : VIOLET, two = m.on ? m.two : hex(0x2E7BFF);
    Ambience a;
    a.one = one, a.two = two, a.x1 = 0.08f, a.y1 = 0.6f, a.x2 = 1.0f, a.y2 = 1.0f, a.size = 0.75f, a.strength = 0.75f;
    this->ambience(a);
    if (!m.on) return;
    Color bright = mix(one, WHITE, 0.25f);
    this->title_->set(m.title);
    int lines = this->title_->lines.size();
    float top = lines > 1 ? 128 : 178;
    if (this->title_->y.to != top) this->title_->x.jump(484), this->title_->y.to = top;
    if (this->title_->y.now == 0) this->title_->y.jump(top);
    this->artist_->set(m.artist), this->artist_->tint(bright);
    this->artist_->x.jump(484), this->artist_->y.to = top + this->title_->height() + 22;
    if (this->artist_->y.now == 0) this->artist_->y.jump(this->artist_->y.to);
    this->next_->set(m.next.empty() ? "" : "Next: " + m.next);
    this->thread_->color = bright;
    this->thread_->part.to = m.length > 0 ? m.position / m.length : 0;
    this->at_->set(duration(m.position, false));
    this->length_->set(m.length > 0 ? duration(m.length, false) : "");
    this->buttons_[0]->set(m.paused ? icon::PLAY : icon::PAUSE, WHITE);
    this->buttons_[0]->plate = bright, this->buttons_[0]->plate_alpha = 0.22f;
  }

 protected:
  Plate *shadow_;
  Icon *note_, *buttons_[3];
  Picture *art_;
  Text *title_, *artist_, *next_, *at_, *length_, *none_;
  Thread *thread_;
};
std::unique_ptr<Screen> make_music(Stage &stage) { return std::make_unique<Music>(stage); }

}  // namespace ovi_screens
