#ifdef __riscv
#pragma GCC optimize("O3")
#endif

#include "icons.h"
#include "stage.h"

#include <cmath>

namespace ovi_screens {

using namespace look;

/// What is said, by both, as it is said.
class VoiceScreen : public Screen {
 public:
  explicit VoiceScreen(Stage &stage) : Screen(stage) {
    Ambience a;
    a.one = hex(0x1A6BFF), a.two = VIOLET, a.x1 = 0.5f, a.y1 = 1.25f, a.x2 = 0.5f, a.y2 = 1.5f, a.size = 0.8f, a.strength = 0.7f;
    this->ambience(a);
    this->hint_ = this->add<Text>(Face::HUGE_, DIM);
    this->hint_->place(72, 170);
    this->heard_ = this->add<Speech>(Face::HUGE_, 880, 3);
    this->heard_->place(72, 170);
    this->asked_ = this->add<Text>(Face::BODY, DIM, 880, 1);
    this->asked_->place(72, 44);
    this->working_ = this->add<Text>(Face::HEAD, SOFT, 880, 1);
    this->working_->place(72, 170);
    for (auto &line : this->reply_) line = this->add<Text>(Face::TITLE, WHITE, 880, 1);
    auto *close = this->add<Icon>(Face::ICON, icon::CLOSE, DIM);
    close->place(968, 54);
    close->tap = []() { send("{\"t\":\"stop\"}"); };
  }
  void enter() override {
    for (auto *t : {this->asked_, this->working_}) t->set(""), t->alpha.jump(0);
    this->heard_->set("", ""), this->heard_->alpha.jump(0);
    for (auto *t : this->reply_) t->set(""), t->alpha.jump(0);
    this->said_.clear(), this->lines_ = 0, this->first_ = 0;
    this->hint_->alpha.jump(0);
  }
  void update() override {
    const Model &m = this->stage.model;
    bool answering = !m.reply.empty() || !m.working.empty();
    this->hint_->set("I'm listening");
    this->hint_->show(m.voice == Model::Voice::LISTENING && m.heard.empty() && m.guess.empty());
    this->heard_->set(m.heard, m.guess);
    this->heard_->show(!answering);
    this->asked_->set(m.heard);
    this->asked_->show(answering);
    this->working_->set(m.working);
    this->working_->show(!m.working.empty() && m.reply.empty());
    if (m.reply != this->said_) this->tell_(m.reply);
  }
  void perform(float seconds) override;

 protected:
  // The answer, a line at a time; the oldest make way
  void tell_(const std::string &reply) {
    constexpr int ROOM = 6;
    if (reply.compare(0, this->said_.size(), this->said_) != 0 || this->said_.empty()) {
      for (auto *t : this->reply_) t->alpha.jump(0), t->set("");
      this->lines_ = 0, this->first_ = 0;
    }
    this->said_ = reply;
    auto lines = font(Face::TITLE).wrap(reply, 880);
    int count = lines.size(), first = std::max(0, count - ROOM), pitch = 54;
    for (int i = std::max(0, this->lines_ - 1); i < count; i++) {
      Text *t = this->reply_[i % 8];
      bool fresh = i >= this->lines_;
      t->set(lines[i]);
      if (fresh) t->x.jump(72), t->y.jump(120 + (i - this->first_) * pitch), t->rise(0, 26);
    }
    for (int i = std::max(0, count - 8); i < count; i++) {
      this->reply_[i % 8]->y.to = 120 + (i - first) * pitch;
      this->reply_[i % 8]->alpha.to = i < first ? 0 : 1;
    }
    this->lines_ = count, this->first_ = first;
  }

  Speech *heard_;
  Text *hint_, *asked_, *working_, *reply_[8];
  std::string said_;
  int lines_{0}, first_{0};
  float time_{0};
  Glide level_{0, 14}, thinking_{0, 5}, speaking_{0, 5}, on_{0, 6};
};

// A ribbon of light that moves with the voice.  Made at half size: the 2D engine doubles it.
void VoiceScreen::perform(float seconds) {
  constexpr int W = WIDTH / 2, H = 74, TOP = HEIGHT - 2 * H;
  const Model &m = this->stage.model;
  this->time_ += seconds;
  this->level_.to = m.voice == Model::Voice::OFF ? 0 : m.level;
  this->thinking_.to = m.voice == Model::Voice::THINKING, this->speaking_.to = m.voice == Model::Voice::SPEAKING;
  this->on_.to = m.voice != Model::Voice::OFF;
  for (auto *g : {&this->level_, &this->thinking_, &this->speaking_, &this->on_}) g->step(seconds, 0.002f);
  if (this->on_ <= 0.003f) return;
  struct Strand { Color listen, think, speak; float wave, speed, phase, size; };
  static const Strand STRANDS[] = {
      {MINT, VIOLET, SKY, 1.7f, 2.1f, 0.0f, 1.0f}, {SKY, ROSE, hex(0x7FD8FF), 2.6f, -1.6f, 1.9f, 0.8f},
      {hex(0x2E7BFF), hex(0x6A5BFF), VIOLET, 1.2f, 1.1f, 4.0f, 0.9f}, {hex(0xB8FFE4), hex(0xE4B8FF), WHITE, 3.4f, 2.9f, 2.7f, 0.5f}};
  static float lines[4][W];
  float quiet = 0.10f + 0.03f * std::sin(this->time_ * 1.8f), size = quiet + 0.9f * this->level_;
  float t = this->time_, think = this->thinking_;
  size = size * (1 - think) + 0.22f * think;
  float middle = 0.5f + 0.30f * think * std::sin(t * 2.3f), spread = 0.24f - 0.13f * think;
  for (int s = 0; s < 4; s++) {
    auto &strand = STRANDS[s];
    for (int x = 0; x < W; x++) {
      float at = float(x) / W, d = (at - middle) / spread, envelope = 1 / (1 + d * d * d * d);
      float wave = std::sin((at - 0.5f) * strand.wave * 9 + t * strand.speed * (1 + 1.6f * think) + strand.phase);
      lines[s][x] = H * 0.52f + wave * envelope * H * 0.44f * strand.size * size;
    }
  }
  uint16_t *tile = tile_memory();
  for (int left = 0; left < W; left += W / 2) {
    Patch part{left, 0, left + W / 2, H};
    for (int y = 0; y < H; y++) {
      const uint16_t *a = this->backdrop.data() + (TOP + 2 * y) * WIDTH + 2 * left, *b = a + WIDTH;
      const uint8_t *noise = noise_row(y);
      for (int x = 0; x < W / 2; x++, a += 2, b += 2) {  // the four pixels' average, dithered anew
        int red = (a[0] >> 11) + (a[1] >> 11) + (b[0] >> 11) + (b[1] >> 11), n = noise[x & 7];
        int green = (a[0] >> 5 & 63) + (a[1] >> 5 & 63) + (b[0] >> 5 & 63) + (b[1] >> 5 & 63);
        int blue = (a[0] & 31) + (a[1] & 31) + (b[0] & 31) + (b[1] & 31);
        tile[y * (W / 2) + x] = (red * 16 + n) >> 6 << 11 | (green * 16 + n) >> 6 << 5 | (blue * 16 + n) >> 6;
      }
    }
    Painter p(tile, part);
    for (int s = 0; s < 4; s++) {
      auto &strand = STRANDS[s];
      Color c = mix(mix(strand.listen, strand.think, think), strand.speak, this->speaking_);
      Painter::Beam beam;
      beam.strength = this->on_ * (0.75f + 0.5f * this->level_) * (0.6f + 0.4f * strand.size), beam.fade_from = 1;
      p.beam(0, lines[s], W, c, beam);
    }
    put_tile_doubled(tile, part, 0, TOP);
  }
}
std::unique_ptr<Screen> make_voice(Stage &stage) { return std::make_unique<VoiceScreen>(stage); }

}  // namespace ovi_screens
