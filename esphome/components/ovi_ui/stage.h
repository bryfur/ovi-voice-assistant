#pragma once

#include "model.h"
#include "paint.h"

#include <memory>

namespace ovi_screens {

static constexpr int TILE = 32 * HEIGHT;  // pixels painted at a time

// ---------------------------------------------------------------------------
// What the platform does: on the panel, the ESP32-P4's 2D engine
// ---------------------------------------------------------------------------

enum class Page { PANEL, NEXT };  // what is seen, and a hidden page to fade to
void put_tile(const uint16_t *tile, const Patch &area, Page page);
void put_tile_doubled(const uint16_t *tile, const Patch &area, int left, int top);  // twice as large, to the panel
void keep_panel();                 // remembers what is seen, to fade from
void fade_panel(float part);       // 0 what was kept, 1 the next page
uint16_t *tile_memory();
void send(const std::string &json);                   // to the server
void change_setting(const std::string &key, int value);  // to the device; "screen": 1 lights it, 0 turns it off once it is quiet

// ---------------------------------------------------------------------------
// Things on a screen
// ---------------------------------------------------------------------------

struct Touch {
  enum Kind { DOWN, MOVE, UP } kind;
  int x, y;
};

class Item {
 public:
  virtual ~Item() = default;
  /// Where it is relative to its position, all of its light included.
  virtual Patch box() const = 0;
  virtual void paint(Painter &p, float x, float y, float alpha) = 0;
  /// Moves on; true if it looks different now.
  virtual bool step(float) { return false; }
  /// The part, relative to its position, that the last step changed.
  virtual Patch stepped() const { return this->box(); }
  /// Dragging a finger over it; false lets the screen have it.
  virtual bool drag(const Touch &, float, float) { return false; }

  void place(float x, float y) { this->x.jump(x), this->y.jump(y), this->stale = true; }
  void show(bool on = true) { this->alpha.to = on; }
  /// Comes in from `from` pixels below after `wait` seconds.
  void rise(float wait = 0, float from = 22) { this->alpha.jump(0), this->alpha.to = 1, this->y.now = this->y.to + from, this->wait = wait; }

  Glide x, y, alpha{1, 11};
  float wait{0};
  bool stale{true}, scrolls{false};
  Patch drawn;
  std::function<void()> tap;
  Glide press{0, 18};
};

class Text : public Item {
 public:
  Text(Face face, Color color, int width = 0, int most = 1, float anchor = 0) : face(face), color(color), width(width), most(most), anchor(anchor) {}
  void set(const std::string &text);
  void tint(Color c) { if (!(c == this->color)) this->color = c, this->stale = true; }
  int height() const { return this->lines.size() * this->pitch(); }
  int pitch() const { return font(this->face).height * this->tight; }
  Patch box() const override;
  void paint(Painter &p, float x, float y, float alpha) override;

  Face face;
  Color color;
  int width, most;  // 0: as wide as it is
  float anchor, tight{0.86f};
  std::string text;
  std::vector<std::string> lines;
  std::vector<int> widths;
};

/// Words as they are said: each fades in, soft until it is sure.  The oldest lines make way.
class Speech : public Item {
 public:
  Speech(Face face, int width, int most) : face(face), width(width), most(most) {}
  void set(const std::string &sure, const std::string &guess);
  Patch box() const override;
  void paint(Painter &p, float x, float y, float alpha) override;
  bool step(float seconds) override;
  Patch stepped() const override { return this->moved_; }
  Face face;
  int width, most;

 protected:
  struct Word {
    std::string text;
    int x, line, width;
    Glide seen{0, 12}, sure{0, 7};
  };
  int pitch_() const { return font(this->face).height * 0.86f; }
  std::vector<Word> words_;
  std::string sure_, guess_;
  Glide first_{0, 9};  // the line at the top
  Patch moved_;
};

class Icon : public Item {
 public:
  Icon(Face size, uint32_t code, Color color) : size(size), code(code), color(color) {}
  void set(uint32_t code, Color c) { if (code != this->code || !(c == this->color)) this->code = code, this->color = c, this->stale = true; }
  Patch box() const override;
  void paint(Painter &p, float x, float y, float alpha) override;
  Face size;
  uint32_t code;
  Color color;
  float back{0};  // a round plate behind it, its radius
  Color plate{255, 255, 255};
  float plate_alpha{0.08f};
};

/// A plate of glass: something to press, or to put things on.
class Plate : public Item {
 public:
  Plate(int width, int height, float radius = 26) : width(width), height(height), radius(radius) {}
  Patch box() const override { return {0, 0, this->width, this->height}; }
  void paint(Painter &p, float x, float y, float alpha) override;
  int width, height;
  float radius;
  Color color{255, 255, 255};
  float strength{0.07f};
  bool rim{true};
};

/// A plate with an icon and words.
class Button : public Plate {
 public:
  Button(uint32_t code, const std::string &label, Color color = look::WHITE, int height = 64);
  void set(uint32_t code, const std::string &label, Color color);
  void paint(Painter &p, float x, float y, float alpha) override;
  uint32_t code;
  std::string label;
  Color ink;
  Face face{Face::BODY};
};

/// Digits that roll to their next value, fading at the edges like a drum behind glass.
class Rolling : public Item {
 public:
  Rolling(Face face, Color color = look::WHITE) : face(face), color(color) {}
  void set(const std::string &text, bool up = true, Color tint = look::WHITE);
  float end() const { return this->end_; }
  Patch box() const override;
  void paint(Painter &p, float x, float y, float alpha) override;
  bool step(float seconds) override;
  Face face;
  Color color;

 protected:
  struct Cell {
    uint32_t now{0}, before{0};
    bool up{true};
    float roll{1}, x{0}, goal{0}, heat{0};
    Color tint;
  };
  std::vector<Cell> cells_;
  std::string text_;
  float end_{0};
};

class Ring : public Item {
 public:
  Ring(float radius, float width, Color color) : radius(radius), width(width), color(color) {}
  Patch box() const override { int r = this->radius + this->width + 16; return {-r, -r, r, r}; }
  void paint(Painter &p, float x, float y, float alpha) override;
  bool step(float seconds) override { this->was_ = this->part; return this->part.step(seconds, 0.0005f); }
  Patch stepped() const override;
  float radius, width;
  Color color;
  Glide part{0, 6};

 protected:
  float was_{0};
};

class Picture : public Item {
 public:
  Patch box() const override { return {0, 0, this->image ? this->image->width : 0, this->image ? this->image->height : 0}; }
  void paint(Painter &p, float x, float y, float alpha) override { if (this->image) p.image(*this->image, std::lround(x), std::lround(y), this->radius, alpha); }
  std::shared_ptr<Image> image;
  float radius{28};
};

/// A line of light through values.
class Curve : public Item {
 public:
  Curve(int width, int height) : width(width), height(height) {}
  /// Draws itself from the left when `sweep`.
  void set(const std::vector<float> &values, bool sweep = true, float low = NAN, float high = NAN);
  float y_at(float part) const;
  Patch box() const override { return {-40, -40, this->width + 40, this->height + 40}; }
  void paint(Painter &p, float x, float y, float alpha) override;
  bool step(float seconds) override { this->was_ = this->shown; return this->shown.step(seconds, 0.002f); }
  Patch stepped() const override { return Patch{int(this->was_ * this->width) - 40, -40, int(this->shown * this->width) + 40, this->height + 72}.cut(this->box()); }
  int width, height;
  Color color{look::SKY}, color_end{look::SKY};
  bool fill{true}, dot{false}, lit{true};
  float fade{0.35f};
  Glide shown{1, 5};

 protected:
  Bulk<float> y_;
  float was_{0};
};

// ---------------------------------------------------------------------------
// Screens
// ---------------------------------------------------------------------------

/// Two soft lights in the dark behind a screen.
struct Ambience {
  Color one{look::VIOLET}, two{look::SKY};
  float x1{0.2f}, y1{1.1f}, x2{0.9f}, y2{-0.1f}, size{0.7f}, strength{0.5f};
  bool stars{false};
  bool operator==(const Ambience &) const = default;
};

class Stage;
class Text;

class Screen {
 public:
  explicit Screen(Stage &stage) : stage(stage) {}
  virtual ~Screen() = default;
  virtual void enter() {}
  virtual void leave() {}
  /// The model has changed.
  virtual void update() {}
  virtual void step(float) {}
  virtual bool touch(const Touch &) { return false; }
  virtual void under(Painter &) {}  // painted before the items
  /// Painted by itself, straight to the panel, after the rest.
  virtual void perform(float) {}
  /// The backdrop has been made; a screen may paint more on it.
  virtual void dress() {}

  template<typename T, typename... A> T *add(A &&...a) {
    this->items.push_back(std::make_unique<T>(std::forward<A>(a)...));
    return static_cast<T *>(this->items.back().get());
  }
  void ambience(const Ambience &a) { if (!(a == this->ambience_)) this->ambience_ = a, this->backdrop_ready = false, this->rows_made = 0; }
  const Ambience &ambience() const { return this->ambience_; }
  /// The way back, and where we are.
  void header(const std::string &title);

  Stage &stage;
  std::vector<std::unique_ptr<Item>> items;
  Patch view{0, 0, WIDTH, HEIGHT};  // where scrolling items are seen
  Glide scroll{0, 16};
  float length{0};                  // of what scrolls
  Bulk<uint16_t> backdrop;
  bool backdrop_ready{false};
  Bulk<uint16_t> making;  // the next backdrop, a few rows a frame
  int rows_made{0};

 protected:
  Ambience ambience_;
};

class Stage {
 public:
  explicit Stage(Model &model);
  ~Stage();
  void frame(float seconds);
  /// Fades to a screen; `back` returns to the one before it.
  void go(const std::string &name);
  void back();
  void dirty(const Patch &patch);
  void repaint() { this->dirty(SCREEN); }
  void paint_layer(const Bulk<uint16_t> &from, Bulk<uint16_t> &to, Patch patch, const std::function<void(Painter &)> &paint);
  void touch(const Touch &touch);
  /// What the server says.
  void hear(const std::string &json);
  void model_changed();
  Screen *screen() { return this->screen_; }
  const std::string &name() const { return this->name_; }
  Screen *find(const std::string &name);
  void add(const std::string &name, std::unique_ptr<Screen> screen) { this->screens_.push_back({name, std::move(screen)}); }

  /// Something touched is being worked on by the server: shows it until news come.
  void wait() { this->waiting_ = 20; }
  bool waiting() const { return this->waiting_ > 0; }

  Model &model;
  float idle{0};  // seconds since anything was touched or said

 protected:
  void collect_(Screen &screen, float seconds);
  void paint_(Screen &screen, std::vector<Patch> &patches, Page page);
  /// Works on a screen's backdrop; true once it is new.
  bool backdrop_(Screen &screen, int rows);
  void tick_(float seconds);

  std::vector<std::pair<std::string, std::unique_ptr<Screen>>> screens_;
  Screen *screen_{nullptr};
  std::string name_, before_, wanted_;
  float fade_{1};
  std::vector<Patch> dirty_;
  Item *pressed_{nullptr};
  float waiting_{0};
  void answered_();
  int down_x_{0}, down_y_{0}, last_y_{0};
  enum { NONE, PRESS, SCROLL, SWIPE, ITEM, GONE } gesture_{NONE};
  float fling_{0};
  Glide aura_{0, 6};  // light along the bottom edge while Ovi talks over another screen
  float aura_time_{0};
  struct Aura { float x, size; Color color; } auras_[3];
  void aura_step_(float seconds);
};

/// The order in which a swipe goes through them.
extern const char *const PAGES[];
std::unique_ptr<Screen> make_home(Stage &stage), make_voice(Stage &stage), make_music(Stage &stage), make_timers(Stage &stage), make_alarms(Stage &stage),
    make_weather(Stage &stage), make_stocks(Stage &stage), make_settings(Stage &stage), make_canvas(Stage &stage);

}  // namespace ovi_screens
