#include "icons.h"
#include "stage.h"

#include <ArduinoJson.h>
#include <cstring>

namespace ovi_screens {

using namespace look;

struct BulkJson : ArduinoJson::Allocator {
  void *allocate(size_t size) override { return this->reallocate(nullptr, size); }
  void deallocate(void *p) override { if (p != nullptr) bulk_free(static_cast<size_t *>(p) - 2); }
  void *reallocate(void *p, size_t size) override {
    auto *fresh = static_cast<size_t *>(bulk_alloc(size + 2 * sizeof(size_t)));
    if (fresh == nullptr) return nullptr;
    fresh[0] = size;
    if (p != nullptr) {
      auto *old = static_cast<size_t *>(p) - 2;
      memcpy(fresh + 2, p, std::min(old[0], size));
      bulk_free(old);
    }
    return fresh + 2;
  }
};
static BulkJson bulk_json;
ArduinoJson::Allocator *json_memory() { return &bulk_json; }

static Color named_color(const char *name, Color otherwise) {
  struct { const char *name; Color color; } all[] = {{"white", WHITE}, {"soft", SOFT}, {"gray", DIM}, {"grey", DIM}, {"dim", DIM}, {"mint", MINT}, {"green", MINT},
      {"sky", SKY}, {"blue", SKY}, {"violet", VIOLET}, {"purple", VIOLET}, {"coral", CORAL}, {"red", CORAL}, {"amber", AMBER}, {"orange", AMBER}, {"yellow", hex(0xFFD23C)}, {"rose", ROSE}, {"pink", ROSE}};
  if (name == nullptr || *name == '\0') return otherwise;
  for (auto &c : all) if (strcmp(c.name, name) == 0) return c.color;
  if (*name == '#' && strlen(name) == 7) return hex(strtoul(name + 1, nullptr, 16));
  return otherwise;
}
static uint32_t named_icon(const char *name) {
  using namespace icon;
  struct { const char *name; uint32_t code; } all[] = {{"sun", SUN}, {"moon", MOON}, {"cloud", CLOUD}, {"rain", RAIN}, {"snow", SNOW}, {"storm", STORM}, {"music", MUSIC},
      {"timer", TIMER}, {"clock", TIMER}, {"check", CHECK}, {"close", CLOSE}, {"plus", PLUS}, {"play", PLAY}, {"pause", PAUSE}, {"next", NEXT}, {"stop", STOP}, {"star", STAR},
      {"heart", HEART}, {"bell", BELL}, {"calendar", CALENDAR}, {"list", LIST}, {"fire", FIRE}, {"leaf", LEAF}, {"car", CAR}, {"plane", PLANE}, {"food", FOOD}, {"coffee", COFFEE},
      {"book", BOOK}, {"gift", GIFT}, {"bolt", BOLT}, {"up", UP}, {"down", DOWN}, {"pin", PIN}, {"phone", PHONE}, {"sparkle", SPARKLE}, {"warning", WARNING}, {"bulb", BULB},
      {"home", HOME}, {"info", INFO}, {"bird", BIRD}, {"cat", CAT}, {"dog", DOG}, {"fish", FISH}, {"rabbit", RABBIT}, {"butterfly", BUTTERFLY}, {"tree", TREE}, {"flower", FLOWER},
      {"mountains", MOUNTAINS}, {"boat", BOAT}, {"rocket", ROCKET}, {"castle", CASTLE}, {"crown", CROWN}, {"bed", BED}, {"ghost", GHOST}, {"horse", HORSE}, {"drop", DROP}, {"wind", WIND}, {"trophy", TROPHY}, {"chart", CHART}, {"gear", GEAR}, {"mic", MIC}, {"lock", LOCK}, {"wifi", WIFI}, {"speaker", SPEAKER}};
  if (name != nullptr) for (auto &i : all) if (strcmp(i.name, name) == 0) return i.code;
  return 0;
}

/// Bars that grow from their foot.
class Bars : public Item {
 public:
  Bars(int width, int height) : width(width), height(height) {}
  Patch box() const override { return {-2, -4, this->width + 2, this->height + 2}; }
  void paint(Painter &p, float x, float y, float alpha) override {
    int n = this->values.size(), l = std::lround(x), foot = std::lround(y) + this->height;
    float slot = float(this->width) / std::max(1, n), wide = std::min(slot * 0.62f, 64.0f);
    for (int i = 0; i < n; i++) {
      float grown = std::clamp(this->shown * (1 + 0.08f * n) - 0.08f * i, 0.0f, 1.0f), h = std::max(3.0f, this->values[i] * this->height * grown);
      int left = l + slot * (i + 0.5f) - wide / 2;
      p.box({left, int(foot - h), int(left + wide), foot}, std::min(10.0f, wide / 2), this->color, alpha * (i == this->best ? 1 : 0.62f), 0.35f);
    }
  }
  bool step(float seconds) override { return this->shown.step(seconds, 0.003f); }
  int width, height, best{-1};
  std::vector<float> values;  // 0 to 1
  Color color;
  Glide shown{0, 5};
};

/// The model's own screen.  A tree of parts, laid out in columns and rows.
class Canvas : public Screen {
 public:
  explicit Canvas(Stage &stage) : Screen(stage) { this->view = {0, 84, WIDTH, HEIGHT}; }
  void enter() override { this->version_ = -1; }
  void update() override {
    if (this->version_ == this->stage.model.canvas_version) return;
    bool again = this->version_ >= 0;
    this->version_ = this->stage.model.canvas_version;
    this->build_(again);
  }
  void step(float seconds) override {
    if (this->pending_ > 0) this->pending_ -= seconds;
  }

 protected:
  struct Node {
    JsonObjectConst spec;
    std::string type;
    std::vector<Node> kids;
    int width{0}, height{0};
    Item *item{nullptr};
  };

  static Face face_of(const char *size, Face otherwise) {
    if (size == nullptr) return otherwise;
    struct { const char *name; Face face; } all[] = {{"huge", Face::HUGE_}, {"title", Face::TITLE}, {"head", Face::HEAD}, {"body", Face::BODY}, {"small", Face::TEXT}};
    for (auto &f : all) if (strcmp(f.name, size) == 0) return f.face;
    return otherwise;
  }
  static bool natural(const std::string &type) { return type == "icon" || type == "button" || type == "ring" || type == "image" || type == "number"; }

  Node read_(JsonVariantConst v, int depth = 0) {
    Node n;
    n.spec = v.as<JsonObjectConst>();
    n.type = v.is<const char *>() ? "" : n.spec["type"] | "";
    if (n.type.empty() && !n.spec["items"].isNull()) n.type = "column";
    if (n.type.empty()) n.type = "text";
    if (depth < 5 && n.type != "list") for (JsonVariantConst kid : n.spec["items"].as<JsonArrayConst>()) if (kid.is<JsonObjectConst>()) n.kids.push_back(this->read_(kid, depth + 1));
    return n;
  }

  std::string text_(const Node &n, const char *key = "text") {
    JsonVariantConst v = n.spec[key];
    return v.is<const char *>() ? std::string(v.as<const char *>()) : v.isNull() ? "" : v.as<std::string>();
  }

  static float pitch_(Face f) { return font(f).height * 0.86f; }
  static int lines_(Face f, const char *text, int width, int most) { return *text ? std::min<int>(most, font(f).wrap(text, width, most).size()) : 0; }

  // A row of a list: its words wrap beside its icon or number
  struct Row { const char *text, *detail, *right, *mark; uint32_t code; int left, room, lines, more, height; };
  Row row_of_(JsonObjectConst v, bool bare, int width) {
    Row r{v["text"] | "", v["detail"] | "", v["right"] | "", v["mark"] | "", named_icon(v["icon"] | ""), bare ? 0 : 24, 0, 0, 0, 0};
    if (r.code != 0) r.left = 78; else if (*r.mark) r.left += 40;
    r.room = width - r.left - (bare ? 0 : 24) - (*r.right ? font(Face::BODY).width(r.right) + 16 : 0);
    r.lines = std::max(1, lines_(Face::BODY, r.text, r.room, 5)), r.more = lines_(Face::TEXT, r.detail, r.room, 4);
    r.height = r.lines * pitch_(Face::BODY) + r.more * pitch_(Face::TEXT) + (r.more ? 4 : 0) + (bare ? 12 : 26);
    r.height = std::max(r.height, bare ? 44 : 60);
    return r;
  }
  int columns_(JsonArrayConst rows) { size_t n = 1; for (JsonArrayConst row : rows) n = std::max(n, row.size()); return n; }
  int cell_height_(JsonArrayConst row, int wide) {
    int lines = 1;
    for (JsonVariantConst cell : row) lines = std::max(lines, lines_(Face::BODY, cell.as<std::string>().c_str(), wide, 4));
    return lines * pitch_(Face::BODY) + 16;
  }
  static constexpr int WHEN = 150;  // where a timeline's line is

  // How tall it is when `width` wide
  void measure_(Node &n, int width) {
    n.width = width;
    const std::string &t = n.type;
    if (t == "row") {
      int gap = n.spec["gap"] | 20, room = width - gap * std::max<int>(0, n.kids.size() - 1);
      float flexible = 0;
      auto grow = [](const Node &k) { return std::clamp(k.spec["grow"] | 1.0f, 0.2f, 5.0f); };
      for (auto &k : n.kids) if (natural(k.type)) this->measure_(k, width), room -= k.width; else flexible += grow(k);
      for (auto &k : n.kids) if (!natural(k.type)) this->measure_(k, std::max<int>(60, room * grow(k) / flexible));
      n.height = 0;
      for (auto &k : n.kids) n.height = std::max(n.height, k.height);
      if (flexible > 0) return;
      n.width = gap * std::max<int>(0, n.kids.size() - 1);
      for (auto &k : n.kids) n.width += k.width;
    } else if (t == "column" || t == "card") {
      int pad = t == "card" ? 24 : 0, gap = n.spec["gap"] | 14;
      n.height = 2 * pad;
      for (size_t i = 0; i < n.kids.size(); i++) this->measure_(n.kids[i], width - 2 * pad), n.height += n.kids[i].height + (i ? gap : 0);
    } else if (t == "text") {
      Face f = face_of(n.spec["size"] | (const char *) nullptr, Face::BODY);
      n.height = font(f).wrap(this->text_(n), width).size() * font(f).height * 0.86f + 6;
    } else if (t == "number") {
      std::string label = this->text_(n, "label"), value = this->text_(n, "value");
      n.width = std::min(width, std::max({font(Face::CENTS).width(value) + 8 + font(Face::HEAD).width(this->text_(n, "unit")), font(Face::TEXT).width(label), 60}));
      n.height = 72 + (label.empty() ? 0 : 32);
    } else if (t == "icon") {
      const char *size = n.spec["size"] | "";
      bool big = strcmp(size, "huge") == 0, giant = strcmp(size, "giant") == 0;
      n.width = giant ? 280 : big ? 140 : 80, n.height = giant ? 280 : big ? 140 : 76;
    } else if (t == "button") {
      Button b(named_icon(n.spec["icon"] | ""), this->text_(n));
      n.width = b.width, n.height = b.height;
    } else if (t == "ring") {
      n.width = 176, n.height = 176 + (this->text_(n, "label").empty() ? 0 : 34);
    } else if (t == "image") {
      auto image = this->stage.model.image(n.spec["id"] | -1);
      n.width = image ? image->width : n.spec["w"] | 200, n.height = image ? image->height : n.spec["h"] | 200;
    } else if (t == "list") {
      n.height = 0;
      bool bare = n.spec["bare"] | false;
      for (JsonObjectConst v : n.spec["items"].as<JsonArrayConst>()) n.height += this->row_of_(v, bare, width).height + (bare ? 0 : 8);
      n.height = std::max(0, n.height - (bare ? 0 : 8));
    } else if (t == "timeline") {
      n.height = 0;
      for (JsonObjectConst v : n.spec["items"].as<JsonArrayConst>()) n.height += this->row_of_(v, true, width - WHEN - 36).height + 18;
    } else if (t == "table") {
      JsonArrayConst rows = n.spec["rows"];
      int wide = width / this->columns_(rows) - 14;
      n.height = 0;
      for (JsonArrayConst row : rows) n.height += this->cell_height_(row, wide);
    } else if (t == "chart") {
      n.height = (n.spec["height"] | 150) + (n.spec["labels"].isNull() ? 20 : 52);
    } else if (t == "balls") {
      n.height = 460;
    } else if (t == "bars") {
      n.height = 54 * n.spec["items"].as<JsonArrayConst>().size();
    } else if (t == "progress") {
      n.height = 26 + (this->text_(n, "label").empty() ? 0 : 36);
    } else {
      n.height = t == "divider" ? 9 : t == "space" ? (n.spec["size"] | 20) : 0;
    }
  }

  template<typename T> T *put_(T *item, float x, float y) {
    item->place(x, y);
    item->scrolls = true;
    item->rise(this->calm_ ? 0 : 0.028f * this->count_++, 18);
    if (this->calm_) item->alpha.jump(1), item->y.jump(y);
    return item;
  }
  Text *words_(Face f, Color c, const std::string &text, float x, float y, int width = 0, int most = 1, float anchor = 0) {
    auto *t = this->put_(this->add<Text>(f, c, width, most, anchor), x, y);
    t->set(text);
    return t;
  }
  std::function<void()> tap_(const std::string &id, const std::string &text) {
    return [this, id, text]() {
      if (this->pending_ > 0 || this->stage.waiting()) return;
      this->pending_ = 0.6f;
      this->stage.wait();
      JsonDocument d(json_memory());
      d["t"] = "tap", d["id"] = id, d["text"] = text;
      std::string out;
      serializeJson(d, out);
      send(out);
    };
  }

  void place_(Node &n, float x, float y) {
    const std::string &t = n.type;
    Color color = named_color(n.spec["color"] | "", t == "text" ? WHITE : this->accent_);
    std::string tap = this->text_(n, "tap");
    if (t == "row") {
      float at = x;
      int gap = n.spec["gap"] | 20;
      for (auto &k : n.kids) if (k.type == "card") k.height = n.height;  // plates beside each other are as tall
      for (auto &k : n.kids) this->place_(k, at, y + (natural(k.type) || k.type == "text" || k.type == "column" ? (n.height - k.height) / 2.0f : 0)), at += k.width + gap;
    } else if (t == "column" || t == "card") {
      int pad = t == "card" ? 24 : 0, gap = n.spec["gap"] | 14;
      if (t == "card") {
        auto *plate = this->put_(this->add<Plate>(n.width, n.height), x, y);
        if (!n.spec["color"].isNull()) plate->color = color, plate->strength = 0.14f;
        if (!tap.empty()) plate->tap = this->tap_(tap, this->text_(n, "title"));
      }
      float at = y + pad;
      for (auto &k : n.kids) {
        float middle = natural(k.type) && strcmp(n.spec["align"] | "", "center") == 0 ? (n.width - 2 * pad - k.width) / 2.0f : 0;
        this->place_(k, x + pad + middle, at), at += k.height + gap;
      }
    } else if (t == "text") {
      const char *align = n.spec["align"] | "left";
      float anchor = strcmp(align, "center") == 0 ? 0.5f : strcmp(align, "right") == 0 ? 1 : 0;
      this->words_(face_of(n.spec["size"] | (const char *) nullptr, Face::BODY), color, this->text_(n), x + anchor * n.width, y, n.width, 99, anchor);
    } else if (t == "number") {
      auto *r = this->put_(this->add<Rolling>(Face::CENTS, color), x, y + 6);
      std::string value = this->text_(n, "value");
      bool digits = true;
      for (const char *c = value.c_str(); *c;) digits &= font(Face::CENTS).find(next_letter(c)) != nullptr;
      if (digits) r->set(value); else this->words_(Face::HUGE_, color, value, x, y - 6);
      std::string unit = this->text_(n, "unit"), label = this->text_(n, "label");
      if (!unit.empty()) this->words_(Face::HEAD, SOFT, unit, x + (digits ? r->end() : font(Face::HUGE_).width(value)) + 8, y + 22);
      if (!label.empty()) this->words_(Face::TEXT, DIM, label, x, y + 72);
    } else if (t == "icon") {
      const char *size = n.spec["size"] | "";
      bool big = strcmp(size, "huge") == 0, giant = strcmp(size, "giant") == 0;
      uint32_t code = named_icon(n.spec["name"] | n.spec["icon"] | "");
      if (code == 0) code = icon::SPARKLE;
      if (giant && font(Face::PICTURE).find(code) == nullptr) giant = false, big = true;
      auto *i = this->put_(this->add<Icon>(giant ? Face::PICTURE : big ? Face::ICON_HUGE : Face::ICON_BIG, code, color), x + n.width / 2.0f, y + n.height / 2.0f);
      if (giant) i->back = 138, i->plate = color, i->plate_alpha = 0.10f;
      if (!tap.empty()) i->tap = this->tap_(tap, this->text_(n, "name"));
    } else if (t == "button") {
      auto *b = this->put_(this->add<Button>(named_icon(n.spec["icon"] | ""), this->text_(n), WHITE), x, y);
      b->color = color, b->strength = 0.24f;
      b->tap = this->tap_(tap.empty() ? this->text_(n) : tap, this->text_(n));
    } else if (t == "ring") {
      auto *r = this->put_(this->add<Ring>(76, 8, color), x + 88, y + 88);
      float value = n.spec["value"] | 0.0f;
      r->part.to = value > 1 ? value / 100 : value;
      this->words_(Face::HEAD, WHITE, this->text_(n), x + 88, y + 88 - font(Face::HEAD).height / 2.0f, 0, 1, 0.5f);
      this->words_(Face::TEXT, SOFT, this->text_(n, "label"), x + 88, y + 178, 0, 1, 0.5f);
    } else if (t == "image") {
      auto *p = this->put_(this->add<Picture>(), x, y);
      p->image = this->stage.model.image(n.spec["id"] | -1);
    } else if (t == "list") {
      float at = y;
      for (JsonObjectConst v : n.spec["items"].as<JsonArrayConst>()) {
        const char *id = v["tap"] | "";
        bool bare = n.spec["bare"] | false;
        Row r = this->row_of_(v, bare, n.width);
        auto *plate = this->put_(this->add<Plate>(n.width, r.height, 20), x, at);
        if (bare) plate->strength = 0, plate->rim = false;
        if (*id) plate->tap = this->tap_(id, r.text);
        float tall = r.lines * pitch_(Face::BODY) + (r.more ? 4 + r.more * pitch_(Face::TEXT) : 0), top = at + (r.height - tall) / 2 - 2;
        if (*r.mark) this->words_(Face::STRONG, this->accent_, r.mark, x + r.left - 28, top, 0, 1, 0.5f);
        if (r.code != 0) this->put_(this->add<Icon>(Face::ICON, r.code, named_color(v["color"] | "", this->accent_)), x + 40, at + r.height / 2.0f);
        this->words_(Face::BODY, WHITE, r.text, x + r.left, top, r.room, 5);
        if (r.more) this->words_(Face::TEXT, DIM, r.detail, x + r.left, top + r.lines * pitch_(Face::BODY) + 4, r.room, 4);
        if (*r.right) this->words_(Face::BODY, SOFT, r.right, x + n.width - (bare ? 0 : 24), at + r.height / 2.0f - 19, 0, 1, 1);
        at += r.height + (bare ? 0 : 8);
      }
    } else if (t == "timeline") {
      float at = y;
      JsonArrayConst items = n.spec["items"];
      size_t i = 0;
      for (JsonObjectConst v : items) {
        Row r = this->row_of_(v, true, n.width - WHEN - 36);
        float middle = at + 6 + pitch_(Face::BODY) / 2;
        if (++i < items.size()) {
          auto *line = this->put_(this->add<Plate>(2, r.height + 18 - 14, 0), x + WHEN - 1, middle + 9);
          line->rim = false, line->strength = 0.35f, line->color = color;
        }
        auto *dot = this->put_(this->add<Plate>(12, 12, 6), x + WHEN - 6, middle - 6);
        dot->rim = false, dot->strength = 1, dot->color = color;
        this->words_(Face::STRONG, color, v["when"] | "", x + WHEN - 26, at + 4, WHEN - 26, 1, 1);
        this->words_(Face::BODY, WHITE, r.text, x + WHEN + 30 + r.left, at + 4, r.room, 5);
        if (r.code != 0) this->put_(this->add<Icon>(Face::ICON, r.code, color), x + WHEN + 30 + 32, at + r.height / 2.0f);
        if (r.more) this->words_(Face::TEXT, SOFT, r.detail, x + WHEN + 30 + r.left, at + 8 + r.lines * pitch_(Face::BODY), r.room, 4);
        at += r.height + 18;
      }
    } else if (t == "table") {
      JsonArrayConst rows = n.spec["rows"];
      int columns = this->columns_(rows), wide = n.width / columns;
      bool header = n.spec["header"] | true;
      float at = y;
      size_t r = 0;
      for (JsonArrayConst row : rows) {
        int c = 0;
        for (JsonVariantConst cell : row) {
          bool last = c + 1 == columns && columns == 2;
          this->words_(Face::BODY, header && r == 0 ? color : c == 0 ? DIM : WHITE, cell.as<std::string>(), x + (last ? n.width : c * wide), at + 6, wide - 14, 4, last);
          c++;
        }
        if (r++ > 0) { auto *line = this->put_(this->add<Plate>(n.width, 1, 0), x, at - 2); line->rim = false, line->strength = 0.12f; }
        at += this->cell_height_(row, wide - 14);
      }
    } else if (t == "chart") {
      int high = n.spec["height"] | 150;
      std::vector<float> values;
      for (JsonVariantConst v : n.spec["values"].as<JsonArrayConst>()) if (values.size() < 200) values.push_back(v.as<float>());
      bool bars = strcmp(n.spec["kind"] | "line", "bar") == 0;
      if (values.empty()) return;
      if (bars) {
        auto *b = this->put_(this->add<Bars>(n.width, high), x, y + 6);
        float most = std::max(1e-6f, *std::max_element(values.begin(), values.end()));
        b->best = std::max_element(values.begin(), values.end()) - values.begin();
        for (float v : values) b->values.push_back(std::max(0.0f, v / most));
        b->color = color, b->shown.to = 1;
      } else {
        auto *c = this->put_(this->add<Curve>(n.width - 20, high - 30), x + 10, y + 20);
        c->set(values), c->color = mix(color, VIOLET, 0.35f), c->color_end = color, c->dot = true;
      }
      JsonArrayConst labels = n.spec["labels"];
      int count = labels.size(), i = 0;
      for (JsonVariantConst l : labels) {
        float at = bars ? (i + 0.5f) / count : count > 1 ? float(i) / (count - 1) : 0.5f;
        this->words_(Face::TEXT, DIM, l.as<std::string>(), x + (bars ? at * n.width : 10 + at * (n.width - 20)), y + high + 18, 0, 1, bars ? 0.5f : at), i++;
      }
    } else if (t == "progress") {
      std::string label = this->text_(n, "label");
      float value = n.spec["value"] | 0.0f, top = y;
      if (!label.empty()) this->words_(Face::BODY, SOFT, label, x, y), top += 36;
      auto *under = this->put_(this->add<Plate>(n.width, 10, 5), x, top + 8);
      under->rim = false, under->strength = 0.12f;
      auto *bar = this->put_(this->add<Plate>(std::max<int>(10, n.width * std::clamp(value > 1 ? value / 100 : value, 0.0f, 1.0f)), 10, 5), x, top + 8);
      bar->rim = false, bar->strength = 1, bar->color = color;
    } else if (t == "balls") {
      this->balls_(n, x, y);
    } else if (t == "bars") {
      float at = y, most = 1e-9f;
      for (JsonObjectConst v : n.spec["items"].as<JsonArrayConst>()) most = std::max(most, v["value"] | 0.0f);
      for (JsonObjectConst v : n.spec["items"].as<JsonArrayConst>()) {
        const char *label = v["label"] | "";
        int room = n.width - 250 - 190, wide = std::max<int>(12, room * (v["value"] | 0.0f) / most);
        this->words_(Face::BODY, WHITE, v["text"] | "", x + 230, at + 8, 230, 1, 1);
        auto *bar = this->put_(this->add<Plate>(wide, 34, 17), x + 250, at + 8);
        bar->color = named_color(v["color"] | "", this->accent_), bar->strength = 0.85f, bar->rim = false;
        this->words_(Face::BODY, SOFT, label, x + 250 + wide + 16, at + 8);
        at += 54;
      }
    } else if (t == "divider") {
      auto *line = this->put_(this->add<Plate>(n.width, 1, 0), x, y + 4);
      line->rim = false, line->strength = 0.14f;
    }
  }

  // Balls side by side, true to scale; what is too small for its name still gets the room for it
  void balls_(const Node &n, float x, float y) {
    JsonArrayConst items = n.spec["items"];
    constexpr int GAP = 14, MOST = 330;
    auto need = [&](float scale) {
      float sum = -GAP;
      for (JsonObjectConst v : items) sum += GAP + std::max({float(v["value"] | 0.0f) * scale, float(font(Face::BODY).width(v["text"] | "")), float(font(Face::TEXT).width(v["label"] | ""))});
      return sum;
    };
    float most = 1e-9f, scale = 0;
    for (JsonObjectConst v : items) most = std::max(most, v["value"] | 0.0f);
    bool labels = need(0) <= n.width;  // else only the names, in small
    for (float low = 0, high = MOST / most; high - low > high * 0.002f;) (need(scale = (low + high) / 2) <= n.width ? low : high) = scale;
    if (!labels) scale = 0.6f * n.width / (most * items.size());
    float at = x + std::max(0.0f, (n.width - need(scale)) / 2), middle = y + MOST / 2.0f + 6;
    int i = 0;
    for (JsonObjectConst v : items) {
      const char *name = v["text"] | "", *label = v["label"] | "";
      float size = std::max(5.0f, float(v["value"] | 0.0f) * scale);
      float slot = labels ? std::max({size, float(font(Face::BODY).width(name)), float(font(Face::TEXT).width(label))}) : (n.width + GAP) / float(items.size()) - GAP;
      auto *ball = this->put_(this->add<Plate>(size, size, size / 2), at + slot / 2 - size / 2, middle - size / 2);
      ball->color = named_color(v["color"] | "", this->accent_), ball->strength = 0.9f, ball->rim = size > 30;
      float low = labels ? 0 : i % 2 * 34;
      this->words_(labels ? Face::BODY : Face::TEXT, WHITE, name, at + slot / 2, y + MOST + 24 + low, 0, 1, 0.5f);
      if (labels) this->words_(Face::TEXT, DIM, label, at + slot / 2, y + MOST + 62, 0, 1, 0.5f);
      at += slot + GAP, i++;
    }
  }

  void build_(bool again) {
    JsonDocument d(json_memory());
    this->items.clear();
    this->stage.repaint();
    if (deserializeJson(d, this->stage.model.canvas) != DeserializationError::Ok) return;
    this->count_ = 0, this->calm_ = again && (d["calm"] | false);
    this->accent_ = named_color(d["accent"] | "", SKY);
    Ambience a;
    a.one = this->accent_, a.two = mix(this->accent_, VIOLET, 0.6f), a.x1 = 0.05f, a.y1 = 1.15f, a.x2 = 1.0f, a.y2 = -0.2f, a.strength = 0.6f;
    this->ambience(a);
    this->header(d["title"] | "");
    this->items.front()->tap = [this]() { send("{\"t\":\"closed\"}"), this->stage.back(); };
    Node root;
    root.type = "column";
    JsonVariantConst body = d["body"];
    if (body.is<JsonArrayConst>()) { for (JsonVariantConst v : body.as<JsonArrayConst>()) if (v.is<JsonObjectConst>()) root.kids.push_back(this->read_(v)); }
    else if (body.is<JsonObjectConst>()) root.kids.push_back(this->read_(body));
    root.spec = d.as<JsonObjectConst>();
    float keep = again ? this->scroll.now : 0;
    this->measure_(root, 912);
    int room = HEIGHT - this->view.top;
    float top = this->view.top + (root.height < room - 40 ? std::min(60, (room - root.height) / 2 - 10) : 16);
    for (auto &k : root.kids) if (natural(k.type)) k.width = std::min(k.width, 912);
    this->place_(root, 56, top);
    this->length = root.height > room - 40 ? root.height + 60 : 0;
    this->scroll.jump(std::clamp<float>(keep, 0, std::max(0.0f, this->length - this->view.height())));
  }

  int version_{-1}, count_{0};
  bool calm_{false};
  float pending_{0};
  Color accent_{SKY};
};
std::unique_ptr<Screen> make_canvas(Stage &stage) { return std::make_unique<Canvas>(stage); }

// ---------------------------------------------------------------------------
// What the server says
// ---------------------------------------------------------------------------

void look_at_stock(Screen *screen, const std::string &what);

void Stage::hear(const std::string &json) {
  JsonDocument d(json_memory());
  if (deserializeJson(d, json) != DeserializationError::Ok) return;
  Model &m = this->model;
  std::string t = d["t"] | "";
  auto text = [](JsonVariantConst v) { return std::string(v | ""); };
  if (t == "weather") {
    auto &w = m.weather;
    w.known = true;
    w.place = text(d["place"]), w.temperature = d["temp"] | 0.0f, w.feels = d["feels"] | 0.0f, w.high = d["high"] | 0.0f, w.low = d["low"] | 0.0f;
    w.wind = d["wind"] | 0.0f, w.humidity = d["humidity"] | 0.0f, w.code = d["code"] | 0, w.day = d["day"] | true;
    w.hours.clear(), w.days.clear();
    for (JsonArrayConst h : d["hours"].as<JsonArrayConst>()) w.hours.push_back({h[0] | 0, h[1] | 0.0f, h[2] | 0, (h[3] | 1) == 1, h[4] | 0.0f});
    for (JsonArrayConst h : d["days"].as<JsonArrayConst>()) w.days.push_back({text(h[0]), h[1] | 0.0f, h[2] | 0.0f, h[3] | 0, h[4] | 0.0f});
  } else if (t == "timers") {
    m.timers.clear();
    bool ringing = false;
    for (JsonObjectConst x : d["list"].as<JsonArrayConst>()) m.timers.push_back({text(x["label"]), x["left"] | 0.0f, x["total"] | 0.0f, x["ringing"] | false}), ringing |= m.timers.back().ringing;
    if (ringing) this->go("timers"), this->idle = 0, change_setting("screen", 1);
  } else if (t == "set") {  // the server turns a knob
    std::string key = text(d["key"]);
    int value = d["value"] | 0;
    if (key == "screen") change_setting(key, value);
    if (key == "volume") change_setting(key, std::clamp(value, 0, 100));
    if (key == "brightness") change_setting(key, std::clamp(value, 5, 100));
  } else if (t == "alarms") {
    bool rang = false, ringing = false;
    for (auto &a : m.alarms) rang |= a.ringing;
    m.alarms.clear();
    for (JsonObjectConst x : d["list"].as<JsonArrayConst>()) {
      m.alarms.push_back({x["id"] | 0, x["hour"] | 0, x["minute"] | 0, x["days"] | 0, text(x["label"]), text(x["when"]), x["ringing"] | false, x["reminder"] | false});
      ringing |= m.alarms.back().ringing;
    }
    if (ringing) this->go("alarms"), this->idle = 0, change_setting("screen", 1);
    if (rang && !ringing && this->name_ == "alarms") this->go("home");
  } else if (t == "music") {
    auto &u = m.music;
    u.on = d["on"] | false, u.paused = d["paused"] | false, u.title = text(d["title"]), u.artist = text(d["artist"]), u.album = text(d["album"]), u.next = text(d["next"]);
    u.position = d["position"] | 0.0f, u.length = d["length"] | 0.0f, u.art = d["art"] | -1;
    u.one = named_color(d["one"] | "", VIOLET), u.two = named_color(d["two"] | "", ROSE);
  } else if (t == "voice") {
    std::string state = text(d["state"]);
    using V = Model::Voice;
    if (!d["heard"].isNull()) m.heard = text(d["heard"]), m.guess = text(d["guess"]);
    if (!d["reply"].isNull()) m.reply = text(d["reply"]);
    if (!d["more"].isNull()) m.reply += text(d["more"]);
    if (!d["working"].isNull()) m.working = text(d["working"]);
    if (!state.empty()) m.voice = state == "listening" ? V::LISTENING : state == "thinking" ? V::THINKING : state == "speaking" ? V::SPEAKING : V::OFF;
    this->idle = 0;
  } else if (t == "stocks") {
    m.session = text(d["session"]);
    if (!d["length"].isNull()) m.day_length = d["length"] | 0.0f, m.days++;
    size_t i = 0;
    for (JsonObjectConst x : d["list"].as<JsonArrayConst>()) {
      if (i == m.stocks.size()) m.stocks.emplace_back();
      auto &s = m.stocks[i++];
      s.symbol = text(x["s"]), s.price = x["p"] | 0.0f, s.close = x["c"] | 0.0f;
      if (!x["n"].isNull()) s.name = text(x["n"]);
      if (x["d"].isNull()) continue;
      s.curve.clear();
      int at = 0;  // each is the step from the one before
      for (JsonVariantConst v : x["d"].as<JsonArrayConst>()) s.curve.push_back(at += v.as<int>());
    }
    m.stocks.resize(i);
  } else if (t == "show") {
    std::string name = text(d["screen"]);
    this->answered_(), this->go(name);
    if (name == "stocks" && !d["stock"].isNull()) this->model_changed(), look_at_stock(this->find("stocks"), text(d["stock"]));
  } else if (t == "canvas") {
    this->answered_();
    m.canvas.clear();
    serializeJson(d["ui"], m.canvas);
    m.canvas_version++;
    if (d["show"] | true) this->go("canvas");
  } else if (t == "forget") {  // a picture that is no longer shown
    int id = d["image"] | -1;
    std::erase_if(m.images, [id](auto &i) { return i.first == id; });
  }
  this->model_changed();
}

}  // namespace ovi_screens
