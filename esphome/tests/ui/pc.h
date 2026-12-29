#pragma once
// The panel UI on a PC: a picture in memory, a finger, and the server's side.

#include "../../components/ovi_ui/icons.h"
#include "../../components/ovi_ui/stage.h"

#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>

using namespace ovi_screens;

struct Pc {
  static std::vector<uint16_t> panel;
  static std::vector<std::string> sent;                      // to the server
  static std::vector<std::pair<std::string, int>> changed;  // settings
  static size_t pixels, memory;                              // painted, and held in bulk memory
};

/// A fresh device, connected, at noon.
struct Device {
  Model model;
  Stage stage;
  Device();
  void wait(float seconds);
  /// The messages of the server.
  void hear(const std::string &json) { this->stage.hear(json); }
  void canvas(const std::string &body, const std::string &more = "") { this->hear("{\"t\":\"canvas\",\"ui\":{\"title\":\"Test\"" + more + ",\"body\":" + body + "}}"), this->wait(1); }
  void open(const std::string &name) { this->stage.go(name), this->wait(1); }
  void touch(Touch::Kind kind, int x, int y) { this->stage.touch({kind, x, y}); }
  void tap(int x, int y) { this->touch(Touch::DOWN, x, y), this->wait(0.05f), this->touch(Touch::UP, x, y), this->wait(0.05f); }
  void drag(int x, int y, int to_x, int to_y);
  /// Taps what shows a text; false if nothing does.
  bool tap(const std::string &label);
  Item *find(const std::string &label);
  bool shows(const std::string &label) { return this->find(label) != nullptr; }
  bool tap_icon(uint32_t code);
  std::string name() const { return const_cast<Device *>(this)->stage.name(); }
};

/// The last message to the server that has `part` in it, or "".
std::string sent(const std::string &part);
int lit(int top = 0, int bottom = HEIGHT);  // how many pixels of these rows are not nearly black
void save(const std::string &file);

struct Test {
  const char *name;
  void (*run)();
  static std::vector<Test> all;
  Test(const char *name, void (*run)()) : name(name), run(run) { all.push_back(*this); }
};
void failed(const char *file, int line, const std::string &what);

#define TEST(name) static void name(); static Test name##_test(#name, name); static void name()
#define CHECK(that) do { if (!(that)) failed(__FILE__, __LINE__, #that); } while (0)
#define SAME(a, b) do { auto x_ = (a); decltype(x_) y_ = (b); if (!(x_ == y_)) failed(__FILE__, __LINE__, std::string(#a " is ") + text_of(x_) + ", not " + text_of(y_)); } while (0)
inline std::string text_of(const std::string &s) { return "\"" + s + "\""; }
inline std::string text_of(double v) { return std::to_string(v); }
