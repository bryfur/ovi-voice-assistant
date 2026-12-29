#pragma once

#include "paint.h"

#include <memory>

namespace ovi_screens {

/// Everything the screens show.  Owned by the stage; the server fills it.
struct Model {
  // The clock
  int hour{0}, minute{0}, weekday{0}, day{1}, month{1};
  bool time_known{false};
  bool h24{false};
  bool connected{false};

  struct Weather {
    bool known{false};
    std::string place;
    float temperature{0}, feels{0}, high{0}, low{0}, wind{0}, humidity{0}, rain{0};
    int code{0};
    bool day{true};
    struct Hour { int hour; float temperature; int code; bool day; float rain; };
    std::vector<Hour> hours;
    struct Day { std::string name; float low, high; int code; float rain; };
    std::vector<Day> days;
  } weather;

  struct Timer { std::string label; float left, total; bool ringing; };
  std::vector<Timer> timers;
  struct Alarm { int id, hour, minute, days; std::string label, when; bool ringing, reminder; };
  std::vector<Alarm> alarms;

  struct Music {
    bool on{false}, paused{false};
    std::string title, artist, album, next;
    float position{0}, length{0};
    int art{-1};  // number of the picture
    Color one{look::VIOLET}, two{look::ROSE};
  } music;

  enum class Voice { OFF, LISTENING, THINKING, SPEAKING } voice{Voice::OFF};
  std::string heard, guess, reply, working;  // guess: words after `heard` that may change; working: what a tool is doing
  float level{0};                     // how loud it is now, 0 to 1

  struct Stock {
    std::string symbol, name;
    float price{0}, close{0};
    Bulk<int16_t> curve;  // the day until now, in 1/100 % from the close before
    float change() const { return this->close > 0 ? (this->price / this->close - 1) * 100 : 0; }
  };
  std::vector<Stock> stocks;
  std::string session;  // open, pre, post, closed
  float day_length{0};  // how much of the session has passed, 0 to 1
  int days{0};          // goes up when the curves are new

  std::string canvas;  // the model's own screen, as JSON
  int canvas_version{0};

  struct Settings { int brightness{80}, volume{65}, sleep{0}, microphone{1}, wake_word{1}, clock24{0}, flip{1}; } settings;
  std::string address, network, firmware;
  struct Network { std::string name; int signal; bool locked; };
  std::vector<Network> networks;
  std::string network_message;

  std::vector<std::pair<int, std::shared_ptr<Image>>> images;
  std::shared_ptr<Image> image(int id) const {
    for (auto &i : this->images) if (i.first == id) return i.second;
    return nullptr;
  }
};

}  // namespace ovi_screens
