#pragma once

#include "networks.h"
#include "stage.h"

#include "esphome/components/mipi_dsi/mipi_dsi.h"
#include "esphome/components/ovi_voice_assistant/ovi_voice_assistant.h"
#include "esphome/components/time/real_time_clock.h"
#include "esphome/components/touchscreen/touchscreen.h"
#include "esphome/core/automation.h"
#include "esphome/core/component.h"
#include "esphome/core/helpers.h"
#include "esphome/core/preferences.h"

#include <atomic>
#include <string>
#include <vector>

namespace esphome::ovi_ui {

/// The panel's screens.  They are drawn on a task of their own, straight to
/// the panel, so nothing on the main loop can hold them up; this side brings
/// touches, the time, the server's messages and the settings.
class OviUi : public Component, public touchscreen::TouchListener {
 public:
  void setup() override;
  void loop() override;
  void dump_config() override;
  float get_setup_priority() const override { return setup_priority::LATE; }

  void set_panel(mipi_dsi::MipiDsi *panel) { this->panel_ = panel; }
  void set_touchscreen(touchscreen::Touchscreen *touch) { this->touchscreen_ = touch; }
  void set_voice(ovi_voice_assistant::OVIVoiceAssistant *voice) { this->voice_ = voice; }
  void set_time(time::RealTimeClock *time) { this->time_ = time; }
  Trigger<std::string, int> *get_change_trigger() { return &this->change_; }

  int get(const char *key) const;
  void set(const std::string &key, int value);
  /// Lights the screen and restarts the sleep timer.
  void wake();
  /// What the server could say, as JSON.
  void show(const std::string &json) { this->wake(), this->post_(json); }
  /// Fades to a screen.
  void go(const std::string &name) { this->wake(), this->post_("{\"t\":\"show\",\"screen\":\"" + name + "\"}"); }

  void touch(touchscreen::TouchPoint point) override;
  void update(const touchscreen::TouchPoints_t &points) override;
  void release() override;

  // From the stage's task
  void ask(const std::string &json);
  void change(const std::string &key, int value);
  bool flipped() const { return this->flipped_; }

 protected:
  struct Values {  // as it is stored: only add at the end
    uint8_t brightness{80}, sleep{0}, volume{65}, microphone{1}, wake_word{1}, clock24{0}, celsius{0}, flip{1};
  };
  uint8_t *find_(const char *key);
  void post_(std::string json);
  void touched_(::ovi_screens::Touch::Kind kind, int x, int y);
  void hear_(uint8_t event, const uint8_t *data, size_t size);
  void stage_();
  void take_news_();
  void take_changes_();

  mipi_dsi::MipiDsi *panel_{nullptr};
  touchscreen::Touchscreen *touchscreen_{nullptr};
  ovi_voice_assistant::OVIVoiceAssistant *voice_{nullptr};
  time::RealTimeClock *time_{nullptr};
  Trigger<std::string, int> change_;
  Values values_;
  ESPPreferenceObject pref_;
  Networks networks_;

  // The stage's own
  ::ovi_screens::Model model_;
  ::ovi_screens::Stage *screens_{nullptr};
  float quiet_{0};

  // Between the two
  struct News {
    int hour{0}, minute{0}, weekday{0}, day{1}, month{1};
    bool time_known{false}, connected{false}, networks_new{false}, settings_new{true};
    std::string address, network, message;
    std::vector<Network> networks;
  };
  Mutex lock_;
  News news_;
  std::vector<std::string> messages_;
  std::vector<::ovi_screens::Touch> touches_;
  std::vector<std::pair<int, std::shared_ptr<::ovi_screens::Image>>> pictures_;
  std::vector<std::string> asked_;
  std::vector<std::pair<std::string, int>> changes_;
  std::atomic<bool> flipped_{true}, asleep_{false}, news_waiting_{true};
  std::atomic<int> voice_now_{0};
  std::atomic<float> level_{0}, idle_{0};

  std::string partial_;
  std::shared_ptr<::ovi_screens::Image> picture_;
  int picture_id_{-1};
  uint32_t tell_levels_{0};
  bool good_night_{false};  // the screen goes dark once it is quiet
  bool down_{false}, swallow_{false}, was_connected_{false}, greeted_{false};
  int last_x_{0}, last_y_{0}, shown_networks_{-1};
  uint32_t second_at_{0};
};

}  // namespace esphome::ovi_ui
