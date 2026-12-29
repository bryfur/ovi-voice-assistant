#pragma once

#include "esphome/core/defines.h"
#ifdef USE_WIFI
#include "esphome/components/wifi/wifi_component.h"
#endif

#include <string>
#include <vector>

namespace esphome::ovi_ui {

struct Network {
  std::string name;
  int rssi;
  bool locked;
};

/// Finds and joins WiFi networks.  A network that cannot be joined is given up
/// for the previous one, so a wrong password never strands the device.
class Networks
#ifdef USE_WIFI
    : public wifi::WiFiScanResultsListener
#endif
{
 public:
  void setup();
  void loop();
  void scan();
  void join(const std::string &name, const std::string &password);
  bool is_connected() const;
  std::string current() const;
  std::string address() const;
  const std::vector<Network> &found() const { return this->found_; }
  const std::string &message() const { return this->message_; }
  /// Changes whenever there is something new to show.
  int revision() const { return this->revision_; }

#ifdef USE_WIFI
  void on_wifi_scan_results(const wifi::wifi_scan_vector_t<wifi::WiFiScanResult> &results) override;
#endif

 protected:
  std::vector<Network> found_;
  std::string message_;
  int revision_{0};
  bool was_connected_{false};
  std::string joining_;
  std::string old_name_, old_password_;
  uint32_t join_started_{0};
};

}  // namespace esphome::ovi_ui
