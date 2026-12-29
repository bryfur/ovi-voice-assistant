#include "networks.h"

#include "esphome/core/hal.h"
#include "esphome/core/log.h"

#include <algorithm>
#ifdef USE_WIFI
#include <esp_wifi.h>
#endif

namespace esphome::ovi_ui {

static const char *const TAG = "ovi_ui.networks";
static constexpr uint32_t JOIN_TIMEOUT_MS = 40000;

#ifdef USE_WIFI

static wifi::WiFiComponent *radio() { return wifi::global_wifi_component; }

// While connected, ESPHome only stores a new network and stays on the old one
static void switch_to(const std::string &name, const std::string &password) {
  radio()->disable();
  radio()->save_wifi_sta(name, password);
  radio()->enable();
}

void Networks::setup() { radio()->add_scan_results_listener(this); }

void Networks::scan() {
  // Straight to the driver: ESPHome's own scan would drop the connection
  wifi_scan_config_t config = {};
  if (esp_wifi_scan_start(&config, false) != ESP_OK) ESP_LOGW(TAG, "Scan refused");
}

void Networks::on_wifi_scan_results(const wifi::wifi_scan_vector_t<wifi::WiFiScanResult> &results) {
  std::vector<Network> found;
  for (const auto &r : results) {
    std::string name(r.get_ssid().c_str());
    if (name.empty()) continue;
    auto same = std::find_if(found.begin(), found.end(), [&](const Network &n) { return n.name == name; });
    if (same == found.end()) {
      found.push_back({name, r.get_rssi(), r.get_with_auth()});
    } else {
      same->rssi = std::max<int>(same->rssi, r.get_rssi());
    }
  }
  std::sort(found.begin(), found.end(), [](const Network &a, const Network &b) { return a.rssi > b.rssi; });
  if (found.empty()) return;
  this->found_ = std::move(found);
  this->revision_++;
}

void Networks::join(const std::string &name, const std::string &password) {
  wifi_config_t now = {};
  if (this->joining_.empty() && esp_wifi_get_config(WIFI_IF_STA, &now) == ESP_OK) {
    this->old_name_ = reinterpret_cast<const char *>(now.sta.ssid);
    this->old_password_ = reinterpret_cast<const char *>(now.sta.password);
  }
  this->joining_ = name;
  this->join_started_ = millis();
  this->message_ = "Joining " + name;
  this->revision_++;
  switch_to(name, password);
}

void Networks::loop() {
  if (bool connected = this->is_connected(); connected != this->was_connected_) {
    this->was_connected_ = connected;
    this->revision_++;
  }
  if (this->joining_.empty()) return;
  if (this->is_connected() && this->current() == this->joining_) {
    this->joining_.clear();
    this->message_.clear();
    this->revision_++;
  } else if (millis() - this->join_started_ > JOIN_TIMEOUT_MS) {
    this->message_ = "Could not join " + this->joining_;
    this->joining_.clear();
    this->revision_++;
    if (!this->old_name_.empty()) switch_to(this->old_name_, this->old_password_);
  }
}

bool Networks::is_connected() const { return radio()->is_connected(); }

std::string Networks::current() const {
  char name[wifi::SSID_BUFFER_SIZE];
  return radio()->wifi_ssid_to(name);
}

std::string Networks::address() const {
  char text[network::IP_ADDRESS_BUFFER_SIZE];
  for (auto &ip : radio()->get_ip_addresses()) {
    if (ip.is_ip4()) return ip.str_to(text);
  }
  return "";
}

#endif

}  // namespace esphome::ovi_ui
