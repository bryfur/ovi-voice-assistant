#include "ovi_ui.h"
#include "panel.h"

#include "esphome/core/application.h"
#include "esphome/core/hal.h"
#include "esphome/core/log.h"

#include <esp_heap_caps.h>
#include <freertos/FreeRTOS.h>
#include <freertos/task.h>

#include <cstring>

namespace esphome::ovi_ui {

using namespace ::ovi_screens;
static const char *const TAG = "ovi_ui";
static constexpr size_t MOST_JSON = 200000;
static constexpr uint32_t FRAME_US = 16556;  // the panel's 60.4 Hz

uint8_t *OviUi::find_(const char *key) {
  auto &v = this->values_;
  struct { const char *key; uint8_t *value; } const all[] = {{"brightness", &v.brightness}, {"sleep", &v.sleep}, {"volume", &v.volume},
      {"microphone", &v.microphone}, {"wake_word", &v.wake_word}, {"clock24", &v.clock24}, {"flip", &v.flip}};
  for (auto &entry : all) if (strcmp(entry.key, key) == 0) return entry.value;
  return nullptr;
}
int OviUi::get(const char *key) const {
  auto *value = const_cast<OviUi *>(this)->find_(key);
  return value == nullptr ? 0 : *value;
}
void OviUi::set(const std::string &key, int value) {
  auto *stored = this->find_(key.c_str());
  if (stored == nullptr || *stored == value) return;
  *stored = value;
  this->pref_.save(&this->values_);
  if (key == "flip") this->flipped_ = value;
  this->change_.trigger(key, value);
  if (key == "volume" || key == "brightness") this->tell_levels_ = (millis() + 300) | 1;  // "louder" needs to know
  LockGuard guard(this->lock_);
  this->news_.settings_new = true, this->news_waiting_ = true;
}

void OviUi::setup() {
  this->pref_ = global_preferences->make_preference<Values>(fnv1_hash("ovi_settings_1"));
  Values saved;
  if (this->pref_.load(&saved)) this->values_ = saved;
  this->flipped_ = this->values_.flip;
  this->networks_.setup();
  for (const char *key : {"brightness", "volume", "microphone", "wake_word"}) this->change_.trigger(key, this->get(key));

  setup_light();
  if (!load_fonts(ASSETS) || !setup_panel(this->panel_, this)) {
    this->mark_failed();
    return;
  }
  this->model_.firmware = ESPHOME_VERSION;
  this->screens_ = new Stage(this->model_);
  this->touchscreen_->register_listener(this);
  this->voice_->set_screen([this](uint8_t event, const uint8_t *data, size_t size) { this->hear_(event, data, size); });
  // Beside the audio, away from the main loop
  xTaskCreatePinnedToCore([](void *self) { static_cast<OviUi *>(self)->stage_(); }, "ovi_stage", 16384, this, 2, nullptr, 0);
}

void OviUi::dump_config() {
  constexpr uint32_t KIND = MALLOC_CAP_INTERNAL | MALLOC_CAP_DMA;
  ESP_LOGCONFIG(TAG, "Ovi UI: internal RAM %u kB free, least ever %u kB", (unsigned) heap_caps_get_free_size(KIND) / 1024,
                (unsigned) heap_caps_get_minimum_free_size(KIND) / 1024);
}

// ---------------------------------------------------------------------------
// The main loop's side
// ---------------------------------------------------------------------------

void OviUi::loop() {
  this->networks_.loop();
  this->take_changes_();
  bool connected = this->voice_->is_connected();
  using V = Model::Voice;
  this->voice_now_ = int(this->voice_->is_listening() ? V::LISTENING : this->voice_->is_thinking() ? V::THINKING : this->voice_->is_speaking() ? V::SPEAKING : V::OFF);
  this->level_ = this->voice_->level();
  if (this->voice_now_ != 0) this->wake();
  if (connected && !this->greeted_) {
    this->partial_.clear();  // half a message of the last connection
    this->voice_->send_screen("{\"t\":\"hello\",\"w\":1024,\"h\":600}");
    this->tell_levels_ = millis() | 1;
  }
  if (connected && this->tell_levels_ != 0 && int32_t(millis() - this->tell_levels_) >= 0) {
    this->tell_levels_ = 0;
    this->voice_->send_screen("{\"t\":\"levels\",\"volume\":" + std::to_string(this->get("volume")) + ",\"brightness\":" + std::to_string(this->get("brightness")) + "}");
  }
  this->greeted_ = connected;

  uint32_t limit = this->values_.sleep * 60000;
  if (this->good_night_ && this->idle_ > 1.5f) limit = 1500;  // asked to turn off, and all is said
  if (!this->asleep_ && limit > 0 && this->idle_ * 1000 > limit) {
    this->good_night_ = false;
    this->asleep_ = true;
    this->change_.trigger("screen", 0);
  }

  bool networks = this->shown_networks_ != this->networks_.revision();
  if (millis() - this->second_at_ < 250 && !networks && connected == this->was_connected_) return;
  this->second_at_ = millis();
  auto now = this->time_->now();
  LockGuard guard(this->lock_);
  News &n = this->news_;
  bool changed = networks || connected != this->was_connected_ || n.minute != now.minute || n.time_known != now.is_valid();
  if (!changed) return;
  this->was_connected_ = connected, this->shown_networks_ = this->networks_.revision();
  n.hour = now.hour, n.minute = now.minute, n.weekday = now.day_of_week - 1, n.day = now.day_of_month, n.month = now.month, n.time_known = now.is_valid();
  n.connected = connected, n.networks_new = n.networks_new || networks;
  if (networks) {
    n.networks = this->networks_.found(), n.message = this->networks_.message();
    n.network = this->networks_.is_connected() ? this->networks_.current() : "Not connected", n.address = this->networks_.address();
  }
  this->news_waiting_ = true;
}

void OviUi::take_changes_() {
  std::vector<std::pair<std::string, int>> changes;
  std::vector<std::string> asked;
  {
    LockGuard guard(this->lock_);
    changes.swap(this->changes_), asked.swap(this->asked_);
  }
  for (auto &[key, value] : changes) {
    if (key == "screen") {
      if (value) this->wake(); else this->good_night_ = true;
    } else if (key == "scan") {
      this->networks_.scan();
    } else if (key.rfind("join:", 0) == 0) {
      size_t end = key.find('\n');
      this->networks_.join(key.substr(5, end - 5), key.substr(end + 1));
    } else {
      this->set(key, value);
    }
  }
  for (auto &json : asked) {
    if (json == "{\"t\":\"stop\"}") this->voice_->request_stop(); else this->voice_->send_screen(json);
  }
}

void OviUi::wake() {
  this->idle_ = 0;
  if (!this->asleep_.exchange(false)) return;
  this->change_.trigger("screen", 1);
}

void OviUi::touched_(Touch::Kind kind, int x, int y) {
  if (kind == Touch::DOWN) this->swallow_ = this->asleep_;  // the touch that wakes the screen does nothing else
  this->wake(), this->good_night_ = false;
  if (this->swallow_) return;
  if (this->flipped_) x = WIDTH - 1 - x, y = HEIGHT - 1 - y;
  LockGuard guard(this->lock_);
  if (kind == Touch::MOVE && !this->touches_.empty() && this->touches_.back().kind == Touch::MOVE) this->touches_.pop_back();
  this->touches_.push_back({kind, std::clamp(x, 0, WIDTH - 1), std::clamp(y, 0, HEIGHT - 1)});
}
void OviUi::touch(touchscreen::TouchPoint p) {
  this->down_ = true, this->last_x_ = p.x, this->last_y_ = p.y;
  this->touched_(Touch::DOWN, p.x, p.y);
}
void OviUi::update(const touchscreen::TouchPoints_t &points) {
  if (!this->down_ || points.empty()) return;
  auto &p = points.front();
  if (p.x == this->last_x_ && p.y == this->last_y_) return;
  this->last_x_ = p.x, this->last_y_ = p.y;
  this->touched_(Touch::MOVE, p.x, p.y);
}
void OviUi::release() {
  if (!this->down_) return;
  this->down_ = false;
  this->touched_(Touch::UP, this->last_x_, this->last_y_);
}

void OviUi::post_(std::string json) {
  LockGuard guard(this->lock_);
  this->messages_.push_back(std::move(json));
}

void OviUi::hear_(uint8_t event, const uint8_t *data, size_t size) {
  if (event == ovi_voice_assistant::EVT_UI && size > 0) {
    if (this->partial_.size() < MOST_JSON) this->partial_.append(reinterpret_cast<const char *>(data + 1), size - 1);
    if (data[0] != 0) return;
    if (this->partial_.size() < MOST_JSON) this->post_(std::move(this->partial_)); else ESP_LOGW(TAG, "A message too long");
    this->partial_.clear();
  } else if (event == ovi_voice_assistant::EVT_PICTURE && size > 10) {
    int id = data[0] | data[1] << 8, width = data[2] | data[3] << 8, height = data[4] | data[5] << 8;
    size_t at = data[6] | data[7] << 8 | data[8] << 16 | size_t(data[9]) << 24, total = size_t(width) * height * 2;
    if (at == 0) {
      if (width > WIDTH || height > HEIGHT) return;
      this->picture_ = std::make_shared<Image>();
      this->picture_->width = width, this->picture_->height = height, this->picture_->pixels.resize(width * height);
      this->picture_id_ = id;
    }
    if (id != this->picture_id_ || this->picture_ == nullptr || at + size - 10 > total) return;
    memcpy(reinterpret_cast<uint8_t *>(this->picture_->pixels.data()) + at, data + 10, size - 10);
    if (at + size - 10 < total) return;
    LockGuard guard(this->lock_);
    this->pictures_.push_back({id, std::move(this->picture_)});
  }
}

void OviUi::ask(const std::string &json) {
  LockGuard guard(this->lock_);
  this->asked_.push_back(json);
}
void OviUi::change(const std::string &key, int value) {
  LockGuard guard(this->lock_);
  if (!this->changes_.empty() && this->changes_.back().first == key) this->changes_.back().second = value; else this->changes_.push_back({key, value});
}

// ---------------------------------------------------------------------------
// The stage's side
// ---------------------------------------------------------------------------

void OviUi::take_news_() {
  std::vector<std::string> messages;
  std::vector<Touch> touches;
  bool changed = false;
  Model &m = this->model_;
  {
    LockGuard guard(this->lock_);
    messages.swap(this->messages_), touches.swap(this->touches_);
    for (auto &p : this->pictures_) {
      std::erase_if(m.images, [&](auto &i) { return i.first == p.first; });
      m.images.push_back(std::move(p));
      if (m.images.size() > 8) m.images.erase(m.images.begin());
      changed = true;
    }
    this->pictures_.clear();
    if (this->news_waiting_.exchange(false)) {
      News &n = this->news_;
      changed = true;
      m.hour = n.hour, m.minute = n.minute, m.weekday = n.weekday, m.day = n.day, m.month = n.month, m.time_known = n.time_known;
      m.connected = n.connected;
      if (n.networks_new) {
        n.networks_new = false;
        m.networks.clear();
        for (auto &x : n.networks) m.networks.push_back({x.name, x.rssi, x.locked});
        m.network = n.network, m.address = n.address, m.network_message = n.message;
      }
      if (n.settings_new) {
        n.settings_new = false;
        auto &v = this->values_;
        m.settings = {v.brightness, v.volume, v.sleep, v.microphone, v.wake_word, v.clock24, v.flip}, m.h24 = v.clock24;
      }
    }
  }
  auto voice = Model::Voice(this->voice_now_.load());
  m.level = this->level_;
  if (voice != m.voice) {
    if (voice == Model::Voice::LISTENING && m.voice != Model::Voice::LISTENING) {
      m.heard.clear(), m.guess.clear(), m.reply.clear(), m.working.clear();
      this->screens_->go("voice");
    }
    m.voice = voice, changed = true;
  }
  if (changed) this->screens_->model_changed();
  for (auto &json : messages) this->screens_->hear(json);
  for (auto &t : touches) this->screens_->touch(t);
}

void OviUi::stage_() {
  uint32_t last = micros(), next = last, reported = millis();
  this->screens_->go("home");
  bool turned = this->flipped_;
  for (;;) {
    next += FRAME_US;
    int32_t wait = next - micros();
    if (wait < 0) next -= wait, wait = 0;  // late: go on from here
    vTaskDelay(std::max<uint32_t>(pdMS_TO_TICKS((wait + 500) / 1000), 1));
    uint32_t start = micros();
    float seconds = std::min<uint32_t>(start - last, 50000) / 1e6f;
    last = start;
    this->take_news_();
    this->idle_ = this->idle_ + seconds;
    if (this->asleep_) continue;
    if (turned != this->flipped_) turned = this->flipped_, this->screens_->repaint();
    // Back to where it was once the conversation is over
    if (this->screens_->name() == "voice" && this->model_.voice == Model::Voice::OFF) {
      if ((this->quiet_ += seconds) > 1.4f) this->screens_->back();
    } else {
      this->quiet_ = 0;
    }
    // A screen left alone gives way to the clock
    const std::string &name = this->screens_->name();
    bool stays = name == "home" || name == "voice" || name == "stocks" || (name == "music" && this->model_.music.on) || (name == "timers" && !this->model_.timers.empty());
    if (!stays && this->model_.voice == Model::Voice::OFF && this->idle_ > (name == "canvas" ? 180 : 60)) this->screens_->go("home");
    uint32_t tiles = spent.tiles;
    this->screens_->frame(seconds);
    uint32_t busy = micros() - start;
    if (spent.tiles != tiles) spent.frames++, spent.busy += busy, spent.longest = std::max(spent.longest, busy);
    if (millis() - reported > 10000) {
      constexpr uint32_t KIND = MALLOC_CAP_INTERNAL | MALLOC_CAP_DMA;
      if (spent.frames > 0) {
        ESP_LOGD(TAG, "%s: %.1f frames/s, %.1f ms each (2D engine %.1f), longest %.1f ms, %u px each; internal RAM %u kB, least %u kB", this->screens_->name().c_str(),
                 spent.frames * 1000.0f / (millis() - reported), spent.busy / 1000.0f / spent.frames, spent.engine / 1000.0f / spent.frames, spent.longest / 1000.0f,
                 (unsigned) (spent.pixels / spent.frames), (unsigned) heap_caps_get_free_size(KIND) / 1024, (unsigned) heap_caps_get_minimum_free_size(KIND) / 1024);
      }
      spent = {}, reported = millis();
    }
  }
}

}  // namespace esphome::ovi_ui
