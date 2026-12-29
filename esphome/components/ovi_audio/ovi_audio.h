#pragma once

#ifdef USE_ESP32

#include "resample.h"

#include "esphome/components/i2c/i2c.h"
#include "esphome/components/microphone/microphone.h"
#include "esphome/components/ring_buffer/ring_buffer.h"
#include "esphome/components/speaker/speaker.h"
#include "esphome/core/component.h"
#include "esphome/core/helpers.h"

#include <driver/i2s_tdm.h>
#include <esp_afe_config.h>
#include <esp_afe_sr_iface.h>

#include <atomic>
#include <memory>
#include <vector>

namespace esphome::ovi_audio {

/// The cleaned-up microphone signal, 16 kHz mono.  Capture never stops, so
/// starting only opens the tap.
class OviMicrophone : public microphone::Microphone {
 public:
  OviMicrophone() { this->audio_stream_info_ = audio::AudioStreamInfo(16, 1, 16000); }
  void start() override;
  void stop() override;
  void deliver(int16_t *samples, size_t count);

 protected:
  std::atomic<int> listeners_{0};
};

/// Accepts 16, 24 or 48 kHz speech or music, mono or stereo, and plays it as 48 kHz mono.
class OviSpeaker : public speaker::Speaker {
 public:
  bool setup();
  size_t play(const uint8_t *data, size_t length) override;
  void start() override;
  void stop() override;
  bool has_buffered_data() const override;
  /// Reads up to `count` samples to send to the DAC, from the output task.
  size_t take(int16_t *samples, size_t count);

 protected:
  std::unique_ptr<ring_buffer::RingBuffer> buffer_;
  Mutex reading_;
  Interpolator interpolator_;
  std::atomic<uint32_t> last_take_{0};
};

class OviAudio : public Component, public i2c::I2CDevice {
 public:
  void setup() override;
  void dump_config() override;
  float get_setup_priority() const override { return setup_priority::LATE; }

  void set_pins(int mclk, int bclk, int lrclk, int din, int dout) {
    this->pins_ = {gpio_num_t(mclk), gpio_num_t(bclk), gpio_num_t(lrclk), gpio_num_t(dout), gpio_num_t(din), {}};
  }
  void add_microphone(int slot, float x) {
    this->slots_.push_back(slot);
    this->positions_.push_back({x, 0, 0});
  }
  void set_reference(int slot, int gain_db) {
    this->reference_slot_ = slot;
    this->reference_gain_db_ = gain_db;
  }
  void set_microphone(OviMicrophone *microphone) { this->microphone_ = microphone; }
  void set_speaker(OviSpeaker *speaker) { this->speaker_ = speaker; }

 protected:
  bool start_bus_();
  bool start_front_end_();
  void capture_();  // bus -> front end
  void deliver_();  // front end -> microphone
  void play_();     // speaker -> bus

  i2s_tdm_gpio_config_t pins_{};
  i2s_chan_handle_t tx_{nullptr};
  i2s_chan_handle_t rx_{nullptr};
  std::vector<int> slots_;  // microphones, then the reference
  std::vector<plane_coord_t> positions_;
  int reference_slot_{0};
  int reference_gain_db_{0};
  const esp_afe_sr_iface_t *afe_{nullptr};
  esp_afe_sr_data_t *afe_data_{nullptr};
  std::atomic<int> given_{0}, least_free_{100};  // samples out of the front end, and room in its buffer (%)
  OviMicrophone *microphone_{nullptr};
  OviSpeaker *speaker_{nullptr};
};

}  // namespace esphome::ovi_audio

#endif  // USE_ESP32
