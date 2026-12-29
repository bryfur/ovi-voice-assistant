#include "ovi_audio.h"

#ifdef USE_ESP32

#include "esphome/core/hal.h"
#include "esphome/core/log.h"

#include <esp_afe_sr_models.h>
#include <esp_heap_caps.h>
#include <esp_timer.h>

namespace esphome::ovi_audio {

static const char *const TAG = "ovi_audio";

static constexpr int BUS_RATE = 48000;
static constexpr int BUS_SLOTS = 4;
static constexpr int DMA_BUFFERS = 10;
static constexpr int DMA_FRAMES = 240;          // 5 ms; the front end may hold up capture for 25 ms
static constexpr size_t SPEAKER_SAMPLES = 4800;  // 100 ms
static constexpr uint32_t DMA_MS = DMA_BUFFERS * DMA_FRAMES * 1000 / BUS_RATE;
static constexpr uint8_t ES7210_MIC1_GAIN = 0x43;

// ---------------------------------------------------------------------------
// Microphone
// ---------------------------------------------------------------------------

void OviMicrophone::start() {
  this->listeners_++;
  this->state_ = microphone::STATE_RUNNING;
}

void OviMicrophone::stop() {
  if (this->listeners_ > 0 && --this->listeners_ == 0) {
    this->state_ = microphone::STATE_STOPPED;
  }
}

void OviMicrophone::deliver(int16_t *samples, size_t count) {
  if (this->listeners_ > 0) {
    this->publish_audio_({reinterpret_cast<uint8_t *>(samples), count * 2}, this->audio_stream_info_);
  }
}

// ---------------------------------------------------------------------------
// Speaker
// ---------------------------------------------------------------------------

bool OviSpeaker::setup() {
  this->buffer_ = ring_buffer::RingBuffer::create(SPEAKER_SAMPLES * 2);
  return this->buffer_ != nullptr;
}

void OviSpeaker::start() {
  this->interpolator_.reset(BUS_RATE / this->audio_stream_info_.get_sample_rate());
  this->state_ = speaker::STATE_RUNNING;
}

void OviSpeaker::stop() {
  LockGuard lock(this->reading_);
  this->buffer_->reset();
  this->state_ = speaker::STATE_STOPPED;
}

size_t OviSpeaker::play(const uint8_t *data, size_t length) {
  if (this->is_stopped()) this->start();
  const int channels = this->audio_stream_info_.get_channels();
  const int factor = BUS_RATE / this->audio_stream_info_.get_sample_rate();
  const auto *in = reinterpret_cast<const int16_t *>(data);
  const size_t frames = std::min(length / (2 * channels), this->buffer_->free() / (2 * factor));

  int16_t out[384];
  size_t filled = 0;
  for (size_t i = 0; i < frames; i++) {
    float sample = channels == 2 ? (in[2 * i] + in[2 * i + 1]) * 0.5f : in[i];
    this->interpolator_.process(sample, &out[filled]);
    filled += factor;
    if (filled + factor > 384 || i + 1 == frames) {
      this->buffer_->write_without_replacement(out, filled * 2);
      filled = 0;
    }
  }
  return frames * 2 * channels;
}

size_t OviSpeaker::take(int16_t *samples, size_t count) {
  LockGuard lock(this->reading_);
  size_t got = this->buffer_->read(samples, count * 2) / 2;
  if (got > 0) this->last_take_ = millis();
  return got;
}

bool OviSpeaker::has_buffered_data() const {
  return this->buffer_->available() > 0 || millis() - this->last_take_ < DMA_MS;
}

// ---------------------------------------------------------------------------
// Bus and front end
// ---------------------------------------------------------------------------

void OviAudio::setup() {
  this->slots_.push_back(this->reference_slot_);

  if (!this->start_front_end_() || !this->start_bus_() || (this->speaker_ != nullptr && !this->speaker_->setup())) {
    this->mark_failed();
    return;
  }

  // The ES7210 numbers its inputs 1, 3, 2, 4 across the slots.  Its driver gives
  // them all the microphone gain; the speaker feedback is much louder.
  static const uint8_t INPUT_OF_SLOT[] = {0, 2, 1, 3};
  if (!this->write_byte(ES7210_MIC1_GAIN + INPUT_OF_SLOT[this->reference_slot_], 0x10 | (this->reference_gain_db_ / 3))) {
    ESP_LOGW(TAG, "Setting the reference gain failed");
  }

  // Capture and playback share a core with WiFi, away from the display.
  xTaskCreatePinnedToCore([](void *self) { static_cast<OviAudio *>(self)->capture_(); }, "ovi_capture", 8192, this, 12,
                          nullptr, 0);
  xTaskCreatePinnedToCore([](void *self) { static_cast<OviAudio *>(self)->deliver_(); }, "ovi_deliver", 8192, this, 8,
                          nullptr, 1);
  if (this->speaker_ != nullptr) {
    xTaskCreatePinnedToCore([](void *self) { static_cast<OviAudio *>(self)->play_(); }, "ovi_play", 4096, this, 15,
                            nullptr, 0);
  }
}

bool OviAudio::start_bus_() {
  i2s_chan_config_t chan = I2S_CHANNEL_DEFAULT_CONFIG(I2S_NUM_AUTO, I2S_ROLE_MASTER);
  chan.dma_desc_num = DMA_BUFFERS;
  chan.dma_frame_num = DMA_FRAMES;
  chan.auto_clear = true;  // silence when there is nothing to play

  const auto all = i2s_tdm_slot_mask_t(I2S_TDM_SLOT0 | I2S_TDM_SLOT1 | I2S_TDM_SLOT2 | I2S_TDM_SLOT3);
  i2s_tdm_config_t config = {
      .clk_cfg = I2S_TDM_CLK_DEFAULT_CONFIG(BUS_RATE),
      .slot_cfg = I2S_TDM_PHILIPS_SLOT_DEFAULT_CONFIG(I2S_DATA_BIT_WIDTH_16BIT, I2S_SLOT_MODE_STEREO, all),
      .gpio_cfg = this->pins_,
  };
  config.slot_cfg.total_slot = BUS_SLOTS;
  i2s_tdm_config_t tx_config = config;
  tx_config.slot_cfg.slot_mask = I2S_TDM_SLOT0;  // the DAC plays the first slot

  esp_err_t err = i2s_new_channel(&chan, &this->tx_, &this->rx_);
  if (err == ESP_OK) err = i2s_channel_init_tdm_mode(this->tx_, &tx_config);
  if (err == ESP_OK) err = i2s_channel_init_tdm_mode(this->rx_, &config);
  if (err == ESP_OK) err = i2s_channel_enable(this->tx_);
  if (err == ESP_OK) err = i2s_channel_enable(this->rx_);
  if (err != ESP_OK) ESP_LOGE(TAG, "Starting the I2S bus failed: %s", esp_err_to_name(err));
  return err == ESP_OK;
}

bool OviAudio::start_front_end_() {
  afe_input_layout_t layout = {};
  layout.input_format = this->positions_.size() == 2 ? "MMR" : "MR";
  layout.mic_coord = this->positions_.data();
  afe_config_t *config = afe_config_init_with_layout(&layout, nullptr, AFE_TYPE_FAR_FIELD, AFE_MODE_HIGH_PERF);
  if (config == nullptr) {
    ESP_LOGE(TAG, "Unusable microphone layout");
    return false;
  }
  config->wakenet_init = false;  // micro_wake_word does this
  config->vad_init = false;      // the server does this
  config->agc_init = false;
  this->afe_ = esp_afe_handle_from_config(config);
  this->afe_data_ = this->afe_->create_from_config(config);
  afe_config_free(config);
  if (this->afe_data_ == nullptr) ESP_LOGE(TAG, "Creating the ESP-SR front end failed");
  return this->afe_data_ != nullptr;
}

void OviAudio::dump_config() {
  ESP_LOGCONFIG(TAG, "Ovi Audio: %u microphone(s), reference in slot %d at %d dB", (unsigned) this->positions_.size(),
                this->reference_slot_, this->reference_gain_db_);
}

void OviAudio::capture_() {
  const int channels = this->slots_.size();
  const int chunk = this->afe_->get_feed_chunksize(this->afe_data_);
  auto *bus = static_cast<int16_t *>(heap_caps_malloc(DMA_FRAMES * BUS_SLOTS * 2, MALLOC_CAP_INTERNAL));
  auto *feed = static_cast<int16_t *>(heap_caps_aligned_alloc(16, chunk * channels * 2, MALLOC_CAP_INTERNAL));
  std::vector<Decimator> decimators(channels);
  int filled = 0;

  int peaks[BUS_SLOTS] = {}, taken = 0;
  int64_t busy = 0, since = esp_timer_get_time();
  while (true) {
    size_t got = 0;
    if (i2s_channel_read(this->rx_, bus, DMA_FRAMES * BUS_SLOTS * 2, &got, portMAX_DELAY) != ESP_OK) continue;
    for (size_t frame = 0; frame + 3 <= got / (BUS_SLOTS * 2); frame += 3) {
      const int16_t *in = &bus[frame * BUS_SLOTS];
      for (int s = 0; s < BUS_SLOTS; s++) peaks[s] = std::max(peaks[s], std::abs(int(in[s])));
      for (int c = 0; c < channels; c++) {
        feed[filled * channels + c] = decimators[c].process(&in[this->slots_[c]], BUS_SLOTS);
      }
      if (++filled == chunk) {
        filled = 0;
        taken += chunk;
        int64_t start = esp_timer_get_time();
        this->afe_->feed(this->afe_data_, feed);
        busy += esp_timer_get_time() - start;
      }
    }
    if (int64_t now = esp_timer_get_time(); now - since > 5000000) {
      ESP_LOGD(TAG, "Peaks by slot %d %d %d %d, front end %d%% of a core; took %d and gave %d samples/s, buffer %d%% free at least", peaks[0], peaks[1],
               peaks[2], peaks[3], int(busy * 100 / (now - since)), int(int64_t(taken) * 1000000 / (now - since)), int(int64_t(this->given_.exchange(0)) * 1000000 / (now - since)),
               this->least_free_.exchange(100));
      taken = 0;
      std::fill(std::begin(peaks), std::end(peaks), 0);
      busy = 0;
      since = now;
    }
  }
}

void OviAudio::deliver_() {
  while (true) {
    afe_fetch_result_t *result = this->afe_->fetch(this->afe_data_);
    if (result != nullptr && result->ret_value != ESP_FAIL && this->microphone_ != nullptr) {
      this->microphone_->deliver(result->data, result->data_size / 2);
      this->given_ += result->data_size / 2;
      this->least_free_ = std::min<int>(this->least_free_, result->ringbuff_free_pct * 100);
    }
  }
}

void OviAudio::play_() {
  int16_t samples[DMA_FRAMES];
  while (true) {
    size_t count = this->speaker_->take(samples, DMA_FRAMES);
    if (count == 0) {
      vTaskDelay(pdMS_TO_TICKS(2));
      continue;
    }
    size_t written;
    i2s_channel_write(this->tx_, samples, count * 2, &written, portMAX_DELAY);
  }
}

}  // namespace esphome::ovi_audio

#endif  // USE_ESP32
