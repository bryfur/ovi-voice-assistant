// The platform: the ESP32-P4's 2D engine and its panel.

#include "ovi_ui.h"
#include "panel.h"

#include "esphome/core/hal.h"
#include "esphome/core/log.h"

#include <driver/ppa.h>
#include <esp_heap_caps.h>
#include <esp_lcd_mipi_dsi.h>

#ifndef OVI_ASSETS
#error "OVI_ASSETS is the file made by bake.py"
#endif
// The fonts and icons
asm(".section .rodata\n.balign 4\n.global _ZN11ovi_screens6ASSETSE\n_ZN11ovi_screens6ASSETSE:\n.incbin \"" OVI_ASSETS "\"\n.balign 4\n.previous\n");

namespace ovi_screens {

static const char *const TAG = "ovi_ui";
Spent spent;

static esphome::ovi_ui::OviUi *owner_;
static ppa_client_handle_t turner_, blender_;
static uint16_t *panel_, *next_, *tile_;
static bool next_whole_;
static float faded_;
static constexpr size_t BYTES = WIDTH * HEIGHT * 2;

// ESPHome's driver keeps its panel to itself.  Naming a protected member is
// allowed in an explicit instantiation, so this needs no copy of the driver.
esp_lcd_panel_handle_t panel_of(esphome::mipi_dsi::MipiDsi &driver);
template<auto Handle> struct PanelOf {
  friend esp_lcd_panel_handle_t panel_of(esphome::mipi_dsi::MipiDsi &driver) { return driver.*Handle; }
};
template struct PanelOf<&esphome::mipi_dsi::MipiDsi::handle_>;

uint32_t now_ms() { return esphome::millis(); }
uint32_t now_us() { return esphome::micros(); }
void *bulk_alloc(size_t bytes) { return heap_caps_malloc(bytes, MALLOC_CAP_SPIRAM); }
void bulk_free(void *data) { heap_caps_free(data); }
uint16_t *tile_memory() { return tile_; }
void send(const std::string &json) { owner_->ask(json); }
void change_setting(const std::string &key, int value) { owner_->change(key, value); }

bool setup_panel(esphome::mipi_dsi::MipiDsi *panel, esphome::ovi_ui::OviUi *owner) {
  owner_ = owner;
  ppa_client_config_t client = {};
  client.max_pending_trans_num = 1;
  client.oper_type = PPA_OPERATION_SRM;
  esp_err_t error = ppa_register_client(&client, &turner_);
  client.oper_type = PPA_OPERATION_BLEND;
  if (error == ESP_OK) error = ppa_register_client(&client, &blender_);
  void *buffer = nullptr;
  if (error == ESP_OK) error = esp_lcd_dpi_panel_get_frame_buffer(panel_of(*panel), 1, &buffer);
  if (error != ESP_OK) {
    ESP_LOGE(TAG, "No way to the panel: %s", esp_err_to_name(error));
    return false;
  }
  panel_ = static_cast<uint16_t *>(buffer);
  tile_ = static_cast<uint16_t *>(heap_caps_aligned_alloc(128, TILE * 2, MALLOC_CAP_INTERNAL | MALLOC_CAP_DMA));
  next_ = static_cast<uint16_t *>(heap_caps_aligned_calloc(128, 1, BYTES, MALLOC_CAP_SPIRAM));
  if (tile_ == nullptr || next_ == nullptr) ESP_LOGE(TAG, "No memory for the picture");
  return tile_ != nullptr && next_ != nullptr;
}

static void turn(const uint16_t *tile, const Patch &area, uint16_t *to, int left, int top, float scale) {
  uint32_t start = esphome::micros();
  int width = area.width() * scale, height = area.height() * scale;
  bool flipped = owner_->flipped();
  ppa_srm_oper_config_t job = {};
  job.in.buffer = tile;
  job.in.pic_w = job.in.block_w = area.width();
  job.in.pic_h = job.in.block_h = area.height();
  job.in.srm_cm = job.out.srm_cm = PPA_SRM_COLOR_MODE_RGB565;
  job.out.buffer = to;
  job.out.buffer_size = BYTES;
  job.out.pic_w = WIDTH, job.out.pic_h = HEIGHT;
  job.out.block_offset_x = flipped ? WIDTH - left - width : left;
  job.out.block_offset_y = flipped ? HEIGHT - top - height : top;
  job.rotation_angle = flipped ? PPA_SRM_ROTATION_ANGLE_180 : PPA_SRM_ROTATION_ANGLE_0;
  job.scale_x = job.scale_y = scale;
  job.mode = PPA_TRANS_MODE_BLOCKING;
  esp_err_t error = ppa_do_scale_rotate_mirror(turner_, &job);
  if (error != ESP_OK) {
    static uint32_t said = 0;
    if (esphome::millis() - said > 5000) ESP_LOGE(TAG, "2D engine: %s", esp_err_to_name(error)), said = esphome::millis();
  }
  spent.engine += esphome::micros() - start, spent.tiles++, spent.pixels += area.area();
}

void put_tile(const uint16_t *tile, const Patch &area, Page page) { turn(tile, area, page == Page::PANEL ? panel_ : next_, area.left, area.top, 1); }
void put_tile_doubled(const uint16_t *tile, const Patch &area, int left, int top) { turn(tile, area, panel_, left + 2 * area.left, top + 2 * area.top, 2); }

void keep_panel() { faded_ = 0; }
// The next page over what is on the panel, a little more each time
void fade_panel(float part) {
  float more = part >= 1 ? 1 : (part - faded_) / (1 - faded_);
  faded_ = part;
  uint32_t start = esphome::micros();
  ppa_blend_oper_config_t job = {};
  job.in_bg.buffer = job.out.buffer = panel_;
  job.in_fg.buffer = next_;
  job.in_bg.pic_w = job.in_fg.pic_w = job.out.pic_w = job.in_bg.block_w = job.in_fg.block_w = WIDTH;
  job.in_bg.pic_h = job.in_fg.pic_h = job.out.pic_h = job.in_bg.block_h = job.in_fg.block_h = HEIGHT;
  job.in_bg.blend_cm = job.in_fg.blend_cm = job.out.blend_cm = PPA_BLEND_COLOR_MODE_RGB565;
  job.out.buffer_size = BYTES;
  job.fg_alpha_update_mode = PPA_ALPHA_FIX_VALUE;
  job.fg_alpha_fix_val = std::clamp<int>(more * 255, 0, 255);
  job.mode = PPA_TRANS_MODE_BLOCKING;
  esp_err_t error = ppa_do_blend(blender_, &job);
  if (error != ESP_OK) ESP_LOGE(TAG, "Fade: %s", esp_err_to_name(error));
  spent.engine += esphome::micros() - start, spent.tiles++, spent.pixels += WIDTH * HEIGHT;
}

}  // namespace ovi_screens
