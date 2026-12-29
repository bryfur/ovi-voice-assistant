#pragma once

#include <cstdint>

namespace esphome::mipi_dsi { class MipiDsi; }
namespace esphome::ovi_ui { class OviUi; }

namespace ovi_screens {

/// Takes the panel over from ESPHome's driver; false if that fails.
bool setup_panel(esphome::mipi_dsi::MipiDsi *panel, esphome::ovi_ui::OviUi *owner);
extern const uint8_t ASSETS[];  // the fonts and icons

/// Work since the last report, for the log.
struct Spent { uint32_t frames, busy, longest, tiles, pixels, engine; };  // times in microseconds
extern Spent spent;

}  // namespace ovi_screens
