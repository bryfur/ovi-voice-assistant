#pragma once

#include "base.h"

namespace ovi_screens {

// Words and signs that several screens use

/// For the weather, by its WMO code.
uint32_t weather_icon(int code, bool day);
Color weather_color(int code, bool day);
const char *weather_name(int code, bool day);

/// "7:05", with `suffix` "7:05 AM"; without minutes when they are negative.
std::string clock_text(int hour, int minute, bool h24, bool suffix = false);
std::string degrees(float t);
/// "4:59" or "1:04:59", of the seconds left when `up`, else of those gone by.
std::string duration(float seconds, bool up = true);
/// As a string in JSON.
std::string quoted(const std::string &s);

}  // namespace ovi_screens
