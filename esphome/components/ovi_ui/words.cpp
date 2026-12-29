#include "words.h"

#include "icons.h"

#include <cmath>
#include <cstdio>

namespace ovi_screens {

using namespace look;

uint32_t weather_icon(int code, bool day) {
  if (code <= 1) return day ? icon::SUN : icon::MOON;
  if (code == 2) return day ? icon::CLOUD_SUN : icon::CLOUD_MOON;
  if (code == 3) return icon::CLOUD;
  if (code <= 48) return icon::FOG;
  if (code >= 95) return icon::STORM;
  if ((code >= 71 && code <= 77) || code == 85 || code == 86) return icon::SNOW;
  return icon::RAIN;
}
Color weather_color(int code, bool day) {
  if (code <= 2) return day ? AMBER : hex(0x9DB2FF);
  if (code >= 95) return VIOLET;
  if ((code >= 71 && code <= 77) || code == 85 || code == 86) return hex(0xCFE6FF);
  return code <= 48 ? hex(0x9AA7C4) : SKY;
}
const char *weather_name(int code, bool day) {
  if (code == 0) return day ? "Sunny" : "Clear";
  if (code == 1) return day ? "Mostly sunny" : "Mostly clear";
  if (code == 2) return "Partly cloudy";
  if (code == 3) return "Cloudy";
  if (code <= 48) return "Foggy";
  if (code <= 57) return "Drizzle";
  if (code == 66 || code == 67) return "Freezing rain";
  if (code <= 65) return "Rain";
  if (code <= 77) return "Snow";
  if (code <= 82) return "Showers";
  if (code <= 86) return "Snow showers";
  return "Thunderstorms";
}
std::string clock_text(int hour, int minute, bool h24, bool suffix) {
  char text[16];
  int h = h24 ? hour : hour % 12 == 0 ? 12 : hour % 12;
  if (minute < 0) snprintf(text, sizeof(text), "%d", h); else snprintf(text, sizeof(text), "%d:%02d", h, minute);
  return std::string(text) + (suffix && !h24 ? hour < 12 ? " AM" : " PM" : "");
}
std::string degrees(float t) {
  int d = std::lround(t);
  return (d < 0 ? "−" : "") + std::to_string(std::abs(d)) + "°";
}
std::string duration(float seconds, bool up) {
  int s = std::max(0.0f, up ? std::ceil(seconds) : std::floor(seconds));
  char text[16];
  if (s >= 3600) snprintf(text, sizeof(text), "%d:%02d:%02d", s / 3600, s / 60 % 60, s % 60);
  else snprintf(text, sizeof(text), "%d:%02d", s / 60, s % 60);
  return text;
}
std::string quoted(const std::string &s) {
  std::string out = "\"";
  for (char c : s) {
    if (c == '"' || c == '\\') out += '\\';
    if (uint8_t(c) >= ' ') out += c;
  }
  return out + "\"";
}

}  // namespace ovi_screens
