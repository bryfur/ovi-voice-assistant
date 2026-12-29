"""ESPHome component: Ovi UI.

Every screen of a 1024x600 ESP32-P4 panel: home, talking, music, timers,
weather, stocks, settings and a canvas for screens the language model makes.
It draws straight to the panel through the P4's 2D engine at its 60 Hz, without
LVGL.  What the screens show comes from the Ovi server over the voice link.

`stage` runs the screens, `paint` draws, `canvas` lays out the model's screens
and reads the server's messages; none of them know ESPHome, so they also run on
a PC.  `panel` is the hardware, `ovi_ui` the rest of the device.

`on_change` tells the device what to do with a setting:

    key          value
    brightness   5-100
    screen       0 asleep, 1 awake
    volume       0-100
    microphone   0 muted, 1 on
    wake_word    0 off, 1 on
"""

import hashlib
from pathlib import Path
import re
import urllib.request

from esphome import automation
import esphome.codegen as cg
from esphome.components import esp32, touchscreen
import esphome.config_validation as cv
from esphome.const import CONF_DISPLAY, CONF_ID, CONF_TIME_ID
from esphome.core import CORE

from . import bake

DEPENDENCIES = ["ovi_voice_assistant", "wifi"]
AUTO_LOAD = ["json"]

CONF_ON_CHANGE = "on_change"
CONF_TOUCHSCREEN = "touchscreen"
CONF_VOICE = "voice_assistant"

ns = cg.esphome_ns.namespace("ovi_ui")
OviUi = ns.class_("OviUi", cg.Component, touchscreen.TouchListener)

CONFIG_SCHEMA = cv.All(
    cv.Schema(
        {
            cv.GenerateID(): cv.declare_id(OviUi),
            cv.Required(CONF_DISPLAY): cv.use_id(cg.esphome_ns.namespace("mipi_dsi").class_("MipiDsi")),
            cv.Required(CONF_TOUCHSCREEN): cv.use_id(touchscreen.Touchscreen),
            cv.Required(CONF_VOICE): cv.use_id(
                cg.esphome_ns.namespace("ovi_voice_assistant").class_("OVIVoiceAssistant", cg.Component)
            ),
            cv.Required(CONF_TIME_ID): cv.use_id(cg.esphome_ns.namespace("time").class_("RealTimeClock", cg.Component)),
            cv.Optional(CONF_ON_CHANGE): automation.validate_automation(single=True),
        }
    ).extend(cv.COMPONENT_SCHEMA),
    cv.only_on_esp32,
)


def _saira(weight: int) -> Path:
    path = CORE.data_dir / "ovi_ui" / f"saira-condensed-{weight}.ttf"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        css = f"https://fonts.googleapis.com/css2?family=Saira+Condensed:wght@{weight}"
        with urllib.request.urlopen(urllib.request.Request(css, headers={"User-Agent": "ESPHome"}), timeout=30) as r:
            url = re.search(r"https://[^)]*\.ttf", r.read().decode())[0]
        with urllib.request.urlopen(url, timeout=30) as r:
            path.write_bytes(r.read())
    return path


def _assets() -> Path:
    here = Path(__file__).parent
    key = hashlib.sha256((here / "bake.py").read_bytes() + (here / "icons.h").read_bytes()).hexdigest()[:12]
    path = CORE.data_dir / "ovi_ui" / f"assets-{key}.bin"
    if not path.exists():
        data = bake.bake(_saira, here / "Phosphor-Light.ttf", here)
        path.write_bytes(data)
    return path


async def to_code(config):
    var = cg.new_Pvariable(config[CONF_ID])
    await cg.register_component(var, config)
    cg.add(var.set_panel(await cg.get_variable(config[CONF_DISPLAY])))
    cg.add(var.set_touchscreen(await cg.get_variable(config[CONF_TOUCHSCREEN])))
    cg.add(var.set_voice(await cg.get_variable(config[CONF_VOICE])))
    cg.add(var.set_time(await cg.get_variable(config[CONF_TIME_ID])))
    cg.add_define("OVI_ASSETS", str(_assets()))
    esp32.include_builtin_idf_component("esp_driver_ppa")
    from esphome.components import wifi

    wifi.request_wifi_scan_results()
    wifi.request_wifi_scan_results_listener()
    if CONF_ON_CHANGE in config:
        await automation.build_automation(
            var.get_change_trigger(), [(cg.std_string, "key"), (cg.int_, "value")], config[CONF_ON_CHANGE]
        )
