"""ESPHome component: Ovi Audio.

Runs the microphones and the speaker of an ES7210 + ES8311 board at the same
time on their shared I2S bus, and cleans up the microphones with Espressif's
ESP-SR front end: echo cancellation against the speaker feedback the board
wires to a spare ES7210 input, and beamforming when there are two microphones.
"""

import esphome.codegen as cg
import esphome.config_validation as cv
from esphome import pins
from esphome.components import i2c
from esphome.components.es7210.audio_adc import ES7210
from esphome.components.esp32 import (
    VARIANT_ESP32P4,
    VARIANT_ESP32S3,
    add_idf_component,
    include_builtin_idf_component,
    only_on_variant,
)
from esphome.const import CONF_ID

DEPENDENCIES = ["i2c", "psram"]
AUTO_LOAD = ["audio", "ring_buffer"]

CONF_OVI_AUDIO_ID = "ovi_audio_id"
CONF_ADC = "adc"
CONF_MICROPHONES = "microphones"
CONF_SLOT = "slot"
CONF_X = "x"
CONF_REFERENCE_SLOT = "reference_slot"
CONF_REFERENCE_GAIN = "reference_gain"
CONF_MCLK_PIN = "mclk_pin"
CONF_BCLK_PIN = "bclk_pin"
CONF_LRCLK_PIN = "lrclk_pin"
CONF_DIN_PIN = "din_pin"
CONF_DOUT_PIN = "dout_pin"

ovi_audio_ns = cg.esphome_ns.namespace("ovi_audio")
OviAudio = ovi_audio_ns.class_("OviAudio", cg.Component, i2c.I2CDevice)

CONFIG_SCHEMA = cv.All(
    cv.Schema(
        {
            cv.GenerateID(): cv.declare_id(OviAudio),
            cv.Required(CONF_ADC): cv.use_id(ES7210),
            cv.Required(CONF_MCLK_PIN): pins.internal_gpio_output_pin_number,
            cv.Required(CONF_BCLK_PIN): pins.internal_gpio_output_pin_number,
            cv.Required(CONF_LRCLK_PIN): pins.internal_gpio_output_pin_number,
            cv.Required(CONF_DIN_PIN): pins.internal_gpio_input_pin_number,
            cv.Required(CONF_DOUT_PIN): pins.internal_gpio_output_pin_number,
            # One microphone gets echo cancellation, two get beamforming as well.
            # x is the position along the array, seen from the front.
            cv.Required(CONF_MICROPHONES): cv.All(
                cv.ensure_list(
                    {
                        cv.Required(CONF_SLOT): cv.int_range(0, 3),
                        cv.Optional(CONF_X, default="0mm"): cv.All(
                            cv.distance, cv.float_range(-1, 1)
                        ),
                    }
                ),
                cv.Length(min=1, max=2),
            ),
            cv.Required(CONF_REFERENCE_SLOT): cv.int_range(0, 3),
            cv.Optional(CONF_REFERENCE_GAIN, default="24dB"): cv.All(
                cv.decibel, cv.one_of(*range(0, 31, 3), int=True)
            ),
        }
    )
    .extend(cv.COMPONENT_SCHEMA)
    .extend(i2c.i2c_device_schema(0x40)),
    only_on_variant(supported=[VARIANT_ESP32P4, VARIANT_ESP32S3]),
)


async def to_code(config):
    var = cg.new_Pvariable(config[CONF_ID])
    await cg.register_component(var, config)
    await i2c.register_i2c_device(var, config)

    adc = await cg.get_variable(config[CONF_ADC])
    cg.add(adc.set_tdm(True))
    cg.add(
        var.set_pins(
            config[CONF_MCLK_PIN],
            config[CONF_BCLK_PIN],
            config[CONF_LRCLK_PIN],
            config[CONF_DIN_PIN],
            config[CONF_DOUT_PIN],
        )
    )
    for mic in config[CONF_MICROPHONES]:
        cg.add(var.add_microphone(mic[CONF_SLOT], mic[CONF_X]))
    cg.add(var.set_reference(config[CONF_REFERENCE_SLOT], config[CONF_REFERENCE_GAIN]))

    include_builtin_idf_component("esp_driver_i2s")
    add_idf_component(name="espressif/esp-sr", ref="3.0.0")
