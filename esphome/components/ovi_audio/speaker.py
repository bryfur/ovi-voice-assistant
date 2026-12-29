import esphome.codegen as cg
import esphome.config_validation as cv
from esphome.components import audio, speaker
from esphome.const import CONF_ID

from . import CONF_OVI_AUDIO_ID, OviAudio, ovi_audio_ns

DEPENDENCIES = ["ovi_audio"]

OviSpeaker = ovi_audio_ns.class_("OviSpeaker", speaker.Speaker)


def _set_stream_limits(config):
    audio.set_stream_limits(
        min_bits_per_sample=16,
        max_bits_per_sample=16,
        min_channels=1,
        max_channels=2,
        min_sample_rate=16000,
        max_sample_rate=48000,
    )(config)
    return config


CONFIG_SCHEMA = cv.All(
    speaker.SPEAKER_SCHEMA.extend(
        {
            cv.GenerateID(): cv.declare_id(OviSpeaker),
            cv.GenerateID(CONF_OVI_AUDIO_ID): cv.use_id(OviAudio),
        }
    ),
    _set_stream_limits,
)


async def to_code(config):
    parent = await cg.get_variable(config[CONF_OVI_AUDIO_ID])
    var = cg.new_Pvariable(config[CONF_ID])
    await speaker.register_speaker(var, config)
    cg.add(parent.set_speaker(var))
