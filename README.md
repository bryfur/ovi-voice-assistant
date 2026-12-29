# Ovi — Open Voice Assistant

A standalone AI voice assistant that connects directly to ESPHome devices over WiFi or BLE. No Home Assistant required. One Go binary plus the sherpa-onnx runtime.

Handles the full voice pipeline: wake word detection (on-device) → speech-to-text → AI agent → text-to-speech, with audio streamed back to the device speaker.

## How it works

```
ESPHome Device (wake word) ──► mic audio over WiFi/BLE ──► Ovi Server
                                                              │
                                                        STT (Nemotron / Whisper)
                                                              │
                                                        Agent (OpenAI SDK, tool calling)
                                                              │
                                                        TTS (Kokoro / Piper)
                                                              │
ESPHome Device (speaker)   ◄── encoded audio ◄───────────────┘
```

- **STT**: [Nemotron Speech 600M](https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b) streaming (default) or Whisper, both local via [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx). Silero VAD decides when you stopped talking.
- **Agent**: the official OpenAI Go SDK against any OpenAI-compatible endpoint (OpenAI, ollama, vLLM, LM Studio, …). Supports MCP tools and sub-agents.
- **TTS**: [Kokoro](https://huggingface.co/hexgrad/Kokoro-82M) 82M (default), [Supertonic 3](https://github.com/supertone-inc/supertonic) (31 languages), [Pocket TTS](https://github.com/kyutai-labs/pocket-tts) (clones a voice from a few seconds of audio; its ONNX export is licensed for non-commercial use) or [Piper](https://github.com/rhasspy/piper) voices, all local via sherpa-onnx.
- **Transport**: WiFi (plain TCP) or BLE (GATT). Audio codecs: PCM, LC3, Opus.
- **Music**: YouTube Music, plus Spotify and Apple Music through a browser window. Plays at 48 kHz stereo (LC3 at 64 kbps per channel, Opus at 128 kbps) while voice stays at 24 kHz mono. Multi-room synchronized playback; music pauses for a wake word and resumes when the answer is done.
- **Automations**: Cron-based proactive announcements.

## Supported devices

| Device | Transport | Codec | Notes |
|--------|-----------|-------|-------|
| [Voice Preview Edition](https://www.home-assistant.io/voice-pe/) | WiFi, BLE | LC3 | 12-LED ring, rotary volume, mute switch |
| [M5Stack ATOM Echo](https://shop.m5stack.com/products/atom-echo-smart-speaker-dev-kit) | WiFi | PCM | Shared audio bus, single LED |
| [ESP32-S3-BOX-3](https://www.espressif.com/en/dev-board/esp32-s3-box-3) | WiFi | LC3 | Dual mics, ES8311 DAC |
| [Elecrow CrowPanel 9"](https://www.elecrow.com/crowpanel-advance-9-0-hmi-esp32-p4-ai-display.html) | WiFi | LC3 | ESP32-P4 + C6, touchscreen |
| [Elecrow CrowPanel Advance 5"](https://www.elecrow.com/crowpanel-advance-5-0-hmi-esp32-s3-ai-display.html) | WiFi | LC3 | ESP32-S3, touchscreen |
| [Waveshare P4 Touch LCD 7B](https://www.waveshare.com/wiki/ESP32-P4-WIFI6-Touch-LCD-7B) | WiFi | LC3 | ESP32-P4 + C6, dual mics, touchscreen with Ovi's own 60 Hz screens (`ovi_ui`) |

## Requirements

- Go 1.26+ and a C compiler (cgo); no audio libraries to install, LC3 is compiled in and Opus is pure Go
- For music: `yt-dlp` and `ffmpeg` (YouTube Music); Chromium for Spotify / Apple Music
- An ESPHome-compatible device (see above) and an OpenAI-compatible LLM endpoint
- [ESPHome](https://esphome.io) only if you flash firmware with `ovi --flash`

sherpa-onnx ships prebuilt as part of the Go module (the only native library at run time); speech models download into `~/.cache/ovi/models` on first use (Nemotron ~460 MB, Kokoro ~350 MB, Supertonic ~130 MB, Pocket ~100 MB, Piper voices ~70 MB).

## Quick start

### 1. Build

```bash
go install ./cmd/ovi
```

The binary links two shared libraries from the Go module cache (`libsherpa-onnx-c-api.so`, `libonnxruntime.so`). To run it elsewhere, copy them from `$(go env GOMODCACHE)/github.com/k2-fsa/sherpa-onnx-go-linux@*/lib/<arch>/` next to the binary and set `LD_LIBRARY_PATH` (or `DYLD_LIBRARY_PATH` on macOS).

### 2. Flash a device

Edit `esphome/secrets.yaml` with your WiFi credentials, then:

```bash
esphome run esphome/voice-pe.yaml
```

Or use the guided flow, which also writes `secrets.yaml` and adds the device to your config:

```bash
ovi --flash
```

### 3. Configure

On first run, Ovi launches an interactive setup wizard for LLM, STT, TTS, devices, codec and music services:

```bash
ovi
```

It saves to `~/.ovi/config.yaml`; re-run anytime with `ovi --setup` or edit the file:

```yaml
llm:
  base_url: http://localhost:11434/v1   # ollama, LM Studio, ...
  model: llama3.2
  reasoning: false                      # ask thinking models to skip the thinking phase

stt:
  provider: nemotron         # nemotron | whisper
  model: 560ms               # nemotron chunk: 80ms | 160ms | 560ms | 1120ms
  live: 80ms                 # nemotron: a second, quicker chunk that shows your words on the screen as you talk (~500 MB more); leave out for none
  final: http://127.0.0.1:8001/v1  # a larger model that writes the final transcript, on any OpenAI-compatible server (Cohere Transcribe 2 on vLLM: ~70 ms on a DGX Spark, 5 GB); without an answer in 1.5 s the streaming one's stands
                             # whisper: tiny.en | base.en | small.en | medium.en | turbo | distil-large-v3
  silence: 0.75              # seconds of silence that end your turn; lower = snappier, higher = tolerates pauses

tts:
  provider: kokoro           # kokoro | supertonic | pocket | piper
  model: af_heart            # kokoro voice; pocket: bria, loona or a wav file to clone; piper: en_US-lessac-medium
  speed: 1.0

devices: voice-pe-XXXX.local

transport:
  codec: lc3                 # lc3 | opus | pcm

music:
  services: [spotify]        # optional browser services; youtube always works
```

### 4. Run

```bash
ovi                          # devices from config
ovi voice-pe-XXXX.local      # or pass devices
ovi --scan                   # discover devices on the network
ovi --transport ble          # single BLE device
```

## Configuration layers

Later sources override earlier ones:

1. `~/.ovi/config.yaml`
2. `.env` in the working directory
3. Environment variables — `OVI_` prefix, `__` for nesting: `OVI_LLM__MODEL=gpt-4o-mini`, `OVI_STT__PROVIDER=whisper`, `OVI_MUSIC__SERVICES=spotify,apple`
4. CLI flags — `ovi --llm-model gpt-4o --transport-codec opus --stt-model base.en` (any `section.key` as `--section-key`)

`--debug` logs pipeline timing including a one-line summary per LLM request; `--verbose` additionally logs every streamed LLM chunk with its raw delta, which is how to see whether a model is thinking before it answers.

| Path | Contents |
|---|---|
| `~/.ovi/config.yaml` | Configuration |
| `~/.ovi/automations.json` | Scheduled automations |
| `~/.cache/ovi/models/` | Speech models |
| `~/.config/ovi/` | Browser profiles for Spotify / Apple Music |

## Encryption

```bash
ovi --gen-key
```

writes an `api_encryption_key` to `esphome/secrets.yaml`. The device YAMLs use it for ESPHome's native API (the ESPHome dashboard and OTA tooling). Ovi's own link on port 6055 is not encrypted yet; a key given as `host:port:KEY` is accepted and ignored.

## Screens

Panels with the `ovi_ui` component (1024x600, ESP32-P4) show a clock with the weather, the conversation as it happens, music with its cover, timers, the forecast, a live stock market and settings. The model also lays out screens of its own with `show_ui`: recipes, comparisons, plans, quizzes, with buttons that go back to it when tapped. Recipes are cooked step by step; quizzes, stories and instructions are pages the model makes at once. Going through them ("next step", tapping an answer) does not wait for the model. Alarms, reminders and timers are kept in `~/.ovi/clock-<device>.json` and outlive a restart. The panel's ESPHome action `show` takes the same messages, for Home Assistant. Everything comes from the server over the voice link, as JSON in `UI` events (`0x0D`) and RGB565 pixels in `PICTURE` events (`0x0E`).

```yaml
home:
  place: New York        # shown with the weather
  latitude: 40.71
  longitude: -74.01
  celsius: false
  stocks: [NVDA, AAPL]   # up to 18
llm:
  thinking: 400          # most tokens a thinking model may think (vLLM)
```

Weather is from open-meteo.com, stock prices from CNBC and Yahoo Finance's web sites, news from Google News, facts from Wikipedia. None needs a key; the stock and news sources are not official APIs.

## Agent tools

34 built-in tools: alarms and reminders (repeating, with snooze), recipes with step-by-step cooking, weather, stocks, news, Wikipedia (`look_up`), web pages (`read_page`), lists, volume and brightness (`set_device`), screens (`show_screen`, `show_ui`), timers (`set_timer`, `check_timer`, `cancel_timer`), `get_current_time`, `calculate`, `unit_convert`, `roll_dice`, `random_number`, `flip_coin`, music (`play_music` with a `service` of youtube / spotify / apple, `pause_music`, `resume_music`, `skip_track`, `stop_music`, `now_playing`) and automations (`create_automation`, `list_automations`, `delete_automation`, `toggle_automation`). Add more through MCP servers (`llm.mcp_servers`) and sub-agents (`llm.agents`); see `mcp.json` and `agents.json`.

## Latency

Everything streams: mic audio is decoded while you talk, the transcript is ready as soon as the VAD closes your turn, LLM tokens are spoken chunk by chunk, and encoded audio is paced to the device 300 ms ahead of playback. After you stop talking the fixed costs are the `stt.silence` window, the LLM's first tokens, and synthesis of the first chunk. Thinking models spend their whole reasoning phase before the first spoken word; set `llm.reasoning: false` to ask them not to (sent as `reasoning_effort: none`, plus `enable_thinking: false` / `think: false` for local servers; some LM Studio builds only honour the per-model UI toggle). The first chunk ends at the first clause boundary so speech starts before the model finishes its first sentence.

Time to first audio, measured with the process pinned to four 3.7 GHz cores of a Core Ultra 9 388H (a sandboxed dev shell; the full chip is faster, ARM boards slower):

| Engine | 1 word | 12 words | 31 words | Notes |
|---|---|---|---|---|
| Kokoro fp32 | 0.21 s | 0.62 s | 1.35 s | default; the int8 pack is three times slower on x86 |
| Pocket TTS int8 | 0.49 s | 1.0 s | 1.5 s | streams within a sentence; voice cloning |
| Supertonic 3 int8 | 0.69 s | 1.1 s | 2.1 s | sherpa ships it only as int8, well below its published fp32 speed |
| Piper medium | | 0.1 s | | fastest, least natural |

Re-measure on your own hardware with `OVI_TEST_MODELS=1 go test ./internal/speech/tts/ -run Latency -v` (and `OVI_TEST_PIPER=1` for Piper).

## Device features

- On-device wake word detection (microWakeWord) and a "stop" wake word
- LED state feedback, volume control, hardware mute
- Conversation follow-up (`[LISTEN]` token)
- Multi-device wake word arbitration (closest device wins)
- Synchronized multi-room music (NTP-based)

## Development

```bash
go build ./... && go vet ./... && gofmt -l internal cmd     # lint
go test ./...                                                # unit tests, no network or models
OVI_TEST_MODELS=1 go test ./internal/speech/... -run 'Real|Latency' # real Kokoro, Supertonic, Pocket, Silero (~600 MB)
OVI_TEST_NEMOTRON=1 go test ./internal/speech/stt/ -run Nemotron # real Nemotron (460 MB download)
```

## Project structure

```
cmd/ovi/              CLI flags and the serving loop
internal/
    config/           Layered settings
    device/           Wire events, WiFi + BLE transports, the paced encoding speaker
        codec/        PCM, LC3 (liblc3 compiled in via cgo), Opus (pure Go)
    speech/
        models/       sherpa-onnx model pack downloads
        stt/          Silero VAD listen loop, Nemotron (streaming), Whisper (offline)
        tts/          Kokoro + Piper, sentence streaming, resampling
    agent/            OpenAI SDK tool-calling loop, built-in tools, sub-agents
        mcp/          MCP stdio client
        scheduler/    Cron automations
    music/            Multi-room player, YouTube service (yt-dlp + ffmpeg)
        browser/      Spotify / Apple Music via Chromium tab capture
    pipeline/         STT → Agent → TTS per utterance, per-device connection, wake arbitration
    cli/              Prompts, mDNS discovery, config-file editing, ESPHome flashing, setup wizard
esphome/              Device firmware: custom components and per-device YAMLs
```
