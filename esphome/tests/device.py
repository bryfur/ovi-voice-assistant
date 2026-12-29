#!/usr/bin/env python3
"""Checks a real panel over the network, in about 40 seconds: every screen opens and draws fast
enough, memory lasts, the microphones deliver, and nothing crashes. It shows on the panel but
makes no sound and changes nothing.

  uv run --with aioesphomeapi esphome/tests/device.py HOST

The key is api_encryption_key in esphome/secrets.yaml."""

import asyncio, json, re, sys, time
from pathlib import Path

from aioesphomeapi import APIClient, LogLevel

SCREENS = ["Home", "Weather", "Stocks", "Music", "Timers", "Alarms", "Settings"]
PARTS = [
    [{"type": "row", "gap": 40, "items": [{"type": "icon", "name": "rabbit", "size": "giant", "color": "sky"}, {"type": "column", "items": [{"type": "text", "text": "A page of a story, with a picture beside it.", "size": "title"}]}]},
     {"type": "row", "items": [{"type": "button", "text": "Back", "tap": "x"}, {"type": "button", "text": "Next", "icon": "next", "tap": "x"}]}],
    [{"type": "balls", "items": [{"text": n, "value": v, "label": f"{v:,} km", "color": c} for n, v, c in [("Mars", 6779, "coral"), ("Earth", 12742, "sky"), ("Saturn", 116460, "amber"), ("Jupiter", 139820, "soft")]]}],
    [{"type": "timeline", "items": [{"when": f"{h} AM", "text": "Something to do", "detail": "With a line that says more about it."} for h in range(7, 12)]}],
    [{"type": "table", "rows": [["", "One", "Two"]] + [[f"Aspect {i}", "This much", "That much"] for i in range(6)]}, {"type": "chart", "values": [3, 1, 4, 1, 5, 9, 2, 6]}],
]
LIMITS = {"a frame on average": 45, "the longest frame": 400}  # ms
RAM, SAMPLES = 90, 15500  # kB of internal RAM that must stay free; samples a second from the microphones


async def main(host: str) -> int:
    secrets = Path(__file__).parent.parent / "secrets.yaml"
    key = re.search(r'^api_encryption_key:\s*"?([^"\s]+)', secrets.read_text(), re.M)[1]
    lines, dropped, bad = [], [], []
    client = APIClient(host, 6053, None, noise_psk=key)

    async def gone(expected):
        if not expected:
            dropped.append(time.time())

    start = time.time()
    await asyncio.wait_for(client.connect(on_stop=gone, login=True), 15)
    info = await client.device_info()
    client.subscribe_logs(lambda m: lines.append(re.sub(r"\x1b\[[0-9;]*m", "", m.message.decode(errors="replace"))), log_level=LogLevel.LOG_LEVEL_DEBUG, dump_config=True)
    entities, actions = await client.list_entities_services()
    buttons = {e.name: e.key for e in entities if type(e).__name__ == "ButtonInfo"}
    show = next((a for a in actions if a.name == "show"), None)
    bad += [f"no button {name}" for name in SCREENS if name not in buttons]
    print(f"{info.name}, built {info.compilation_time or getattr(info, 'build_time', '')}")
    for name in SCREENS:
        if name in buttons:
            client.button_command(buttons[name])
            await asyncio.sleep(2.6)
    for body in PARTS if show else []:
        sent = client.execute_service(show, {"message": json.dumps({"t": "canvas", "ui": {"title": "Test", "accent": "mint", "body": body}})})
        if asyncio.iscoroutine(sent):
            await sent
        await asyncio.sleep(3)
    if "Home" in buttons:
        client.button_command(buttons["Home"])
    await asyncio.sleep(6)
    if not dropped:
        await client.disconnect()

    text = "\n".join(lines)
    frames = re.findall(r"(\w+): ([\d.]+) frames/s, ([\d.]+) ms each .*?longest ([\d.]+) ms.*?least (\d+) kB", text)
    audio = [int(n) for n in re.findall(r"gave (\d+) samples/s", text)]
    for screen, _, each, longest, _ in frames:
        for (what, limit), value in zip(LIMITS.items(), (float(each), float(longest))):
            if value > limit:
                bad.append(f"{what} on {screen} took {value:.0f} ms, over {limit}")
    if not frames:
        bad.append("nothing was drawn")
    elif (least := min(int(f[4]) for f in frames)) < RAM:
        bad.append(f"only {least} kB of internal RAM were left")
    if not audio or min(audio) < SAMPLES:
        bad.append(f"the microphones gave {min(audio, default=0)} samples a second")
    if dropped:
        bad.append(f"it dropped the connection after {dropped[0] - start:.0f} s: a crash?")
    if re.search(r"CRASH DETECTED|Guru Meditation|abort\(\)", text):
        bad.append("it has crashed: see its log")
    for line in lines:
        if re.search(r"\[E\]", line) and "psa_crypto" not in line:
            bad.append("error in its log: " + line[:150])
    for b in bad:
        print("---", b)
    if frames:
        print(f"{'FAIL' if bad else 'ok'}: slowest screen {max(float(f[2]) for f in frames):.0f} ms a frame, {min(int(f[4]) for f in frames)} kB RAM free at least, {min(audio, default=0)} samples/s, {time.time() - start:.0f} s")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main(sys.argv[1])))
