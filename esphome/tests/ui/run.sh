#!/bin/bash
# The panel's UI on a PC: every screen, touch and message, with the memory
# checks of the compiler on.  run.sh [part of a test's name]
#
# Needs g++ and a python with freetype-py ($PYTHON, or uv); fonts and
# ArduinoJson are fetched once.  What is built stays in ~/.cache/ovi-ui-tests.
set -e
here=$(cd "$(dirname "$0")" && pwd); ui=$here/../../components/ovi_ui; cache=${CACHE:-$HOME/.cache/ovi-ui-tests}
mkdir -p "$cache"; cd "$cache"
[ -s ArduinoJson.h ] || curl -sSfL -o ArduinoJson.h https://github.com/bblanchon/ArduinoJson/releases/download/v7.4.2/ArduinoJson-v7.4.2.h
python=${PYTHON:-uv run --quiet --with freetype-py python}
if [ ! -s assets.bin ] || [ "$ui/bake.py" -nt assets.bin ] || [ "$ui/icons.h" -nt assets.bin ]; then
  $python - "$ui" <<'P'
import re, sys, urllib.request
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, sys.argv[1])
import bake

def ttf(weight):
    path = Path(f"saira-{weight}.ttf")
    if not path.exists():
        request = urllib.request.Request(f"https://fonts.googleapis.com/css2?family=Saira+Condensed:wght@{weight}", headers={"User-Agent": "x"})
        css = urllib.request.urlopen(request).read().decode()
        path.write_bytes(urllib.request.urlopen(re.search(r"https://[^)]*\.ttf", css)[0]).read())
    return path

Path("assets.bin").write_bytes(bake.bake(ttf, Path(sys.argv[1]) / "Phosphor-Light.ttf", Path(sys.argv[1])))
P
fi
flags="-std=c++20 -O1 -g -Wall -Wno-parentheses -Wno-maybe-uninitialized -DOVI_RIG -fsanitize=address,undefined -fno-sanitize-recover=undefined -I$ui -isystem $cache"
sources=$(ls "$ui"/*.cpp "$here"/*.cpp | grep -vE '/(panel|ovi_ui|networks)\.cpp$')  # those need the device
newest=$(ls -t "$ui"/*.h "$here"/*.h "$here/run.sh" | head -1)
pids=() objects=()
for source in $sources; do
  object=$(basename "$source" .cpp).o; objects+=("$object")
  if [ ! -s "$object" ] || [ "$source" -nt "$object" ] || [ "$newest" -nt "$object" ]; then rm -f "$object"; g++ $flags -c "$source" -o "$object" & pids+=($!); fi
done
for pid in "${pids[@]}"; do wait "$pid"; done
g++ -fsanitize=address,undefined "${objects[@]}" -o ui-tests
ASAN_OPTIONS=detect_leaks=0 ./ui-tests assets.bin "$1"
