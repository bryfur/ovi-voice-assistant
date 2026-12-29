#!/bin/bash
# Tests Ovi: test.sh [--device HOST] [--llm URL]
#
# Always, in seconds and without models or devices:
#   server   go vet and all Go tests with the race detector; among them the whole
#            server against a pretend panel over TCP (internal/pipeline/panel_*_test.go)
#   ui       the panel's screens on a PC, with a pretend finger (esphome/tests/ui)
# When asked for, under a minute each:
#   --device HOST   a real panel over the network (esphome/tests/device.py)
#   --llm URL       what a real model does with the tools (internal/agent/live_test.go)
cd "$(dirname "$0")" || exit 1
while [ $# -gt 0 ]; do case $1 in --device) device=$2; shift 2;; --llm) llm=$2; shift 2;; *) sed -n '2,11s/^# \?//p' "$0"; exit 2;; esac; done
out=$(mktemp -d); trap 'rm -rf "$out"' EXIT; names=(); pids=()
start() { local name=$1; shift; "$@" > "$out/$name" 2>&1 & names+=("$name"); pids+=($!); }
server() { unformatted=$(gofmt -l cmd internal); [ -z "$unformatted" ] || { echo "not formatted: $unformatted"; return 1; }; go vet ./... && go test -race ./...; }
start server server
start ui esphome/tests/ui/run.sh
[ -n "$device" ] && start device ${PYTHON:-uv run --quiet --with aioesphomeapi python} esphome/tests/device.py "$device"
[ -n "$llm" ] && start llm env OVI_TEST_LLM="$llm" go test ./internal/agent -count=1 -run TestLive -v
bad=0
for i in "${!pids[@]}"; do
  if wait "${pids[$i]}"; then echo "ok    ${names[$i]}  $(grep -hE '^(ok:|live:)' "$out/${names[$i]}" | tail -1)"
  else bad=1; echo "FAIL  ${names[$i]}"; grep -vE '^time=|^20[0-9]{2}/|^ok |no test files' "$out/${names[$i]}" | tail -60; fi
done
exit $bad
