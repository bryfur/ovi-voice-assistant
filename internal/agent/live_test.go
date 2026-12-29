package agent

import (
	"cmp"
	"context"
	"encoding/json"
	"fmt"
	"os"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/bryfur/ovi-voice-assistant/internal/config"
	"github.com/bryfur/ovi-voice-assistant/internal/device"
	"github.com/bryfur/ovi-voice-assistant/internal/ui"
)

// What a real model does with the tools, judged by what has happened and not
// by what it says:
//
//	OVI_TEST_LLM=http://127.0.0.1:8000/v1 go test ./internal/agent -run Live -v
//
// All conversations run at once. A model has bad moments, so each may be
// tried twice; one that needed it is reported.

// home is a device in a conversation, and what it has seen.
type home struct {
	*Env
	mu    sync.Mutex
	raw   []byte
	shown []map[string]any
	said  string
}

func (h *home) has(kind string, parts ...string) bool {
	h.mu.Lock()
	defer h.mu.Unlock()
	for _, m := range h.shown {
		b, _ := json.Marshal(m)
		ok := m["t"] == kind
		for _, p := range parts {
			ok = ok && strings.Contains(string(b), p)
		}
		if ok {
			return true
		}
	}
	return false
}

func (h *home) says(any ...string) bool {
	for _, s := range any {
		if strings.Contains(strings.ToLower(h.said), strings.ToLower(s)) {
			return true
		}
	}
	return false
}

func (h *home) timer(d time.Duration) bool {
	t := h.Timers()
	return len(t) == 1 && t[0].Total == d
}

func (h *home) alarm(hour, minute, days int) bool {
	a := h.Alarms()
	return len(a) == 1 && a[0].Hour == hour && a[0].Minute == minute && len(a[0].Days) == days
}

type step struct {
	say  string
	good func(h *home) bool
}

var live = [][]step{
	{{"Set a timer for five minutes", func(h *home) bool { return h.timer(5 * time.Minute) }},
		{"Cancel the timer", func(h *home) bool { return len(h.Timers()) == 0 }}},
	{{"Set a timer", func(h *home) bool { return len(h.Timers()) == 0 && h.says("?") }},
		{"Ten minutes", func(h *home) bool { return h.timer(10 * time.Minute) }}},
	{{"Wake me up at seven every weekday", func(h *home) bool { return h.alarm(7, 0, 5) }},
		{"Cancel my alarm", func(h *home) bool { return len(h.Alarms()) == 0 }}},
	{{"Set an alarm for six fifteen on Saturday", func(h *home) bool { return h.alarm(6, 15, 0) && h.Alarms()[0].Due.Weekday() == time.Saturday }}},
	{{"Remind me tomorrow at five to call the bank", func(h *home) bool {
		return h.alarm(17, 0, 0) && h.Alarms()[0].Reminder && strings.Contains(strings.ToLower(h.Alarms()[0].Label), "bank")
	}}},
	{{"Louder", func(h *home) bool { return h.has("set", `"volume"`, "65") || h.has("set", `"volume"`, "85") }},
		{"Set the volume to thirty percent", func(h *home) bool { return h.has("set", `"volume"`, "30") }}},
	{{"Turn off the screen", func(h *home) bool { return h.has("set", `"screen"`) }}},
	{{"Show my alarms", func(h *home) bool { return h.has("show", "alarms") }}},
	{{"How do I make pancakes?", func(h *home) bool { return h.has("canvas", "Ingredients", "Start cooking") }},
		{"Start cooking", func(h *home) bool { return h.has("canvas", "Step 1 of") }}},
	{{"Show me the planets by size", func(h *home) bool {
		return h.has("canvas", "Jupiter", "Mercury") && (h.has("canvas", `"balls"`) || h.has("canvas", `"bars"`))
	}},
		{"Which one is the biggest?", func(h *home) bool { return h.says("Jupiter") }}},
	{{"Quiz me about space", func(h *home) bool { return h.has("canvas", `"choose 0"`, `"choose 1"`) }},
		{"a", func(h *home) bool { return h.says("right", "yes", "correct", "that's it", "not quite") }}},
	{{"Compare tea and coffee", func(h *home) bool { return h.has("canvas", `"table"`) }}},
	{{"Plan me a day trip to Boston", func(h *home) bool { return h.has("canvas", `"timeline"`) }}},
	{{"Tell me a bedtime story", func(h *home) bool { _, goesOn := h.Continue(); return h.has("canvas", `"giant"`) && goesOn }}},
	{{"What is eighteen percent of two hundred and forty?", func(h *home) bool { return h.says("43.2", "forty-three point two", "forty three point two") }}},
	{{"What is the capital of Australia?", func(h *home) bool { return h.says("Canberra") }},
		{"What did I just ask you?", func(h *home) bool { return h.says("Australia", "capital") }}},
	{{"What can you do?", func(h *home) bool { return h.has("canvas", "Try saying") }}},
}

func TestLive(t *testing.T) {
	url := os.Getenv("OVI_TEST_LLM")
	if url == "" {
		t.Skip("set OVI_TEST_LLM to the address of a model")
	}
	a := New(config.LLMConfig{BaseURL: url, APIKey: cmp.Or(os.Getenv("OVI_TEST_KEY"), "local"), Model: cmp.Or(os.Getenv("OVI_TEST_MODEL"), "nemotron-cascade-3"), Reasoning: true, Thinking: 400, Instructions: config.DefaultInstructions})
	if err := a.Load(); err != nil {
		t.Fatal(err)
	}
	var mu sync.Mutex
	var slow time.Duration
	var total time.Duration
	n, again := 0, 0
	t.Run("all", func(t *testing.T) {
		for _, talk := range live {
			t.Run(talk[0].say, func(t *testing.T) {
				t.Parallel()
				first := converse(a, talk, func(d time.Duration) {
					mu.Lock()
					defer mu.Unlock()
					total, slow, n = total+d, max(slow, d), n+1
				})
				if first == "" {
					return
				}
				mu.Lock()
				again++
				mu.Unlock()
				if second := converse(a, talk, func(time.Duration) {}); second != "" {
					t.Errorf("twice:\n  %s\n  %s", first, second)
				} else {
					t.Logf("needed a second try: %s", first)
				}
			})
		}
	})
	fmt.Printf("live: %d conversations, %d needed a second try; first word after %.1f s on average, %.1f s at most (with all of them at once)\n",
		len(live), again, total.Seconds()/float64(max(n, 1)), slow.Seconds())
}

// converse goes through a conversation; it returns what went wrong.
func converse(a *Assistant, talk []step, took func(time.Duration)) string {
	ctx, cancel := context.WithTimeout(context.Background(), 90*time.Second)
	defer cancel()
	h := &home{Env: &Env{}}
	h.SetLevel("volume", 50)
	h.Screen = ui.New(func(e device.Event, b []byte) error {
		h.mu.Lock()
		defer h.mu.Unlock()
		if e != device.EventUI {
			return nil
		}
		if h.raw = append(h.raw, b[1:]...); b[0] == 0 {
			var m map[string]any
			_ = json.Unmarshal(h.raw, &m)
			h.shown, h.raw = append(h.shown, m), nil
		}
		return nil
	})
	defer func() {
		for _, t := range h.Timers() {
			h.CancelTimer(t.Label)
		}
		for _, x := range h.Alarms() {
			h.CancelAlarm(x.ID)
		}
	}()
	for _, s := range talk {
		h.Resume()
		h.mu.Lock()
		h.shown = nil
		h.mu.Unlock()
		start, first := time.Now(), time.Duration(0)
		h.said = ""
		err := a.Run(ctx, s.say, h.Env, func(tok string) {
			if first == 0 {
				first = time.Since(start)
			}
			h.said += tok
		})
		took(first)
		switch {
		case err != nil:
			return fmt.Sprintf("%q: %v", s.say, err)
		case strings.TrimSpace(h.said) == "":
			return fmt.Sprintf("%q was answered with silence", s.say)
		case strings.Contains(h.said, failureMessage), strings.Contains(h.said, "The user"), strings.Contains(h.said, `{"`):
			return fmt.Sprintf("%q was answered with nonsense: %.200s", s.say, h.said)
		case !s.good(h):
			b, _ := json.Marshal(h.shown)
			return fmt.Sprintf("%q did not do it. It said %q; timers %d, alarms %v; the screen got %.400s", s.say, truncate(h.said, 160), len(h.Timers()), h.Alarms(), b)
		}
	}
	return ""
}
