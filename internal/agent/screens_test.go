package agent

import (
	"context"
	"encoding/json"
	"strings"
	"testing"

	"github.com/bryfur/ovi-voice-assistant/internal/config"
	"github.com/bryfur/ovi-voice-assistant/internal/device"
	"github.com/bryfur/ovi-voice-assistant/internal/ui"
)

// panel runs requests against scripted answers of the model.
func panel(t *testing.T, turns ...turn) (*fakeOpenAI, *Env, func(string) string) {
	t.Helper()
	f := newFakeOpenAI(t, turns...)
	a := New(config.LLMConfig{BaseURL: f.URL, APIKey: "x", Model: "m", Reasoning: true})
	if err := a.Load(); err != nil {
		t.Fatal(err)
	}
	env := &Env{}
	return f, env, func(text string) string {
		var said strings.Builder
		if err := a.Run(context.Background(), text, env, func(s string) { said.WriteString(s) }); err != nil {
			t.Fatal(err)
		}
		return strings.TrimSpace(said.String())
	}
}

func TestCookingGoesOnWithoutTheModel(t *testing.T) {
	f, env, ask := panel(t,
		turn{calls: []fakeCall{{"1", "show_recipe", `{"name": "toast", "aloud": "Toast it is.", "ingredients": ["bread"], "steps": ["Toast"]}`}}},
		turn{calls: []fakeCall{{"2", "show_recipe", `{"name": "toast", "ingredients": ["2 slices bread", "- butter"], "steps": ["1. Toast the bread for 2 to 3 minutes.", "Butter it."]}`}}})

	for _, c := range [][2]string{
		{"How do I make toast?", "Toast it is."}, // the first try lacks steps, and is mended silently
		{"Start cooking.", "First: Toast the bread for 2 to 3 minutes."},
		{"set a timer for that", "3 minutes, starting now."},
		{"Next!", "Butter it."},
		{"go back", "First: Toast the bread for 2 to 3 minutes."},
		{Tapped("cook 1", "Next step"), "Butter it."},
		{"okay next", "That's it. Enjoy your toast!"},
	} {
		if got := ask(c[0]); got != c[1] {
			t.Errorf("%q: %q", c[0], got)
		}
	}
	if timers := env.Timers(); len(timers) != 1 || timers[0].Label != "step 1" || len(f.Reqs) != 2 {
		t.Errorf("timers %v, %d requests", timers, len(f.Reqs))
	}
	env.CancelTimer("step 1")
}

func withScreen(env *Env, last *map[string]any) {
	var raw []byte
	env.Screen = ui.New(func(_ device.Event, b []byte) error {
		if raw = append(raw, b[1:]...); b[0] == 0 {
			var m map[string]any
			if json.Unmarshal(raw, &m) == nil && m["t"] == "canvas" {
				*last = m["ui"].(map[string]any)
			}
			raw = nil
		}
		return nil
	})
}

func TestQuizKeepsTheScore(t *testing.T) {
	_, env, ask := panel(t, turn{calls: []fakeCall{{"1", "show_ui", `{"aloud": "Space it is.", "title": "Space", "pages": [
		{"aloud": "The largest planet?", "body": [{"type": "text", "text": "The largest planet?"}, {"type": "choices", "items": ["Mars", "Jupiter"], "answer": "jupiter", "why": "It is huge."}]},
		{"aloud": "The nearest star?", "body": "[{\"type\": \"choices\", \"items\": [\"The Sun\", \"Sirius\"], \"answer\": \"The Sun\", \"why\": \"Of course.\"}]"}]}`}}})
	var shown map[string]any
	withScreen(env, &shown)

	for _, c := range [][2]string{
		{"Quiz me about space", "Space it is.\nThe largest planet?"},
		{"I think it's Jupiter.", "Right! It is huge."},
		{"next question", "The nearest star?"},
		{"option b", "Not quite. It's The Sun. Of course."},
		{Tapped("page 2", "Finish"), "You got 1 out of 2. Well done!"},
	} {
		if got := ask(c[0]); got != c[1] {
			t.Errorf("%q: %q", c[0], got)
		}
	}
	if s, _ := json.Marshal(shown); !strings.Contains(string(s), "1 / 2") {
		t.Errorf("%s", s)
	}
}

func TestStoryTurnsItsPages(t *testing.T) {
	page := `{"aloud": "%s", "body": [{"type": "picture", "name": "star", "text": "%s"}]}`
	_, env, ask := panel(t, turn{calls: []fakeCall{{"1", "show_ui", `{"aloud": "Once upon a time.", "auto": true, "title": "The star", "pages": [` +
		strings.ReplaceAll(page, "%s", "One.") + "," + strings.ReplaceAll(page, "%s", "Two.") + `]}`}}})
	var shown map[string]any
	withScreen(env, &shown)

	said := []string{ask("Tell me a story")}
	for next, ok := env.Continue(); ok; next, ok = env.Continue() {
		said = append(said, ask(next))
	}
	again := ask(Tapped("page 0", "Again"))
	env.Interrupt()
	_, goesOn := env.Continue()

	if got := strings.Join(said, "|"); got != "Once upon a time.\nOne.|Two.|The end." || again != "One." || goesOn {
		t.Fatalf("%q, %q, %v", got, again, goesOn)
	}
}

func TestSimplePartsAreMadeOfHandyOnes(t *testing.T) {
	_, env, ask := panel(t, turn{calls: []fakeCall{{"1", "show_ui", `{"aloud": "By size.", "title": "Planets", "body": [
		{"type": "scale", "kind": "balls", "unit": "km", "items": [{"name": "earth", "value": 12742}, {"name": "Mars", "value": "6779"}]}, {"type": "button", "text": "Tea", "timer": 3}]}`}}})
	var shown map[string]any
	withScreen(env, &shown)

	said, tapped := ask("Show me the planets"), ask(Tapped("timer 180 Tea", "Tea"))
	s, _ := json.Marshal(shown)
	timers := env.Timers()
	env.CancelTimer("tea")

	if said != "By size." || !strings.Contains(string(s), `"label":"12,742 km"`) || !strings.Contains(string(s), `"type":"balls"`) || !strings.Contains(string(s), `"timer 180 Tea"`) {
		t.Fatalf("%q %s", said, s)
	}
	if tapped != "3 minutes, starting now." || len(timers) != 1 || timers[0].Label != "tea" {
		t.Fatalf("%q %v", tapped, timers)
	}
}

func TestFigures(t *testing.T) {
	for want, c := range map[string]struct {
		v    float64
		unit string
	}{"142,984 km": {142984, "km"}, "$1.2 billion": {1.2e9, "$"}, "8.8 m": {8.848, "m"}, "12%": {12, "%"}, "331 million": {331e6, ""}, "999": {999, ""}} {
		if got := figure(c.v, c.unit); got != want {
			t.Errorf("%q, not %q", got, want)
		}
	}
}

func TestPointsWithoutTheirPartAreWrapped(t *testing.T) {
	_, env, ask := panel(t, turn{calls: []fakeCall{{"1", "show_ui", `{"aloud": "The day.", "title": "Trip", "body": [{"type": "text", "text": "Boston", "size": "huge"},
		{"when": "9 AM", "text": "Go", "detail": "Early."}, {"type": "text", "when": "Noon", "text": "Eat"}, {"text": "Alone", "detail": "x"}, ["", "Tea"], ["Caffeine", "Some"]]}`}}})
	var shown map[string]any
	withScreen(env, &shown)

	ask("Where shall we go in Boston")
	s, _ := json.Marshal(shown)

	if strings.Count(string(s), `"type":"timeline"`) != 1 || strings.Count(string(s), `"rows":[["","Tea"],["Caffeine","Some"]]`) != 1 || !strings.Contains(string(s), `"when":"Noon"`) || !strings.Contains(string(s), "Alone") {
		t.Fatalf("%s", s)
	}
}

func TestStoryNeedsPages(t *testing.T) {
	page := `{"aloud": "One.", "body": [{"type": "picture", "name": "star", "text": "One."}]}`
	f, env, ask := panel(t,
		turn{calls: []fakeCall{{"1", "show_ui", `{"title": "A tale", "body": [{"type": "text", "text": "Once upon a time there was all of it at once."}]}`}}},
		turn{calls: []fakeCall{{"2", "show_ui", `{"aloud": "Once.", "title": "A tale", "pages": [` + page + `, ` + page + `]}`}}})
	var shown map[string]any
	withScreen(env, &shown)

	said := ask("Tell me a bedtime story")
	_, goesOn := env.Continue()

	if said != "Once.\nOne." || !goesOn || len(f.Reqs) != 2 {
		t.Fatalf("%q %v %d", said, goesOn, len(f.Reqs))
	}
}
