package agent

import (
	"context"
	"strings"
	"testing"

	"github.com/bryfur/ovi-voice-assistant/internal/config"
)

func TestCapital(t *testing.T) {
	for in, want := range map[string]string{"milk": "Milk", "élan": "Élan", "iPhone": "iPhone", "ß": "ß", "x": "X", "": "", "日本": "日本"} {
		if got := capital(in); !strings.EqualFold(got, want) || got != want && in != "ß" {
			t.Errorf("%q: %q", in, got)
		}
	}
}

func TestOddArgumentsDoNotCrash(t *testing.T) {
	a, env := &Assistant{}, &Env{}
	t.Setenv("HOME", t.TempDir())
	var shown map[string]any
	withScreen(env, &shown)
	tools := append(homeTools(), recipeTool(), showUI(), Tool{Name: "trips", Run: func(context.Context, *Env, Args) (string, error) { panic("oops") }})

	added := a.call(ctx, tools, env, "change_list", `{"list": "", "action": "add", "items": "éclairs, milk"}`)
	for _, tool := range []string{"show_ui", "show_recipe", "change_list", "set_device", "show_screen"} {
		for _, args := range []string{`{}`, `{"body": 5, "pages": "x", "steps": 1, "ingredients": {}, "items": 7, "what": [], "title": null}`,
			`{"title": "", "body": [null, 1, "a", [], {"type": 3}, {"type": "row", "items": [null]}, {"type": "choices", "items": [null, 2], "answer": 2}, {"type": "scale", "items": [1]}, {"type": "timeline"}]}`} {
			env.drawn, env.thin = false, false
			a.call(ctx, tools, env, tool, args)
		}
	}

	if !strings.Contains(added, "clairs") || a.call(ctx, tools, env, "trips", `{}`) != "Error: the tool failed" {
		t.Fatalf("%q", added)
	}
}

func TestSubAgentIsNotHeldToTheOrder(t *testing.T) {
	f := newFakeOpenAI(t,
		turn{calls: []fakeCall{{"1", "helper", `{"input": "news"}`}}},
		turn{text: "All quiet."}, // the helper has no tools, and must not be made to use one
		turn{text: "Nothing is new."})
	a := newAssistant(t, f, func(c *config.LLMConfig) { c.Agents = `[{"name": "helper", "description": "d", "instructions": "i"}]` })

	out, err := a.Ask(ctx, "Tell me a story", &Env{})

	if err != nil || out != "Nothing is new." || len(f.Reqs) != 3 || f.Reqs[1].ToolChoice != nil {
		t.Fatalf("%q %v, %d requests", out, err, len(f.Reqs))
	}
}
