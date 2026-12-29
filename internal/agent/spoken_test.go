package agent

import (
	"context"
	"strings"
	"testing"

	"github.com/bryfur/ovi-voice-assistant/internal/config"
)

func TestTheTimeThatWasSaid(t *testing.T) {
	for _, c := range []struct {
		text                 string
		hour, minute         int // what the model made of it
		reminder             bool
		wantHour, wantMinute int
	}{
		{"Set an alarm for six fifteen on Saturday for the gym", 18, 15, false, 6, 15},
		{"Remind me tomorrow at five to call the bank", 5, 0, true, 17, 0},
		{"wake me up at 7", 7, 0, false, 7, 0},
		{"Wake me up at quarter to eight", 8, 45, false, 7, 45},
		{"Set an alarm for half past six in the evening", 6, 30, false, 18, 30},
		{"Remind me at 9:05 p.m. to lock up", 9, 5, true, 21, 5},
		{"Remind me at seven forty five to leave", 7, 45, true, 7, 45},
		{"Set an alarm for 2 pm", 2, 0, false, 14, 0},
		{"Set an alarm for 14:30", 14, 30, false, 14, 30},
		{"Set an alarm for twelve tonight", 12, 0, false, 0, 0},
		{"Move my 7 o'clock alarm to 8 o'clock", 8, 0, false, 8, 0},
		{"Set an alarm for two hours from now", 15, 50, false, 15, 50},
		{"Set an alarm for noon", 12, 0, false, 12, 0},
	} {
		if h, m := asSaid(c.text, c.hour, c.minute, c.reminder); h != c.wantHour || m != c.wantMinute {
			t.Errorf("%q: %d:%02d", c.text, h, m)
		}
	}
}

func TestSimpleOrdersAreAnsweredAtOnce(t *testing.T) {
	f := newFakeOpenAI(t,
		turn{text: "Sure.", calls: []fakeCall{{"1", "set_alarm", `{"time": "18:15", "repeat": "weekly", "day": "tomorrow"}`}}},
		turn{calls: []fakeCall{{"2", "cancel_alarm", `{}`}}},
		turn{text: "It is off. It is sunny."})
	a := New(config.LLMConfig{BaseURL: f.URL, APIKey: "x", Model: "m", Reasoning: true})
	if err := a.Load(); err != nil {
		t.Fatal(err)
	}
	env := &Env{}
	ask := func(text string) string {
		var said strings.Builder
		if err := a.Run(context.Background(), text, env, func(s string) { said.WriteString(s) }); err != nil {
			t.Fatal(err)
		}
		return said.String()
	}

	set := ask("Set an alarm for six fifteen on Saturday")
	alarms := env.Alarms()
	both := ask("Cancel the alarm and tell me the weather")

	if len(alarms) != 1 || alarms[0].Hour != 6 || len(alarms[0].Days) != 0 || alarms[0].Due.Weekday().String() != "Saturday" {
		t.Fatalf("alarms %v", alarms)
	}
	if !strings.HasPrefix(set, "Alarm set for 6:15 AM ") || both != "It is off. It is sunny." || len(f.Reqs) != 3 {
		t.Fatalf("%q %q, %d requests", set, both, len(f.Reqs))
	}
}
