package agent

import (
	"context"
	"strings"
	"testing"
	"time"

	"github.com/bryfur/ovi-voice-assistant/internal/config"
)

func TestOrders(t *testing.T) {
	yes := []string{"Play I'm Me by Lil Wayne", "um, can you set a timer for five minutes", "Hey Ovi, please skip this song", "next song", "I want to hear play some jazz", "Turn up the volume"}
	no := []string{"What time is it?", "Why is the sky blue?", "Who plays the lead in Dune?", "Is my timer still running?", ""}
	yes = append(yes, "louder", "a bit quieter please", "turn it down", "turn the volume up", "Mute", "dim the screen")

	for _, s := range yes {
		if !isOrder(s) {
			t.Errorf("%q should be an order", s)
		}
	}
	for _, s := range no {
		if isOrder(s) {
			t.Errorf("%q should not be an order", s)
		}
	}
}

func TestOrderAnsweredWithoutToolIsAskedAgain(t *testing.T) {
	f := newFakeOpenAI(t,
		turn{text: "I've set the timer."},
		turn{calls: []fakeCall{{"1", "set_timer", `{"minutes": 5}`}}},
		turn{text: "not needed"})
	a := New(config.LLMConfig{BaseURL: f.URL, APIKey: "x", Model: "m", Reasoning: true})
	if err := a.Load(); err != nil {
		t.Fatal(err)
	}
	env := &Env{}
	var said strings.Builder

	err := a.Run(context.Background(), "Set a timer for five minutes", env, func(s string) { said.WriteString(s) })
	timers := env.Timers()
	env.CancelTimer("")

	if err != nil || said.String() != "5 minutes, starting now." || len(timers) != 1 {
		t.Fatalf("err=%v said=%q timers=%v", err, said.String(), timers)
	}
	if len(f.Reqs) != 2 || f.Reqs[0].ToolChoice != nil || f.Reqs[1].ToolChoice != "required" {
		t.Fatalf("requests: %+v", f.Reqs)
	}
}

func TestNeverAnswersInSilence(t *testing.T) {
	f := newFakeOpenAI(t,
		turn{calls: []fakeCall{{"1", "set_timer", `{"minutes": 5}`}}},
		turn{text: "</think>"}, // only markup: nothing anybody hears
		turn{text: "Timer set."})
	a := New(config.LLMConfig{BaseURL: f.URL, APIKey: "x", Model: "m", Reasoning: true})
	if err := a.Load(); err != nil {
		t.Fatal(err)
	}
	env := &Env{}
	var said strings.Builder

	err := a.Run(context.Background(), "Set a timer for five minutes and tell me the time", env, func(s string) { said.WriteString(s) })
	env.CancelTimer("")

	if err != nil || said.String() != "Timer set." {
		t.Fatalf("err=%v said=%q", err, said.String())
	}
}

func TestAsksBackAndRemembers(t *testing.T) {
	f, env, ask := panel(t,
		turn{text: "How long should it run?"},
		turn{calls: []fakeCall{{"1", "set_timer", `{"minutes": 3}`}}}, turn{text: "Three minutes."},
		turn{text: "fresh"})

	back := ask("Set a timer")
	env.Resume() // the next wake word, right after
	ask("Three minutes")
	seen := strings.Contains(f.Reqs[1].content(1), "They: Set a timer\nYou: How long should it run?\n")
	env.CancelTimer("")
	env.spoke = env.spoke.Add(-time.Hour)
	env.Resume()
	ask("Hello")

	if back != "How long should it run? [LISTEN]" || !seen || strings.Contains(f.Reqs[len(f.Reqs)-1].content(1), "timer") {
		t.Fatalf("%q, %v, then %q", back, seen, f.Reqs[len(f.Reqs)-1].content(1))
	}
}

func TestAsksAgainWhenTheModelSaysNothing(t *testing.T) {
	f, _, ask := panel(t, turn{text: ""}, turn{text: "He is 70."})

	if got := ask("How old is Tom Hanks?"); got != "He is 70." || len(f.Reqs) != 2 {
		t.Fatalf("%q after %d requests", got, len(f.Reqs))
	}
}

func TestDoesNotMakeUpATimer(t *testing.T) {
	_, env, ask := panel(t, turn{calls: []fakeCall{{"1", "set_timer", `{"minutes": 10, "label": "pasta"}`}}})

	if got := ask("Set a timer"); got != "For how long? [LISTEN]" || len(env.Timers()) != 0 {
		t.Fatalf("%q %v", got, env.Timers())
	}
}

func TestLookingIsNotCancelling(t *testing.T) {
	f, env, ask := panel(t,
		turn{calls: []fakeCall{{"1", "check_alarms", `{}`}}},
		turn{text: "Your 7:00 AM alarm is turned off."}, // it is not
		turn{calls: []fakeCall{{"2", "cancel_alarm", `{}`}}})
	env.SetAlarm(Alarm{Hour: 7})

	got := ask("Cancel my alarm")

	if got != "Your 7:00 AM alarm is off." || len(env.Alarms()) != 0 || f.Reqs[2].ToolChoice != "required" {
		t.Fatalf("%q, alarms %v", got, env.Alarms())
	}
	if !carriesOut("Show my alarms", "check_alarms") || carriesOut("Turn the alarm off", "check_alarms") || !carriesOut("Turn off the screen", "set_device") {
		t.Fatal("wrong tools count")
	}
}
