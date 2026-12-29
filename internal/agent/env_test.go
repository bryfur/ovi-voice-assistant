package agent

import (
	"testing"
	"time"
)

func TestTimersSetCancelAndReplace(t *testing.T) {
	e := &Env{}

	e.SetTimer(time.Minute, "pasta")
	e.SetTimer(100*time.Second, "a")
	e.SetTimer(5*time.Second, "a") // replaces
	left := e.Timers()             // the next one first

	if len(left) != 2 || left[1].Left() < 58*time.Second || left[1].Label != "pasta" || left[0].Label != "a" || left[0].Left() > 5*time.Second {
		t.Fatalf("timers = %v", left)
	}
	if !e.CancelTimer("pasta") || e.CancelTimer("pasta") || !e.CancelTimer("a") || len(e.Timers()) != 0 {
		t.Fatal("cancel semantics wrong")
	}
}

func TestTimerAnnouncesWhenDone(t *testing.T) {
	announced := make(chan string, 1)
	e := &Env{Announce: func(text string) { announced <- text }}

	e.SetTimer(10*time.Millisecond, "egg")

	select {
	case text := <-announced:
		if text != "Your egg timer is done." || len(e.Timers()) != 0 {
			t.Fatalf("announced=%q timers=%v", text, e.Timers())
		}
	case <-time.After(2 * time.Second):
		t.Fatal("timer did not fire")
	}
}

func TestTimerRingsUntilSilencedAndCanBeExtended(t *testing.T) {
	rang := make(chan Timer, 2)
	e := &Env{Ring: func(t Timer) { rang <- t }}

	e.SetTimer(5*time.Millisecond, "egg")
	first := <-rang
	ringing := e.Timers()
	extended := e.ExtendTimer("egg", time.Minute)
	after := e.Timers()

	if first.Label != "egg" || len(ringing) != 1 || !ringing[0].Ringing {
		t.Fatalf("rang %+v, timers %+v", first, ringing)
	}
	if !extended || len(after) != 1 || after[0].Ringing || after[0].Left() < 50*time.Second {
		t.Fatalf("after one more minute: %+v", after)
	}
	if e.Silence() || !e.CancelTimer("egg") {
		t.Fatal("nothing should ring any more")
	}
}
