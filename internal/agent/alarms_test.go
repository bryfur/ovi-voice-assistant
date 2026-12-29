package agent

import (
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestParseClock(t *testing.T) {
	for s, want := range map[string][2]int{"07:00": {7, 0}, "7": {7, 0}, "7am": {7, 0}, "7:30 PM": {19, 30}, "12 a.m.": {0, 0}, "12pm": {12, 0}, "19:30": {19, 30}, "0730": {7, 30}, "06:15:00": {6, 15}, "noon": {12, 0}} {
		if h, m, ok := parseClock(s); !ok || h != want[0] || m != want[1] {
			t.Errorf("%q: %d:%d %v", s, h, m, ok)
		}
	}
	for _, s := range []string{"", "25:00", "7:75", "soon"} {
		if _, _, ok := parseClock(s); ok {
			t.Errorf("%q should not be a time", s)
		}
	}
}

func TestDueAndDays(t *testing.T) {
	now := time.Date(2026, 12, 29, 13, 0, 0, 0, time.UTC) // a Tuesday
	for day, want := range map[string]string{"": "2026-12-30 07:00", "tomorrow": "2026-12-30 07:00", "friday": "2027-01-01 07:00", "tuesday": "2027-01-05 07:00", "2027-02-01": "2027-02-01 07:00"} {
		if got, err := dueOn(now, 7, 0, day); err != nil || got.Format("2006-01-02 15:04") != want {
			t.Errorf("%q: %v %v", day, got, err)
		}
	}
	if _, err := dueOn(now, 7, 0, "today"); err == nil {
		t.Error("seven today has passed")
	}
	for s, want := range map[string]int{"weekdays": 5, "every day": 7, "": 0, "monday, thursday": 2, "Mon and Wed": 2, "weekends": 2} {
		if got, err := parseDays(s); err != nil || len(got) != want {
			t.Errorf("%q: %v %v", s, got, err)
		}
	}
	if got := next(now, 7, 0, []time.Weekday{time.Tuesday}); got.Day() != 5 {
		t.Errorf("next Tuesday is %v", got)
	}
}

func TestAlarmTools(t *testing.T) {
	env := &Env{}
	set := call(t, "set_alarm", env, Args{"time": "07:00", "repeat": "weekdays", "label": "gym"})
	call(t, "set_alarm", env, Args{"time": "07:00", "repeat": "weekdays"}) // takes its place
	remind := call(t, "set_reminder", env, Args{"text": "call mom", "time": "17:30"})
	bad := call(t, "set_alarm", env, Args{"time": "whenever"})

	if set != "Alarm for 7:00 AM, weekdays (gym) is set." || !strings.HasPrefix(remind, `Reminder "call mom" for 5:30 PM, to`) || !strings.HasPrefix(bad, "Error") || len(env.Alarms()) != 2 {
		t.Fatalf("%q %q %q %v", set, remind, bad, env.Alarms())
	}
	if which := call(t, "cancel_alarm", env, Args{}); !strings.HasPrefix(which, "Not clear") {
		t.Fatal(which)
	}
	if out := call(t, "cancel_alarm", env, Args{"label": "mom"}); !strings.Contains(out, "cancelled") || len(env.Alarms()) != 1 {
		t.Fatal(out)
	}
	if call(t, "cancel_alarm", env, Args{}); len(env.Alarms()) != 0 {
		t.Fatal("the only alarm is still there")
	}
}

func TestAlarmRingsSnoozesAndRepeats(t *testing.T) {
	rang := make(chan Alarm, 4)
	env := &Env{RingAlarm: func(a Alarm) { rang <- a }}
	env.SetAlarm(Alarm{Hour: 7, Days: []time.Weekday{time.Monday, time.Friday}, Due: time.Now().Add(20 * time.Millisecond)})
	<-rang

	if words, ok := env.quiet("What's the weather?"); ok {
		t.Fatalf("answered %q", words)
	}
	if words, ok := env.quiet("Snooze for ten minutes."); !ok || words != "Snoozed for 10 minutes." || env.Ringing() || !env.Alarms()[0].Snoozed {
		t.Fatalf("%q %v %v", words, ok, env.Alarms())
	}
	env.Snooze(0)
	env.mu.Lock() // its time comes again
	env.alarms[0].Due = time.Now()
	env.arm(env.alarms[0])
	env.mu.Unlock()
	<-rang
	if words, ok := env.quiet("Okay, stop"); !ok || words != "Okay." {
		t.Fatalf("%q", words)
	}
	a := env.Alarms()
	if len(a) != 1 || a[0].Ringing || a[0].Hour != 7 || a[0].Due.Hour() != 7 || a[0].Due.Weekday() != time.Monday && a[0].Due.Weekday() != time.Friday {
		t.Fatalf("does not wait for its next day: %v", a)
	}
	env.CancelAlarm(a[0].ID)
}

func TestTimersAndAlarmsOutliveTheServer(t *testing.T) {
	path := filepath.Join(t.TempDir(), "clock.json")
	first := &Env{}
	first.Keep(path)
	first.SetTimer(time.Hour, "pasta")
	first.SetAlarm(Alarm{Hour: 7, Label: "gym"})
	first.SetAlarm(Alarm{Label: "just missed", Due: time.Now().Add(-time.Minute)})
	first.SetAlarm(Alarm{Label: "long gone", Due: time.Now().Add(-time.Hour)})

	second := &Env{}
	second.Keep(path)
	timers, alarms := second.Timers(), second.Alarms()
	if len(timers) != 1 || timers[0].Label != "pasta" || timers[0].Left() < 59*time.Minute {
		t.Fatalf("timers %v", timers)
	}
	if len(alarms) != 2 || !alarms[0].Ringing || alarms[1].Label != "gym" {
		t.Fatalf("alarms %v", alarms)
	}
	for _, e := range []*Env{first, second} {
		e.CancelTimer("pasta")
		for _, a := range e.Alarms() {
			e.CancelAlarm(a.ID)
		}
		e.saving.Lock()
		e.keep = "" // an alarm that just rang may still be about to save
		e.saving.Unlock()
	}
}
