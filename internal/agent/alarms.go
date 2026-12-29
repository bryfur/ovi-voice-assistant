package agent

import (
	"cmp"
	"context"
	"encoding/json"
	"fmt"
	"log/slog"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/bryfur/ovi-voice-assistant/internal/ui"
)

const (
	snoozeFor = 9 * time.Minute
	// Late is how long after its time an alarm still rings, when the server
	// or the device was off.
	Late = 15 * time.Minute
)

// Alarm rings at a time of day, once or on some days of the week. A
// reminder is one that says something instead.
type Alarm struct {
	ID       int
	Label    string
	Due      time.Time
	Hour     int
	Minute   int
	Days     []time.Weekday // none: once
	Reminder bool
	Snoozed  bool
	Ringing  bool

	stop *time.Timer
}

// Clock is its time as it is said: "7:00 AM".
func (a Alarm) Clock() string {
	return time.Date(2000, 1, 1, a.Hour, a.Minute, 0, 0, time.UTC).Format("3:04 PM")
}

// When says the day or days of an alarm.
func (a Alarm) When(now time.Time) string {
	if a.Snoozed {
		return "Snoozed until " + a.Due.Format("3:04")
	}
	switch len(a.Days) {
	case 0:
		return dayName(a.Due, now)
	case 7:
		return "Every day"
	case 5:
		if !slices.Contains(a.Days, time.Saturday) && !slices.Contains(a.Days, time.Sunday) {
			return "Weekdays"
		}
	case 2:
		if slices.Contains(a.Days, time.Saturday) && slices.Contains(a.Days, time.Sunday) {
			return "Weekends"
		}
	}
	var names []string
	for _, d := range a.Days {
		names = append(names, d.String()[:3])
	}
	if len(names) == 1 {
		return "Every " + a.Days[0].String()
	}
	return strings.Join(names, ", ")
}

func dayName(t, now time.Time) string {
	date := func(t time.Time) int { return t.Year()*1000 + t.YearDay() }
	switch t = t.In(now.Location()); {
	case date(t) == date(now):
		return "Today"
	case date(t) == date(now.AddDate(0, 0, 1)):
		return "Tomorrow"
	case t.Sub(now) < 6*24*time.Hour:
		return t.Weekday().String()
	}
	return t.Format("Monday, January 2")
}

// next is the first time after now that the clock shows hour and minute on
// one of days, or on any day without them.
func next(now time.Time, hour, minute int, days []time.Weekday) time.Time {
	for i := 0; ; i++ {
		t := time.Date(now.Year(), now.Month(), now.Day()+i, hour, minute, 0, 0, now.Location())
		if t.After(now) && (len(days) == 0 || slices.Contains(days, t.Weekday())) {
			return t
		}
	}
}

// SetAlarm adds an alarm, in place of one that is the same. Without Due it
// rings at the next Hour and Minute.
func (e *Env) SetAlarm(a Alarm) Alarm {
	if a.Due.IsZero() {
		a.Due = next(time.Now(), a.Hour, a.Minute, a.Days)
	}
	slices.Sort(a.Days)
	a.Days = slices.Compact(a.Days)
	e.mu.Lock()
	e.alarms = slices.DeleteFunc(e.alarms, func(o *Alarm) bool {
		same := o.Reminder == a.Reminder && o.Due.Equal(a.Due) && (!a.Reminder || strings.EqualFold(o.Label, a.Label))
		if same {
			o.stop.Stop()
		}
		return same
	})
	for _, o := range e.alarms {
		a.ID = max(a.ID, o.ID)
	}
	a.ID++
	e.alarms = append(e.alarms, &a)
	e.arm(&a)
	out := a
	e.mu.Unlock()
	slog.Info("Alarm set", "label", a.Label, "due", a.Due, "days", a.Days, "reminder", a.Reminder)
	e.timersChanged()
	return out
}

// arm starts an alarm's wait. The lock is held.
func (e *Env) arm(a *Alarm) {
	if a.stop != nil {
		a.stop.Stop()
	}
	due := a.Due
	a.stop = time.AfterFunc(time.Until(due), func() {
		e.mu.Lock()
		if !slices.Contains(e.alarms, a) || a.Ringing || !a.Due.Equal(due) {
			e.mu.Unlock()
			return
		}
		a.Ringing, a.Snoozed = true, false
		now := *a
		e.mu.Unlock()
		slog.Info("Alarm rings", "label", now.Label, "due", now.Due)
		e.timersChanged()
		if e.RingAlarm != nil {
			e.RingAlarm(now)
		}
	})
	slices.SortStableFunc(e.alarms, func(a, b *Alarm) int { return cmp.Compare(a.Due.UnixNano(), b.Due.UnixNano()) })
}

// end stops one that rings: it waits for its next day or is gone. The lock
// is held.
func (e *Env) end(a *Alarm) {
	a.stop.Stop()
	if a.Ringing && len(a.Days) > 0 {
		a.Ringing, a.Snoozed = false, false
		a.Due = next(time.Now(), a.Hour, a.Minute, a.Days)
		e.arm(a)
		return
	}
	e.alarms = slices.DeleteFunc(e.alarms, func(o *Alarm) bool { return o == a })
}

// CancelAlarm removes an alarm; one that rings and repeats only stops until
// its next day.
func (e *Env) CancelAlarm(id int) bool {
	e.mu.Lock()
	i := slices.IndexFunc(e.alarms, func(a *Alarm) bool { return a.ID == id })
	if i >= 0 {
		e.end(e.alarms[i])
	}
	e.mu.Unlock()
	if i >= 0 {
		e.timersChanged()
	}
	return i >= 0
}

// Snooze has the alarms that ring do so again later; false if none does.
func (e *Env) Snooze(d time.Duration) bool {
	e.mu.Lock()
	any := false
	for _, a := range slices.Clone(e.alarms) {
		if a.Ringing {
			a.Ringing, a.Snoozed, a.Due, any = false, true, time.Now().Add(d), true
			e.arm(a)
		}
	}
	e.mu.Unlock()
	if any {
		e.timersChanged()
	}
	return any
}

// Alarms are the alarms and reminders, the next one first.
func (e *Env) Alarms() []Alarm {
	e.mu.Lock()
	defer e.mu.Unlock()
	out := make([]Alarm, len(e.alarms))
	for i, a := range e.alarms {
		out[i] = *a
	}
	return out
}

// Ringing reports whether a timer or an alarm rings.
func (e *Env) Ringing() bool {
	e.mu.Lock()
	defer e.mu.Unlock()
	return slices.ContainsFunc(e.timers, func(t *Timer) bool { return t.Ringing }) ||
		slices.ContainsFunc(e.alarms, func(a *Alarm) bool { return a.Ringing })
}

// -- On disk --

type kept struct {
	Timers []Timer `json:"timers"`
	Alarms []Alarm `json:"alarms"`
}

// Keep stores the timers and alarms at path from now on, and takes up those
// that are there. Those that are overdue ring when the device connects.
func (e *Env) Keep(path string) {
	var was kept
	data, err := os.ReadFile(path)
	if err == nil {
		err = json.Unmarshal(data, &was)
	}
	if err != nil && !os.IsNotExist(err) {
		slog.Error("Cannot read timers and alarms", "path", path, "err", err)
	}
	now := time.Now()
	e.mu.Lock()
	for _, t := range was.Timers {
		if now.Sub(t.Due) > Late {
			slog.Warn("Timer missed", "label", t.Label, "due", t.Due)
			continue
		}
		t.Ringing = !t.Due.After(now)
		t.stop = time.AfterFunc(time.Until(t.Due), func() {
			if !t.Ringing {
				e.ring(&t)
			}
		})
		e.timers = append(e.timers, &t)
	}
	for _, a := range was.Alarms {
		late := now.Sub(a.Due)
		a.Ringing = late >= 0 && late <= Late
		if late > Late {
			slog.Warn("Alarm missed", "label", a.Label, "due", a.Due)
			if len(a.Days) == 0 {
				continue
			}
			a.Snoozed, a.Due = false, next(now, a.Hour, a.Minute, a.Days)
		}
		e.alarms = append(e.alarms, &a)
		e.arm(&a)
	}
	e.mu.Unlock()
	e.saving.Lock()
	e.keep = path
	e.saving.Unlock()
	e.timersChanged()
}

// save writes them down.
func (e *Env) save() {
	e.saving.Lock()
	defer e.saving.Unlock()
	if e.keep == "" {
		return
	}
	data, err := json.MarshalIndent(kept{e.Timers(), e.Alarms()}, "", "  ")
	if err == nil {
		if err = os.MkdirAll(filepath.Dir(e.keep), 0o755); err == nil {
			if err = os.WriteFile(e.keep+".new", data, 0o600); err == nil {
				err = os.Rename(e.keep+".new", e.keep)
			}
		}
	}
	if err != nil {
		slog.Error("Cannot keep timers and alarms", "path", e.keep, "err", err)
	}
}

// -- Tools --

const (
	aboutTime   = "Time of day on a 24 hour clock, such as 07:00 or 19:30."
	aboutDay    = "Leave out for the next time the clock shows it. Otherwise today, tomorrow, a weekday, or a date as 2026-12-31."
	aboutRepeat = "Leave out for once. Otherwise daily, weekdays, weekends, or weekdays by name such as 'monday, thursday'."
)

func alarmTools() []Tool {
	return []Tool{
		{
			Name:        "set_alarm",
			Description: "Set an alarm that rings at a time of day, once or repeating. For waking up and for any alarm at a clock time; set_timer is only for durations.",
			Parameters: schema([]string{"time"}, map[string]any{
				"time": prop("string", aboutTime), "day": prop("string", aboutDay), "repeat": prop("string", aboutRepeat),
				"label": prop("string", "What it is for, if they said so (e.g. 'gym')."),
			}),
			Run: setAlarm,
		},
		{
			Name:        "set_reminder",
			Description: "Remind the user of something at a time of day or after some minutes. It is spoken aloud then.",
			Parameters: schema([]string{"text"}, map[string]any{
				"text": prop("string", "What to remind them of, as an instruction to them (e.g. 'take the pizza out')."),
				"time": prop("string", aboutTime), "in_minutes": prop("number", "Minutes from now, instead of a time."),
				"day": prop("string", aboutDay), "repeat": prop("string", aboutRepeat),
			}),
			Run: setAlarm,
		},
		{Name: "check_alarms", Description: "Tell which alarms and reminders are set. Not needed before cancel_alarm.", Run: checkAlarms},
		{
			Name:        "cancel_alarm",
			Description: "Turn off an alarm or a reminder. Leave everything out for the only one.",
			Parameters: schema(nil, map[string]any{
				"time": prop("string", aboutTime), "label": prop("string", "What it is for."), "all": prop("boolean", "Every one of them."),
			}),
			Run: cancelAlarm,
		},
		{
			Name:        "snooze_alarm",
			Description: "Have the alarm that is ringing ring again later.",
			Parameters:  schema(nil, map[string]any{"minutes": prop("number", "How long, 9 unless they say.")}),
			Run: func(_ context.Context, env *Env, a Args) (string, error) {
				d := snoozeFor
				if m := a.Float("minutes", 0); m > 0 {
					d = time.Duration(m * float64(time.Minute))
				}
				if !env.Snooze(d) {
					return "Error: no alarm is ringing.", nil
				}
				env.words = "Snoozed for " + spoken(d) + "."
				return env.words, nil
			},
		},
	}
}

var clockTime = regexp.MustCompile(`^(\d{1,2})(?:[:.]?(\d{2}))?(?::\d{2})?\s*(?:([ap])\.?m\.?)?$`)

func parseClock(s string) (hour, minute int, ok bool) {
	switch s = strings.ToLower(strings.TrimSpace(s)); s {
	case "noon", "midday":
		return 12, 0, true
	case "midnight":
		return 0, 0, true
	}
	m := clockTime.FindStringSubmatch(s)
	if m == nil {
		return 0, 0, false
	}
	hour, _ = strconv.Atoi(m[1])
	minute, _ = strconv.Atoi(m[2])
	if m[3] != "" && hour <= 12 {
		hour %= 12
		if m[3] == "p" {
			hour += 12
		}
	}
	return hour, minute, hour < 24 && minute < 60
}

// weekday finds a day by its name or the start of it.
func weekday(s string) (time.Weekday, bool) {
	s = strings.ToLower(strings.TrimSpace(s))
	for d := time.Sunday; d <= time.Saturday; d++ {
		if len(s) >= 3 && strings.HasPrefix(strings.ToLower(d.String()), strings.TrimSuffix(s, "s")) {
			return d, true
		}
	}
	return 0, false
}

func parseDays(s string) ([]time.Weekday, error) {
	s = strings.TrimSpace(strings.TrimPrefix(strings.ToLower(strings.TrimSpace(s)), "every "))
	workdays := []time.Weekday{time.Monday, time.Tuesday, time.Wednesday, time.Thursday, time.Friday}
	switch s {
	case "", "once", "none", "never", "no", "false":
		return nil, nil
	case "daily", "day", "everyday", "all", "true":
		return append(workdays, time.Saturday, time.Sunday), nil
	case "weekday", "weekdays", "workdays":
		return workdays, nil
	case "weekend", "weekends":
		return []time.Weekday{time.Saturday, time.Sunday}, nil
	}
	var days []time.Weekday
	for _, w := range strings.FieldsFunc(strings.ReplaceAll(s, " and ", ","), func(r rune) bool { return r == ',' || r == ' ' || r == '[' || r == ']' || r == '"' || r == '\'' }) {
		d, ok := weekday(w)
		if !ok {
			return nil, fmt.Errorf("%q is not a day of the week", w)
		}
		days = append(days, d)
	}
	return days, nil
}

// dueOn is when the clock shows hour and minute on a day given by name.
func dueOn(now time.Time, hour, minute int, day string) (time.Time, error) {
	day = strings.ToLower(strings.TrimSpace(day))
	at := func(t time.Time) time.Time {
		return time.Date(t.Year(), t.Month(), t.Day(), hour, minute, 0, 0, now.Location())
	}
	t := time.Time{}
	switch d, isDay := weekday(day); {
	case day == "":
		return next(now, hour, minute, nil), nil
	case day == "today" || day == "tonight":
		t = at(now)
	case day == "tomorrow":
		t = at(now.AddDate(0, 0, 1))
	case isDay:
		return next(now, hour, minute, []time.Weekday{d}), nil
	default:
		date, err := time.ParseInLocation("2006-01-02", day, now.Location())
		if err != nil {
			return t, fmt.Errorf("day must be today, tomorrow, a weekday or a date like 2026-12-31, not %q", day)
		}
		t = at(date)
	}
	if !t.After(now) {
		return t, fmt.Errorf("that time has already passed; it is %s now", now.Format("Monday, 2006-01-02 15:04"))
	}
	return t, nil
}

func setAlarm(_ context.Context, env *Env, a Args) (string, error) {
	now := time.Now()
	alarm := Alarm{Label: strings.TrimSpace(a.String("label", ""))}
	if text := strings.TrimSpace(a.String("text", "")); text != "" {
		alarm.Label, alarm.Reminder = strings.TrimPrefix(text, "to "), true
	}
	if l := strings.ToLower(alarm.Label); l == "alarm" || l == "wake up" {
		alarm.Label = ""
	}
	if m := a.Float("in_minutes", 0); m > 0 {
		alarm.Due = now.Add(time.Duration(m * float64(time.Minute)))
		alarm.Hour, alarm.Minute = alarm.Due.Hour(), alarm.Due.Minute()
	} else {
		var ok bool
		if alarm.Hour, alarm.Minute, ok = parseClock(a.String("time", "")); !ok {
			return fmt.Sprintf("Error: %q is not a time of day; use 07:00 or 19:30, or ask the user when.", a.String("time", "")), nil
		}
		alarm.Hour, alarm.Minute = asSaid(env.asked, alarm.Hour, alarm.Minute, alarm.Reminder)
		repeat, day := a.String("repeat", ""), a.String("day", "")
		if env.asked != "" && !repeats.MatchString(strings.ToLower(env.asked)) {
			if _, ok := weekday(repeat); ok && day == "" {
				day = repeat // "on Saturday" is one Saturday
			}
			repeat = ""
			if said := saidDay(env.asked); said != "" {
				day = said
			}
		}
		var err error
		if alarm.Days, err = parseDays(repeat); err != nil {
			return "Error: " + err.Error(), nil
		}
		if len(alarm.Days) == 0 {
			if alarm.Due, err = dueOn(now, alarm.Hour, alarm.Minute, day); err != nil {
				return "Error: " + err.Error(), nil
			}
		}
	}
	alarm = env.SetAlarm(alarm)
	env.Screen.Send(ui.Message{"t": "show", "screen": "alarms"})
	when := alarm.When(now)
	if len(alarm.Days) != 1 || alarm.Days[0] > time.Saturday { // names of days keep their capital
		when = strings.NewReplacer("Today", "today", "Tomorrow", "tomorrow", "Every day", "every day", "Weekdays", "on weekdays", "Weekends", "on weekends").Replace(when)
	}
	env.words = fmt.Sprintf("Alarm set for %s %s.", alarm.Clock(), when)
	if alarm.Reminder {
		env.words = fmt.Sprintf("Okay, I'll remind you %s at %s.", when, alarm.Clock())
		if m := a.Float("in_minutes", 0); m > 0 {
			env.words = "Okay, I'll remind you in " + spoken(time.Duration(m*float64(time.Minute)).Round(time.Second)) + "."
		}
	}
	return tell(alarm, now) + " is set.", nil
}

// tell describes an alarm: "Alarm for 7:00 AM, tomorrow (gym)".
func tell(a Alarm, now time.Time) string {
	s := "Alarm for " + a.Clock()
	if a.Reminder {
		s = fmt.Sprintf("Reminder %q for %s", a.Label, a.Clock())
	}
	s += ", " + strings.ToLower(a.When(now)[:1]) + a.When(now)[1:]
	if !a.Reminder && a.Label != "" {
		s += " (" + a.Label + ")"
	}
	return s
}

func checkAlarms(_ context.Context, env *Env, _ Args) (string, error) {
	alarms := env.Alarms()
	env.Screen.Send(ui.Message{"t": "show", "screen": "alarms"}) // also empty: one can be set there
	if len(alarms) == 0 {
		return "No alarms or reminders are set.", nil
	}
	var parts []string
	for _, a := range alarms {
		parts = append(parts, tell(a, time.Now()))
	}
	return strings.Join(parts, "; ") + ".", nil
}

func cancelAlarm(ctx context.Context, env *Env, a Args) (string, error) {
	alarms, now := env.Alarms(), time.Now()
	if len(alarms) == 0 {
		return "There is no alarm or reminder.", nil
	}
	label := strings.ToLower(strings.TrimSpace(a.String("label", "")))
	hour, minute, timed := parseClock(a.String("time", ""))
	all, _ := a["all"].(bool)
	hits := alarms
	if !all && len(alarms) > 1 {
		hits = slices.DeleteFunc(slices.Clone(alarms), func(a Alarm) bool {
			of := strings.ToLower(a.Label)
			named := label != "" && of != "" && (strings.Contains(of, label) || strings.Contains(label, of))
			return !named && !(timed && a.Hour == hour && a.Minute == minute)
		})
	}
	if len(hits) == 0 || len(hits) > 1 && !all && !timed && label == "" {
		out, err := checkAlarms(ctx, env, nil)
		return "Not clear which one; ask the user. " + out, err
	}
	var gone []string
	for _, h := range hits {
		env.CancelAlarm(h.ID)
		gone = append(gone, tell(h, now))
	}
	env.words = "They are all off."
	if len(hits) == 1 && hits[0].Reminder {
		env.words = "Okay, no reminder."
	} else if len(hits) == 1 {
		env.words = "Your " + hits[0].Clock() + " alarm is off."
	}
	return strings.Join(gone, "; ") + " cancelled.", nil
}

// -- Words said to a ringing alarm --

var (
	enough = regexp.MustCompile(`(?i)^(?:(?:hey|ok|okay|ovi|please|alright)[ ,]+)*(?:stop|off|quiet|enough|shut up|be quiet|i'm up|i'm awake|dismiss|got it|thanks|thank you|okay|ok|(?:stop|cancel|dismiss|silence|turn off) (?:it|that|the|my) ?(?:alarm|timer|reminder|ringing|noise)?|(?:turn|shut) (?:it|that|the alarm|the timer) off)(?: please| ovi)?$`)
	later  = regexp.MustCompile(`(?i)\b(?:snooze|(?:\w+ )?more minutes|more sleep)\b`)
	number = regexp.MustCompile(`\d+`)

	numbers = map[string]time.Duration{"five": 5, "ten": 10, "fifteen": 15, "twenty": 20, "thirty": 30}
)

// quiet answers what is said to an alarm that rings without the model, which
// takes too long for it.
func (e *Env) quiet(text string) (string, bool) {
	if !e.Ringing() {
		return "", false
	}
	text = strings.TrimRight(strings.TrimSpace(text), ".!?")
	if later.MatchString(text) {
		d := snoozeFor
		if n, err := strconv.Atoi(number.FindString(text)); err == nil && n > 0 && n <= 120 {
			d = time.Duration(n) * time.Minute
		} else {
			for _, w := range strings.Fields(strings.ToLower(text)) {
				if n, ok := numbers[w]; ok {
					d = n * time.Minute
				}
			}
		}
		if e.Snooze(d) {
			return "Snoozed for " + spoken(d) + ".", true
		}
	}
	if enough.MatchString(text) && e.Silence() {
		return "Okay.", true
	}
	return "", false
}
