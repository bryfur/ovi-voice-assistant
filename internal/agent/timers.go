package agent

import (
	"cmp"
	"log/slog"
	"slices"
	"strings"
	"time"
)

// Timer counts down, then rings.
type Timer struct {
	Label   string
	Due     time.Time
	Total   time.Duration
	Ringing bool

	stop *time.Timer
}

// Left is the time until it rings.
func (t Timer) Left() time.Duration { return max(0, time.Until(t.Due)) }

// OnTimers calls back when a timer or an alarm starts, changes, rings or ends.
func (e *Env) OnTimers(f func()) {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.onTimers = append(e.onTimers, f)
}

func (e *Env) timersChanged() {
	e.save()
	e.mu.Lock()
	all := slices.Clone(e.onTimers)
	e.mu.Unlock()
	for _, f := range all {
		f()
	}
}

func (e *Env) find(label string) int {
	return slices.IndexFunc(e.timers, func(t *Timer) bool { return strings.EqualFold(t.Label, label) })
}

// SetTimer rings after d, replacing any timer with the same label.
func (e *Env) SetTimer(d time.Duration, label string) {
	t := &Timer{Label: label, Due: time.Now().Add(d), Total: d}
	e.mu.Lock()
	if i := e.find(label); i >= 0 {
		e.timers[i].stop.Stop()
		e.timers = slices.Delete(e.timers, i, i+1)
	}
	t.stop = time.AfterFunc(d, func() { e.ring(t) })
	e.timers = append(e.timers, t)
	slices.SortFunc(e.timers, func(a, b *Timer) int { return cmp.Compare(a.Due.UnixNano(), b.Due.UnixNano()) })
	e.mu.Unlock()
	slog.Info("Timer set", "label", label, "duration", d)
	e.timersChanged()
}

func (e *Env) ring(t *Timer) {
	e.mu.Lock()
	if !slices.Contains(e.timers, t) {
		e.mu.Unlock()
		return
	}
	t.Ringing = true
	now := *t
	e.mu.Unlock()
	slog.Info("Timer fired", "label", t.Label)
	e.timersChanged()
	if e.Ring != nil {
		e.Ring(now)
		return
	}
	e.CancelTimer(t.Label)
	if e.Announce != nil {
		e.Announce(now.Done())
	}
}

// Done is what to say when it is up.
func (t Timer) Done() string {
	if t.Label == "" {
		return "Your timer is done."
	}
	return "Your " + t.Label + " timer is done."
}

// ExtendTimer gives a timer more time, one that rings included.
func (e *Env) ExtendTimer(label string, by time.Duration) bool {
	e.mu.Lock()
	i := e.find(label)
	if i < 0 {
		e.mu.Unlock()
		return false
	}
	left := e.timers[i].Left()
	total := max(e.timers[i].Total, left+by)
	e.mu.Unlock()
	e.SetTimer(left+by, label)
	e.mu.Lock()
	if i := e.find(label); i >= 0 {
		e.timers[i].Total = total
	}
	e.mu.Unlock()
	e.timersChanged()
	return true
}

// CancelTimer stops a timer; false if there is none with that label.
func (e *Env) CancelTimer(label string) bool {
	e.mu.Lock()
	i := e.find(label)
	if i >= 0 {
		e.timers[i].stop.Stop()
		e.timers = slices.Delete(e.timers, i, i+1)
	}
	e.mu.Unlock()
	if i >= 0 {
		e.timersChanged()
	}
	return i >= 0
}

// Silence ends the timers and alarms that ring; false if none does.
func (e *Env) Silence() bool {
	e.mu.Lock()
	n := len(e.timers)
	e.timers = slices.DeleteFunc(e.timers, func(t *Timer) bool { return t.Ringing })
	any := len(e.timers) < n
	for _, a := range slices.Clone(e.alarms) {
		if a.Ringing {
			e.end(a)
			any = true
		}
	}
	e.mu.Unlock()
	if any {
		e.timersChanged()
	}
	return any
}

// Timers are the running and ringing timers, the next one first.
func (e *Env) Timers() []Timer {
	e.mu.Lock()
	defer e.mu.Unlock()
	out := make([]Timer, len(e.timers))
	for i, t := range e.timers {
		out[i] = *t
	}
	return out
}
