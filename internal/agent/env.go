// Package agent is the conversational core: an OpenAI tool-calling loop
// with built-in tools, MCP servers and sub-agents, streaming its answer
// token by token.
package agent

import (
	"fmt"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/bryfur/ovi-voice-assistant/internal/agent/scheduler"
	"github.com/bryfur/ovi-voice-assistant/internal/config"
	"github.com/bryfur/ovi-voice-assistant/internal/info"
	"github.com/bryfur/ovi-voice-assistant/internal/music"
	"github.com/bryfur/ovi-voice-assistant/internal/ui"
)

// Env is one device's side of the agent: what tools can reach (the device
// that is listening, the shared music player, the scheduler) and its
// conversation so far.
type Env struct {
	Announce  func(text string) // speak on the device without waiting
	Ring      func(t Timer)     // a timer is up; rings until Silence
	RingAlarm func(a Alarm)     // an alarm's time has come
	Music     *music.Player
	Scheduler *scheduler.Scheduler
	Screen    *ui.Screen // nil without one
	Home      config.HomeConfig
	Market    *info.Market

	saving   sync.Mutex
	mu       sync.Mutex
	timers   []*Timer
	alarms   []*Alarm
	levels   map[string]int // volume and brightness, as the device last said
	keep     string         // where timers and alarms are stored
	history  []exchange
	canvas   string    // the last screen the model made
	spoke    time.Time // when the last exchange was
	onTimers []func()
	sheet    sheet // the recipe or quiz the user is going through
	pending  bool  // an order was answered with a question; what comes now completes it

	answer // the one being given
}

// answer is what has happened so far in answering.
type answer struct {
	asked string // what this answers
	acted bool   // a tool has run
	heard bool   // something was said aloud
	drawn bool   // the model has made a screen
	thin  bool   // and was told that it was too empty

	// What a tool leaves behind for the end of the answer
	words string // to say about it, instead of what the model would
	after string // to say after the model's own opening, if it had one
	final bool   // there is nothing more for the model to do
}

// SetLevel notes the device's volume or brightness.
func (e *Env) SetLevel(what string, percent int) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.levels == nil {
		e.levels = map[string]int{}
	}
	e.levels[what] = percent
}

func (e *Env) level(what string) int {
	e.mu.Lock()
	defer e.mu.Unlock()
	if l, ok := e.levels[what]; ok {
		return l
	}
	return 50
}

const (
	recent    = 3 * time.Minute // how long a conversation can be taken up again
	mostTurns = 4               // that are remembered
)

// exchange is one turn of the conversation.
type exchange struct{ they, you string }

// Forget starts a fresh conversation.
func (e *Env) Forget() {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.history, e.canvas = nil, ""
}

// Resume prepares for a new wake word: what was just talked about can still
// be referred to, older talk is forgotten.
func (e *Env) Resume() {
	e.mu.Lock()
	defer e.mu.Unlock()
	if time.Since(e.spoke) > recent {
		e.history, e.canvas = nil, ""
	}
}

func (e *Env) remember(they, you string) {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.history = append(e.history, exchange{they, strings.TrimSpace(strings.ReplaceAll(you, listen, ""))})
	e.history = slices.Clone(e.history[max(len(e.history)-mostTurns, 0):])
	e.spoke = time.Now()
}

// context puts what was said before in front of text. It is a note and not
// turns of a chat, as models do as they did before: after a few answers
// without thinking or tools they stop using either.
func (e *Env) context(text string) string {
	e.mu.Lock()
	defer e.mu.Unlock()
	if len(e.history) == 0 {
		return text
	}
	var b strings.Builder
	b.WriteString("(For reference, a moment ago:\n")
	for _, x := range e.history {
		fmt.Fprintf(&b, "They: %s\nYou: %s\n", x.they, truncate(x.you, 400))
	}
	if e.canvas != "" && touched.MatchString(text) { // else it is read out now and then
		fmt.Fprintf(&b, "The screen you made: %s\n", truncate(e.canvas, 2500))
	}
	b.WriteString("End of the reference.)\n\n" + text)
	return b.String()
}
