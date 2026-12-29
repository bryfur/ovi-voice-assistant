package agent

import (
	"regexp"
	"strings"

	"github.com/bryfur/ovi-voice-assistant/internal/ui"
)

// order matches what can only be done with a tool. A model that answers
// "I've set the timer" without one has not set it.
var order = regexp.MustCompile(`(?i)^(?:(?:hey|ok|okay|ovi|please|um|uh|so|now|and|can you|could you|would you|will you|i want you to|i want to hear|i'd like to hear|let's|go ahead and)[ ,]+)*` +
	`(?:good night|play|pause|resume|skip|next (?:song|track)|stop the|cancel|set|start|add|remove|put|turn (?:it )?(?:up|down|off|on|the)|(?:a (?:bit|little) )?(?:louder|quieter|brighter|darker)|dim|volume|quiz|compare|plan|draw|(?:tell|read) (?:me |us )?an?(?:nother)?(?: \w+)? story|show me|wake me|remind me|shuffle|mute|unmute|snooze)\b`)

// toShow matches orders that need no asking back: a quiz put into words is
// the model playing it without its screen.
var toShow = regexp.MustCompile(`(?i)\b(?:quiz|compare|show|story|draw)\b`)

// asksBack reports whether an answer to an order asks for what only the user
// knows, such as how long a timer should run.
func asksBack(order, answer string) bool {
	return len(answer) < 160 && strings.HasSuffix(answer, "?") && !toShow.MatchString(order)
}

var (
	undoing = regexp.MustCompile(`(?i)\b(?:cancel|delete|remove|clear|turn (?:\w+ ){0,3}off|turn off|stop)\b`)
	looking = regexp.MustCompile(`^(?:check_|list_|now_|get_)`)
)

// carriesOut reports whether a tool can be what an order asks for: looking at
// an alarm does not cancel it, though a model may say so.
func carriesOut(order, tool string) bool {
	return !undoing.MatchString(order) || !looking.MatchString(tool)
}

func isOrder(text string) bool { return order.MatchString(strings.TrimSpace(text)) }

func (a *Assistant) instructions(screen bool) string {
	s := a.cfg.Instructions + "\nNever say that you did something unless a tool has just done it. " +
		"Say a time as \"8:23 PM\", without the date unless it is another day. When something is missing that only the user knows, such as how long a timer should run, ask for it. " +
		"Speech recognition makes mistakes: when words sound like a known song, artist or name, use that (\"little Wayne\" is Lil Wayne)."
	if screen {
		s += "\n" + ui.Guide
	}
	return s
}

// doing is what the screen says while a tool runs.
func doing(tool string) string {
	switch tool {
	case "play_music":
		return "Finding music"
	case "get_weather":
		return "Checking the weather"
	case "get_stocks":
		return "Checking the market"
	case "look_up", "read_page":
		return "Looking it up"
	case "get_news":
		return "Getting the news"
	case "show_ui", "show_recipe":
		return "Drawing"
	case "set_alarm", "set_reminder":
		return "Setting it"
	case "calculate", "unit_convert":
		return "Working it out"
	}
	return "One moment"
}
