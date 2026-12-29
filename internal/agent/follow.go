package agent

import (
	"context"
	"fmt"
	"regexp"
	"strings"
	"time"
)

// Going through a recipe, a quiz or a story does not wait for the model.

// sheet is what the user is going through.
type sheet struct {
	since  time.Time
	recipe *recipe
	deck   *deck
}

// begin takes up a new sheet; opening is said if the model has not spoken.
func (e *Env) begin(s sheet, opening string) string {
	s.since = time.Now()
	e.mu.Lock()
	e.sheet = s
	e.mu.Unlock()
	e.words, e.final = opening, true
	return "Shown."
}

// Tapped is what the model hears of a touch.
func Tapped(id, text string) string {
	return fmt.Sprintf("[The user tapped %q (id %q) on the screen you showed. Go on from there.]", text, id)
}

var (
	touched  = regexp.MustCompile(`^\[The user tapped .* \(id "(.*)"\)`)
	sayNext  = regexp.MustCompile(`^(?:(?:ok|okay|alright|and|so) )*(?:next(?: step| one| question| please)?|continue|go on|keep going|done|ready|i'm (?:done|ready)|what's next)$`)
	sayBack  = regexp.MustCompile(`^(?:go back|back|previous(?: step)?|last step)$`)
	sayAgain = regexp.MustCompile(`^(?:repeat(?: that| it)?|again|say (?:that|it) again|what was that|read (?:that|it) again)$`)
	sayStart = regexp.MustCompile(`^(?:(?:let's )?(?:start|begin|cook|start cooking|go)(?: step by step| it)?|(?:yes|yeah|sure|okay|ok)(?: please)?)$`)
	sayTimer = regexp.MustCompile(`^(?:please )?(?:start|set) (?:a |the )?timer(?: for (?:that|this|it))?$`)
	plain    = strings.NewReplacer(".", "", "!", "", "?", "", ",", "")
)

var help = regexp.MustCompile(`^(?:(?:so|okay|ok|hey|and) )*(?:help(?: me)?|what (?:else )?can you do(?: for me)?|what can i (?:say|ask)(?: you)?|what are you able to do|show me what you can do)$`)

// help shows things to say, which can be touched instead.
func (e *Env) help(ctx context.Context) string {
	tiles := [][3]string{
		{"music", "rose", "Play some jazz"}, {"bell", "violet", "Wake me up at seven every weekday"}, {"food", "coral", "How do I make pancakes?"},
		{"cloud", "sky", "Will it rain this weekend?"}, {"chart", "mint", "How is the market doing?"}, {"trophy", "yellow", "Quiz me about space"},
		{"book", "violet", "Tell me a bedtime story"}, {"star", "amber", "Show me the planets by size"}, {"plane", "sky", "Plan a day trip to Boston"},
	}
	var rows []any
	for i := 0; i < len(tiles); i += 3 {
		var row []any
		for _, t := range tiles[i : i+3] {
			row = append(row, part("card", "color", t[1], "tap", "say "+t[2], "title", t[2], "items", []any{
				part("row", "gap", 12, "items", []any{part("icon", "name", t[0], "color", t[1]), words(t[2], "body", "white")})}))
		}
		rows = append(rows, part("row", "gap", 16, "items", row))
	}
	e.draw(ctx, "Try saying", "violet", part("column", "gap", 16, "items", rows))
	return "Quite a lot! Here are some things to try. Touch one, or just say it."
}

// follow goes on in what the user is going through. done is false when the
// model must answer.
func (e *Env) follow(ctx context.Context, text string) (say string, done bool) {
	if help.MatchString(strings.TrimSpace(plain.Replace(strings.ToLower(text)))) && e.Screen != nil {
		return e.help(ctx), true
	}
	e.mu.Lock()
	s := e.sheet
	e.mu.Unlock()
	if time.Since(s.since) > 3*time.Hour {
		return "", false
	}
	id := ""
	if m := touched.FindStringSubmatch(text); m != nil {
		id = m[1]
	}
	said := strings.TrimSpace(plain.Replace(strings.ToLower(text)))
	if r := s.recipe; r != nil {
		if say, done := e.nextStep(ctx, r, id, said); done {
			return say, true
		}
	}
	if d := s.deck; d != nil {
		return e.leaf(ctx, d, id, said)
	}
	return "", false
}
