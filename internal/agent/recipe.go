package agent

import (
	"cmp"
	"context"
	"fmt"
	"regexp"
	"strconv"
	"strings"
	"time"

	"github.com/bryfur/ovi-voice-assistant/internal/ui"
)

// Recipes have a screen of their own: the model fills it in, how it looks and
// what it does is decided here. Everything else is made with show_ui (deck.go).

const aboutAloud = "What you say while it is drawn: one short spoken sentence, its key point. Write this first."

func recipeTool() Tool {
	return Tool{
		Name:        "show_recipe",
		Description: "Show a recipe, and guide the user through cooking it step by step. For anything they want to cook, bake or mix.",
		Parameters: schema([]string{"aloud", "ingredients", "name", "steps"}, map[string]any{
			"aloud": prop("string", aboutAloud), "name": prop("string", "The dish."), "about": prop("string", "What is good about it, in a few words."),
			"minutes": prop("integer", "Time in all."), "servings": prop("integer", "How many it feeds."),
			"ingredients": texts("Every ingredient with its amount, such as '2 cups flour'."),
			"steps":       texts("Every step in order, one or two sentences each, with temperatures and times in minutes."),
		}),
		Run: showRecipe,
	}
}

func texts(what string) map[string]any {
	return map[string]any{"type": "array", "items": map[string]any{"type": "string"}, "description": what}
}

type recipe struct {
	name        string
	ingredients []string
	steps       []string
	at          int // the step being cooked, -1 before the first
}

func cleaned(lines []string) []string {
	out := lines[:0]
	for _, l := range lines {
		if l = strings.TrimSpace(leading.ReplaceAllString(l, "")); l != "" {
			out = append(out, l)
		}
	}
	return out
}

var leading = regexp.MustCompile(`^\s*(?:(?:step )?\d+[.):]\s+|[-•*]\s+)`)

func showRecipe(ctx context.Context, env *Env, a Args) (string, error) {
	r := &recipe{name: capital(a.String("name", "")), at: -1}
	_ = ui.Loosely(a["ingredients"], &r.ingredients)
	_ = ui.Loosely(a["steps"], &r.steps)
	r.ingredients, r.steps = cleaned(r.ingredients), cleaned(r.steps)
	if r.name == "" || len(r.ingredients) < 2 || len(r.steps) < 2 {
		return "Error: a recipe needs its name, all of its ingredients and all of its steps.", nil
	}
	head := []any{words(r.name, "huge", "white")}
	if about := a.String("about", ""); about != "" {
		head = append(head, words(about, "body", "soft"))
	}
	head = append(head, button("Start cooking", "fire", "cook"))
	top := []any{part("column", "items", head, "gap", 18)}
	if m := a.Int("minutes", 0); m > 0 {
		top = append(top, part("number", "value", strconv.Itoa(m), "unit", "min", "label", "Total"))
	}
	if n := a.Int("servings", 0); n > 0 {
		top = append(top, part("number", "value", strconv.Itoa(n), "label", "Servings"))
	}
	need, steps := []any{words("Ingredients", "body", "amber")}, []any{}
	for _, i := range r.ingredients {
		need = append(need, words(i, "body", "white"))
	}
	for i, s := range r.steps {
		steps = append(steps, map[string]any{"mark": strconv.Itoa(i + 1), "text": s})
	}
	env.draw(ctx, "Recipe", "amber", part("row", "items", top, "gap", 44), part("space", "size", 4),
		part("row", "gap", 28, "items", []any{
			part("card", "items", need, "gap", 6),
			part("column", "grow", 1.7, "items", []any{part("list", "items", steps, "bare", true)}),
		}))
	out := env.begin(sheet{recipe: r}, "Here is "+r.name+". Say start cooking and I'll take you through it.")
	if env.Screen == nil {
		env.words = r.name + ". You need " + strings.Join(r.ingredients, ", ") + ". Say start cooking and I'll take you through it."
	}
	return out, nil
}

var lasts = regexp.MustCompile(`(?i)(\d+)(?:\s*(?:-|–|to)\s*(\d+))?[ -]*(minutes?|mins?|hours?|seconds?)\b`)

// duration finds how long a step takes, the longer of "3 to 4 minutes".
func duration(step string) time.Duration {
	m := lasts.FindStringSubmatch(step)
	if m == nil {
		return 0
	}
	n, _ := strconv.Atoi(cmp.Or(m[2], m[1]))
	switch strings.ToLower(m[3])[0] {
	case 'h':
		return time.Duration(n) * time.Hour
	case 's':
		return time.Duration(n) * time.Second
	}
	return time.Duration(n) * time.Minute
}

func short(d time.Duration) string {
	if d%time.Hour == 0 {
		return plural(int(d/time.Hour), "hour")
	}
	if d%time.Minute == 0 {
		return plural(int(d/time.Minute), "minute")
	}
	return plural(int(d/time.Second), "second")
}

func (e *Env) cook(ctx context.Context, r *recipe, at int) string {
	if at >= len(r.steps) {
		r.at = len(r.steps)
		e.draw(ctx, r.name, "mint", part("space", "size", 40), part("icon", "name", "sparkle", "size", "huge"), words("Enjoy!", "huge", "white"),
			words("That was the last step.", "body", "soft"), part("row", "gap", 14, "items", []any{button("Last step", "", fmt.Sprintf("cook %d", len(r.steps)-1))}))
		return "That's it. Enjoy your " + strings.ToLower(r.name) + "!"
	}
	r.at = max(at, 0)
	step := r.steps[r.at]
	size := "huge"
	if len(step) > 130 {
		size = "title"
	}
	buttons := []any{}
	if r.at > 0 {
		buttons = append(buttons, button("Back", "", fmt.Sprintf("cook %d", r.at-1)))
	}
	if d := duration(step); d > 0 {
		buttons = append(buttons, button(short(d)+" timer", "timer", fmt.Sprintf("cook timer %d", int(d.Seconds()))))
	}
	next := "Next step"
	if r.at == len(r.steps)-1 {
		next = "Done"
	}
	buttons = append(buttons, button(next, "next", fmt.Sprintf("cook %d", r.at+1)))
	e.draw(ctx, r.name, "amber",
		part("progress", "value", float64(r.at+1)/float64(len(r.steps)), "label", fmt.Sprintf("Step %d of %d", r.at+1, len(r.steps))),
		part("space", "size", 8), words(step, size, "white"), part("space", "size", 8), part("row", "items", buttons, "gap", 14))
	if r.at == 0 {
		return "First: " + step
	}
	return step
}

// nextStep goes on in a recipe: a touch with an id, or words that were said.
func (e *Env) nextStep(ctx context.Context, r *recipe, id, said string) (string, bool) {
	cooking := r.at >= 0 && r.at < len(r.steps)
	switch {
	case strings.HasPrefix(id, "cook timer "), cooking && sayTimer.MatchString(said) && duration(r.steps[r.at]) > 0:
		d := duration(r.steps[max(min(r.at, len(r.steps)-1), 0)])
		if n, err := strconv.Atoi(strings.TrimPrefix(id, "cook timer ")); err == nil {
			d = time.Duration(n) * time.Second
		}
		e.SetTimer(d, fmt.Sprintf("step %d", r.at+1))
		return capital(short(d)) + ", starting now.", true
	case id == "cook", r.at < 0 && id == "" && sayStart.MatchString(said):
		return e.cook(ctx, r, 0), true
	case strings.HasPrefix(id, "cook "):
		n, _ := strconv.Atoi(id[len("cook "):])
		return e.cook(ctx, r, n), true
	case cooking && sayNext.MatchString(said):
		return e.cook(ctx, r, r.at+1), true
	case r.at > 0 && sayBack.MatchString(said):
		return e.cook(ctx, r, r.at-1), true
	case cooking && sayAgain.MatchString(said):
		return e.cook(ctx, r, r.at), true
	}
	return "", false
}
