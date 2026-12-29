package agent

import (
	"cmp"
	"context"
	"encoding/json"
	"fmt"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/bryfur/ovi-voice-assistant/internal/ui"
)

// deck is what the model made with show_ui: one page, or several that the
// user goes through. Turning them, checking answers and keeping the score
// happens here, at once.
type deck struct {
	title, accent string
	pages         []*page
	at            int
	auto          bool // reads itself aloud and turns its pages
	still         bool // until the user stops it
	asked, score  int
}

type page struct {
	Aloud string
	Body  any

	parts   []any
	choices *choices
}

// choices are answers to pick from.
type choices struct {
	Items       []string
	Answer, Why string

	right, chosen int
	part          map[string]any // where they are on the page
}

func showUI() Tool {
	return Tool{
		Name:        "show_ui",
		Description: ui.Description,
		Parameters: schema([]string{"aloud", "title"}, map[string]any{
			"aloud":  prop("string", aboutAloud),
			"title":  prop("string", "A few words at the top."),
			"accent": prop("string", "The screen's color, such as amber."),
			"body":   map[string]any{"type": "array", "items": map[string]any{"type": "object"}, "description": "The parts, from top to bottom. Leave out when there are pages."},
			"pages": map[string]any{"type": "array", "description": "For what one goes through step by step: a quiz, a story, instructions. All of them at once; the user turns them without you.",
				"items": map[string]any{"type": "object", "properties": map[string]any{"aloud": prop("string", "What is read out on this page."), "body": map[string]any{"type": "array", "items": map[string]any{"type": "object"}}}}},
			"auto": prop("boolean", "True to read the pages through by itself, such as a story."),
		}),
		Run: runUI,
	}
}

func runUI(ctx context.Context, env *Env, a Args) (string, error) {
	if env.Screen == nil {
		return "This device has no screen; say it instead.", nil
	}
	if env.drawn {
		return "Your screen is already up and the user is looking at it; a second one would wipe it out. Say one short sentence now.", nil
	}
	screen := map[string]any(a)
	if inner, ok := a["ui"]; ok { // some models wrap it
		if err := ui.Loosely(inner, &screen); err != nil {
			return "Error: " + err.Error(), nil
		}
	}
	d := &deck{title: Args(screen).String("title", ""), accent: Args(screen).String("accent", "sky"), auto: Args(screen).Bool("auto", false)}
	if err := ui.Loosely(screen["pages"], &d.pages); err != nil && screen["pages"] != nil {
		return "Error: the pages are not valid JSON: " + err.Error(), nil
	}
	if len(d.pages) < 2 && paged.MatchString(env.asked) && !env.thin {
		env.thin = true
		return `Error: this needs "pages", all of them in one call, each with its own "aloud" and "body"; see the example.`, nil
	}
	if paged.FindString(env.asked) != "" && !strings.Contains(strings.ToLower(env.asked), "quiz") {
		d.auto = true // a story reads itself, whether the model thought of it or not
	}
	if len(d.pages) == 0 {
		d.pages = []*page{{Body: screen["body"]}}
	}
	all := 0
	for i, p := range d.pages {
		if err := ui.Loosely(p.Body, &p.parts); err != nil {
			return fmt.Sprintf("Error: the body of page %d is not valid JSON: %v", i+1, err), nil
		}
		var err error
		if p.parts, err = p.expand(p.parts); err != nil {
			return "Error: " + err.Error(), nil
		}
		if d.auto {
			p.illustrate()
		}
		all += len(p.parts)
	}
	if all == 0 {
		return "Error: there is nothing on this screen; give its body, or pages that each have a body.", nil
	}
	if len(d.pages) == 1 && ui.Thin(d.pages[0].parts) && d.pages[0].choices == nil && !env.thin {
		env.thin = true
		return "Error: there is next to nothing on this screen. Call show_ui again with everything the user needs on it: every point, every day of the plan, every figure.", nil
	}
	first, err := env.turn(ctx, d, 0)
	if err != nil {
		return "Error: " + err.Error(), nil
	}
	env.drawn = true
	aloud := a.String("aloud", "")
	if first == aloud {
		first = ""
	}
	delete(screen, "aloud")
	if made, err := json.Marshal(screen); err == nil {
		env.mu.Lock()
		env.canvas = string(made)
		env.mu.Unlock()
	}
	env.begin(sheet{deck: d}, strings.TrimSpace(aloud+" "+first))
	env.after, env.final = first, env.words != ""
	return "Shown. Do not draw again and do not read it aloud: say one short sentence now.", nil
}

// expand makes the simple parts that the screen knows out of those that are
// easier to ask for.
func (p *page) expand(items []any) ([]any, error) {
	var out []any
	for _, i := range wrapped(items) {
		part, ok := i.(map[string]any)
		if !ok {
			out = append(out, i)
			continue
		}
		if k, _ := part["type"].(string); k == "" {
			part["type"] = kindOf(part)
		}
		if kids, ok := part["items"].([]any); ok && (part["type"] == "row" || part["type"] == "column" || part["type"] == "card") {
			inner, err := p.expand(kids)
			if err != nil {
				return nil, err
			}
			part["items"] = inner
		}
		switch part["type"] {
		case "scale":
			made, err := toScale(part)
			if err != nil {
				return nil, err
			}
			out = append(out, made)
		case "picture":
			out = append(out, picture(part))
		case "timeline":
			for _, x := range rowsOf(part["items"]) {
				if x["text"] == nil {
					x["text"] = cmp.Or(Args(x).String("what", ""), Args(x).String("detail", ""))
				}
			}
			out = append(out, part)
		case "choices":
			if list, ok := part["items"].([]any); ok {
				for i, x := range list {
					if m, ok := x.(map[string]any); ok {
						list[i] = Args(m).String("text", "")
					} else {
						list[i] = fmt.Sprint(x)
					}
				}
			}
			c := &choices{chosen: -1}
			if err := ui.Loosely(part, c); err != nil || len(c.Items) < 2 {
				return nil, fmt.Errorf(`choices need "items", a list of short answers, and "answer", the right one`)
			}
			c.right = slices.IndexFunc(c.Items, func(s string) bool { return strings.EqualFold(strings.TrimSpace(s), strings.TrimSpace(c.Answer)) })
			if c.Answer != "" && c.right < 0 {
				return nil, fmt.Errorf("the answer %q is not among its choices, word for word", c.Answer)
			}
			c.part = map[string]any{"type": "column", "gap": 18}
			c.draw()
			p.choices = c
			out = append(out, c.part)
		case "button":
			if m := Args(part).Float("timer", 0); m > 0 { // minutes
				part["tap"], part["icon"] = fmt.Sprintf("timer %d %s", int(m*60), Args(part).String("text", "")), "timer"
			}
			out = append(out, part)
		default:
			out = append(out, part)
		}
	}
	return out, nil
}

// illustrate gives a page of a story its picture if it came without one: of
// something the page is about.
func (p *page) illustrate() {
	raw, _ := json.Marshal(p.parts)
	if strings.Contains(string(raw), `"type":"icon"`) || strings.Contains(string(raw), `"type":"image"`) {
		return
	}
	var texts []string
	for _, x := range rowsOf(p.parts) {
		if s := Args(x).String("text", ""); s != "" {
			texts = append(texts, s)
		}
	}
	text := cmp.Or(strings.Join(texts, " "), p.Aloud)
	name, low := "moon", strings.ToLower(text)
	for _, w := range strings.FieldsFunc(low, func(r rune) bool { return r < 'a' || r > 'z' }) {
		if slices.Contains(ui.Pictures, strings.TrimSuffix(w, "s")) {
			name = strings.TrimSuffix(w, "s")
			break
		}
	}
	p.parts = []any{picture(map[string]any{"name": name, "text": text})}
}

// paged matches what is gone through page by page.
var paged = regexp.MustCompile(`(?i)\b(?:quiz|trivia|story|fairy ?tale|picture book)\b`)

// wrapped puts the points of a plan, the things of a scale or the rows of a
// table that stand there by themselves into the part they belong in.
func wrapped(items []any) []any {
	var out []any
	for i := 0; i < len(items); {
		kind := ""
		j := i
		for ; j < len(items); j++ {
			m, _ := items[j].(map[string]any)
			_, row := items[j].([]any)
			k := ""
			switch {
			case row:
				k = "table"
			case m == nil || m["type"] != nil && m["type"] != "text":
			case m["when"] != nil:
				k = "timeline"
			case m["type"] == nil && m["name"] != nil && m["value"] != nil:
				k = "scale"
			case m["text"] != nil && m["detail"] != nil:
				k = "list"
			}
			if j > i && k != kind || k == "" {
				break
			}
			kind = k
			delete(m, "type")
		}
		if j-i < 2 {
			out = append(out, items[i])
			i++
			continue
		}
		inside := map[bool]string{true: "rows", false: "items"}[kind == "table"]
		out = append(out, part(kind, inside, append([]any{}, items[i:j]...)))
		i = j
	}
	return out
}

// kindOf tells what a part without a type is meant to be.
func kindOf(p map[string]any) string {
	has := func(keys ...string) bool {
		return slices.ContainsFunc(keys, func(k string) bool { return p[k] != nil })
	}
	switch {
	case has("rows"):
		return "table"
	case has("values"):
		return "chart"
	case has("url"):
		return "image"
	case has("answer", "choices"):
		if p["items"] == nil {
			p["items"] = p["choices"]
		}
		return "choices"
	case has("items"):
		for _, x := range rowsOf(p["items"]) {
			switch {
			case x["when"] != nil:
				return "timeline"
			case x["value"] != nil && x["type"] == nil:
				return "scale"
			case x["type"] != nil:
				return "column"
			}
		}
		return "list"
	case has("tap", "timer"):
		return "button"
	case has("value"):
		return "number"
	case has("text"):
		return "text"
	case has("name", "icon"):
		return "icon"
	}
	return "space"
}

func rowsOf(v any) []map[string]any {
	var out []map[string]any
	list, _ := v.([]any)
	for _, i := range list {
		if m, ok := i.(map[string]any); ok {
			out = append(out, m)
		}
	}
	return out
}

var aNumber = regexp.MustCompile(`\d+(?:\.\d+)?`)

// toScale draws things in their true proportions.
func toScale(p map[string]any) (any, error) {
	palette := []string{"sky", "amber", "mint", "violet", "coral", "rose", "yellow", "soft"}
	unit := strings.TrimSpace(Args(p).String("unit", ""))
	var drawn []any
	for i, x := range rowsOf(p["items"]) {
		name := cmp.Or(Args(x).String("name", ""), Args(x).String("text", ""))
		v := Args(x).Float("value", 0)
		if s := Args(x).String("value", ""); v == 0 { // "6,779 km"
			v, _ = strconv.ParseFloat(aNumber.FindString(strings.ReplaceAll(s, ",", "")), 64)
		}
		if v <= 0 {
			return nil, fmt.Errorf("every item of a scale needs its true value as a number above zero; %q has none", name)
		}
		drawn = append(drawn, map[string]any{"text": capital(name), "value": v, "label": figure(v, unit), "color": cmp.Or(Args(x).String("color", ""), palette[i%len(palette)])})
	}
	if len(drawn) < 2 {
		return nil, fmt.Errorf(`a scale needs "items", a list of {"name", "value"}`)
	}
	kind := "bars"
	if Args(p).String("kind", "") == "balls" && len(drawn) <= 10 {
		kind = "balls"
	}
	return part(kind, "items", drawn), nil
}

// picture is a large icon with words beside it.
func picture(p map[string]any) any {
	color := Args(p).String("color", "sky")
	icon := part("icon", "name", cmp.Or(Args(p).String("name", ""), "star"), "size", "giant", "color", color)
	text := Args(p).String("text", "")
	if text == "" {
		return icon
	}
	size := "title"
	if len(text) > 230 {
		size = "head"
	}
	return part("row", "gap", 40, "items", []any{icon, part("column", "items", []any{words(text, size, "white")})})
}

// draw makes a plate of every choice; once one is chosen they show which was right.
func (c *choices) draw() {
	var rows []any
	for i, s := range c.Items {
		card := part("card", "title", s, "color", "violet", "items", []any{part("text", "text", capital(s), "size", "head", "align", "center")})
		switch {
		case c.chosen < 0:
			card["tap"] = fmt.Sprintf("choose %d", i)
		case i == c.right:
			card["color"] = "mint"
		case i == c.chosen && c.right >= 0:
			card["color"] = "coral"
		case i != c.chosen:
			delete(card, "color")
		}
		if i%2 == 0 {
			rows = append(rows, part("row", "gap", 18, "items", []any{card}))
		} else {
			row := rows[len(rows)-1].(map[string]any)
			row["items"] = append(row["items"].([]any), card)
		}
	}
	c.part["items"] = rows
}

// turn shows a page and returns what is read out on it.
func (e *Env) turn(ctx context.Context, d *deck, at int) (string, error) {
	at = min(max(at, 0), len(d.pages))
	e.mu.Lock() // Continue and Interrupt come from elsewhere
	d.at, d.still = at, false
	e.mu.Unlock()
	if at == len(d.pages) {
		return e.last(ctx, d), nil
	}
	p := d.pages[at]
	return p.Aloud, e.paint(ctx, d, false)
}

func (e *Env) paint(ctx context.Context, d *deck, calm bool) error {
	p := d.pages[d.at]
	body := ui.Arrange(p.parts)
	if len(d.pages) > 1 {
		var foot []any
		if d.at > 0 {
			foot = append(foot, button("Back", "", fmt.Sprintf("page %d", d.at-1)))
		}
		if c := p.choices; c == nil || c.right < 0 || c.chosen >= 0 {
			label := "Next"
			if d.at == len(d.pages)-1 {
				label = "Finish"
			}
			foot = append(foot, button(label, "next", fmt.Sprintf("page %d", d.at+1)))
		}
		foot = append(foot, words(fmt.Sprintf("%d / %d", d.at+1, len(d.pages)), "small", "dim"))
		if p.choices != nil && p.choices.chosen >= 0 && p.choices.Why != "" {
			body = append(body, words(p.choices.Why, "body", "soft"))
		}
		body = append(body, part("row", "gap", 14, "items", foot))
	}
	return e.Screen.Compose(ctx, map[string]any{"title": d.title, "accent": d.accent, "body": body, "fixed": true, "calm": calm})
}

// last comes after the last page: the score, or the end.
func (e *Env) last(ctx context.Context, d *deck) string {
	again := button("Again", "sparkle", "page 0")
	if d.asked == 0 {
		e.draw(ctx, d.title, d.accent, part("space", "size", 40), part("icon", "name", "sparkle", "size", "huge"), words("The end", "huge", "white"), part("row", "items", []any{again, button("Close", "", "close")}, "gap", 14))
		if d.auto {
			return "The end."
		}
		return "That was all."
	}
	verdict := "Better luck next time."
	if 2*d.score >= d.asked {
		verdict = "Well done!"
	}
	if d.score == d.asked {
		verdict = "A perfect score!"
	}
	e.draw(ctx, d.title, d.accent, part("space", "size", 20), part("row", "gap", 50, "items", []any{
		part("ring", "value", float64(d.score)/float64(d.asked), "text", fmt.Sprintf("%d / %d", d.score, d.asked)),
		part("column", "gap", 18, "items", []any{words(verdict, "huge", "white"), part("row", "gap", 14, "items", []any{
			button("New questions", "sparkle", "say Another one like that, with new questions"), button("Close", "", "close")})}),
	}))
	return fmt.Sprintf("You got %d out of %d. %s", d.score, d.asked, verdict)
}

// pick answers a question.
func (e *Env) pick(ctx context.Context, d *deck, c *choices, chosen int) string {
	if c.chosen >= 0 || chosen >= len(c.Items) {
		return ""
	}
	c.chosen = chosen
	c.draw()
	d.asked++
	s := "Not quite. It's " + c.Answer + ". "
	if chosen == c.right {
		d.score++
		s = []string{"Right! ", "Yes! ", "Correct. ", "That's it! "}[d.at%4]
	}
	_ = e.paint(ctx, d, true)
	return strings.TrimSpace(s + c.Why)
}

var letter = regexp.MustCompile(`^(?:option |answer |letter |number )?(?:([a-d])|(one|two|three|four|[1-4]))$`)

// leaf goes on in a deck: a touch with an id, or words that were said.
func (e *Env) leaf(ctx context.Context, d *deck, id, said string) (string, bool) {
	at := func(n int) (string, bool) {
		if n == 0 && d.at > 0 { // all over again
			d.asked, d.score = 0, 0
			for _, p := range d.pages {
				if c := p.choices; c != nil && c.right >= 0 {
					c.chosen = -1
					c.draw()
				}
			}
		}
		s, _ := e.turn(ctx, d, n)
		return s, true
	}
	for _, kind := range []string{"page ", "turn "} { // by a finger, or by itself
		if n, err := strconv.Atoi(strings.TrimPrefix(id, kind)); err == nil && strings.HasPrefix(id, kind) {
			return at(n)
		}
	}
	if seconds, name, ok := strings.Cut(strings.TrimPrefix(id, "timer "), " "); strings.HasPrefix(id, "timer ") && ok {
		n, _ := strconv.Atoi(seconds)
		e.SetTimer(time.Duration(n)*time.Second, strings.ToLower(name))
		return capital(short(time.Duration(n)*time.Second)) + ", starting now.", true
	}
	if d.at < len(d.pages) {
		if c := d.pages[d.at].choices; c != nil && c.right >= 0 {
			if n, err := strconv.Atoi(strings.TrimPrefix(id, "choose ")); err == nil && strings.HasPrefix(id, "choose ") {
				return e.pick(ctx, d, c, n), true
			}
			if n := c.said(said); id == "" && c.chosen < 0 && n >= 0 {
				return e.pick(ctx, d, c, n), true
			}
		}
	}
	if id != "" || len(d.pages) == 1 {
		return "", false
	}
	switch {
	case d.at < len(d.pages) && sayNext.MatchString(said):
		return at(d.at + 1)
	case d.at > 0 && sayBack.MatchString(said):
		return at(d.at - 1)
	case d.at < len(d.pages) && sayAgain.MatchString(said):
		return at(d.at)
	}
	return "", false
}

// said finds the choice in what was said, -1 without one.
func (c *choices) said(text string) int {
	if m := letter.FindStringSubmatch(text); m != nil {
		n := count(m[2]) - 1
		if m[1] != "" {
			n = int(m[1][0] - 'a')
		}
		if n < len(c.Items) {
			return n
		}
	}
	hit := -1
	for i, s := range c.Items {
		s = strings.TrimSpace(plain.Replace(strings.ToLower(s)))
		if s != "" && regexp.MustCompile(`\b`+regexp.QuoteMeta(s)+`\b`).MatchString(text) && (hit < 0 || len(s) > len(c.Items[hit])) {
			hit = i
		}
	}
	if hit >= 0 && len(strings.Fields(text)) > len(strings.Fields(c.Items[hit]))+5 {
		return -1
	}
	return hit
}

// Continue is what comes by itself once the last words are spoken: the next
// page of what reads itself aloud.
func (e *Env) Continue() (text string, ok bool) {
	e.mu.Lock()
	defer e.mu.Unlock()
	d := e.sheet.deck
	if d == nil || !d.auto || d.still || d.at >= len(d.pages) || d.pages[d.at].choices != nil {
		return "", false
	}
	return Tapped(fmt.Sprintf("turn %d", d.at+1), "Next"), true
}

// Interrupt keeps it from going on by itself.
func (e *Env) Interrupt() {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.sheet.deck != nil {
		e.sheet.deck.still = true
	}
}
