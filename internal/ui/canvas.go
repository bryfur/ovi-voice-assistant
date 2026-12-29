package ui

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"sync"
)

// Guide tells the model when to lay out a screen.
const Guide = `The user has a 7 inch touch screen next to you. It shows the conversation by itself, and get_weather, set_timer, set_alarm, set_reminder, play_music, get_stocks, get_news, look_up and change_list show their own screens.
Without being asked, call show_recipe for anything to cook, and show_ui for everything else that is better seen than heard: plans, trips, schedules, workouts, instructions, comparisons, sizes and amounts, scores, facts and figures, quizzes, games, stories, explanations with several parts.
Make exactly one call for an answer, and make it complete: every point, every day, every question. It can scroll. Never read the screen aloud.
When the user taps something you get a message; answer it by calling show_ui with the changed screen.`

// Description documents show_ui.
const Description = `Show a screen that you compose. "body" is a list of parts from top to bottom, each an object with a "type":
text {text, size: huge|title|head|body|small, color, align: left|center|right}
number {value, unit, label}: a big figure
row {items, gap}: parts side by side; column {items}; card {items, color, tap}: a glass plate
list {items: [{icon, text, detail, right, tap}]}
table {rows: [["", "Tea", "Coffee"], ["Caffeine", "30 mg", "95 mg"]]}: to compare things
timeline {items: [{when, text, detail}]}: a plan, a day, a history, a workout
scale {kind: bars|balls, unit, items: [{name, value, color}]}: true sizes or amounts, drawn in proportion; balls for planets and the like
chart {kind: line|bar, values: [1, 2], labels: ["Mon", "Tue"]}: change over time
choices {items: ["Mars", "Venus"], answer: "Mars", why}: a question's answers; they are checked and scored for you. Without an answer you are told what was picked
picture {name, text, color}: a large picture (an icon's name) with words beside it, for a page of a story
progress {value: 0 to 1, label}; ring {value: 0 to 1, text, label}
button {text, icon, tap}, or {text, timer: minutes} to start a timer; icon {name, size: huge}; image {url, w, h}; divider; space
Colors: white soft dim mint sky violet coral amber yellow rose. Icons: sun moon cloud rain snow storm star fire leaf tree flower mountains bird cat dog fish rabbit butterfly horse ghost castle crown boat rocket car plane home bed food coffee book music gift heart trophy bolt bulb timer bell calendar list check close plus play next up down pin phone sparkle warning drop wind chart mic speaker.
"tap" is an id you choose; you are told when it is tapped. Use one strong idea, big type and few words; pick the part that fits instead of plain text.
Several pages, for a quiz, a story or steps: leave out body and give pages, each {"aloud", "body"}. Turning them, buttons and score are done for you.
Examples; the words in capitals are yours to fill in.
Comparing: body [{"type":"table","rows":[["","NAME","NAME"],["ASPECT","FACT","FACT"]]},{"type":"card","items":[{"type":"text","text":"WHO SHOULD PICK WHICH"}]}]
Sizes: body [{"type":"scale","kind":"balls","unit":"km","items":[{"name":"NAME","value":1234,"color":"sky"}]}]
A plan: body [{"type":"timeline","items":[{"when":"9 AM","text":"WHAT","detail":"ONE HELPFUL SENTENCE"}]}]
A quiz of five questions: pages [{"aloud":"QUESTION?","body":[{"type":"text","text":"QUESTION?","size":"huge"},{"type":"choices","items":["ONE","TWO","THREE","FOUR"],"answer":"TWO","why":"SHORT REASON"}]}]
A story of six to eight pages: auto true, pages [{"aloud":"TWO SENTENCES.","body":[{"type":"picture","name":"star","text":"THE SAME TWO SENTENCES.","color":"amber"}]}]`

// Pictures are the icons that can illustrate a story.
var Pictures = []string{"star", "moon", "sun", "cloud", "rain", "snow", "storm", "leaf", "heart", "fire", "bird", "cat", "dog", "fish", "rabbit", "butterfly", "tree", "flower",
	"boat", "rocket", "castle", "crown", "bed", "ghost", "horse", "gift", "book", "music", "home"}

var parts = map[string]bool{"text": true, "number": true, "row": true, "column": true, "card": true, "list": true, "timeline": true, "balls": true, "bars": true, "table": true, "chart": true,
	"progress": true, "ring": true, "button": true, "icon": true, "image": true, "divider": true, "space": true}

// Compose checks a screen the model made, fetches its pictures and shows it.
func (s *Screen) Compose(ctx context.Context, ui map[string]any) error {
	body, ok := ui["body"].([]any)
	if !ok || len(body) == 0 {
		return fmt.Errorf(`"ui" needs a "body": a list of parts such as {"type":"text","text":"Hello","size":"huge"}`)
	}
	var problems []string
	var pictures []map[string]any
	var walk func(items []any, where string)
	walk = func(items []any, where string) {
		for i, item := range items {
			at := fmt.Sprintf("%s[%d]", where, i)
			part, ok := item.(map[string]any)
			if !ok {
				if text, is := item.(string); is {
					items[i] = map[string]any{"type": "text", "text": text}
					continue
				}
				problems = append(problems, at+" is not an object")
				continue
			}
			kind, _ := part["type"].(string)
			switch {
			case !parts[kind]:
				problems = append(problems, fmt.Sprintf("%s has the unknown type %q", at, kind))
			case kind == "chart":
				if v, ok := part["values"].([]any); !ok || len(v) < 2 {
					problems = append(problems, at+" needs at least two values")
				}
			case kind == "table":
				if _, ok := part["rows"].([]any); !ok {
					problems = append(problems, at+" needs rows")
				}
			case kind == "image":
				pictures = append(pictures, part)
			case kind == "row" || kind == "column" || kind == "card":
				kids, ok := part["items"].([]any)
				if !ok {
					problems = append(problems, at+" needs items")
				}
				walk(kids, at+".items")
			}
		}
	}
	walk(body, "body")
	if len(problems) > 0 {
		return fmt.Errorf("the screen was not shown: %s", strings.Join(problems, "; "))
	}
	var wg sync.WaitGroup
	for _, p := range pictures[:min(len(pictures), 6)] {
		wg.Go(func() {
			url, _ := p["url"].(string)
			w, h := size(p["w"], 320), size(p["h"], 240)
			if pic, err := Fetch(ctx, url, min(w, 912), min(h, 440)); err == nil {
				p["id"], p["w"], p["h"] = s.Picture(pic), pic.Width, pic.Height
			}
			delete(p, "url")
		})
	}
	wg.Wait()
	if ui["fixed"] == nil { // laid out by the model
		ui["body"] = arrange(body, true)
	}
	s.Send(Message{"t": "canvas", "ui": ui})
	return nil
}

// Loosely reads v into out, whether the model wrote it as JSON or as text
// holding JSON, and closes what it left open.
func Loosely(v, out any) error {
	text, ok := v.(string)
	if !ok {
		data, err := json.Marshal(v)
		if err != nil {
			return err
		}
		return json.Unmarshal(data, out)
	}
	text = strings.TrimSpace(text)
	err := json.Unmarshal([]byte(text), out)
	if err == nil {
		return nil
	}
	if json.Unmarshal([]byte(balance(text)), out) == nil {
		return nil
	}
	if all := pieces(text); len(all) > 0 { // several values, one after another
		if data, e := json.Marshal(all); e == nil && json.Unmarshal(data, out) == nil {
			return nil
		}
	}
	return err
}

// pieces reads every JSON value in text, whatever stands between them, and
// joins the lists.
func pieces(text string) []any {
	var out []any
	for {
		i := strings.IndexAny(text, "[{")
		if i < 0 {
			return out
		}
		text = text[i:]
		d := json.NewDecoder(strings.NewReader(text))
		var v any
		if d.Decode(&v) != nil {
			text = text[1:]
			continue
		}
		text = text[d.InputOffset():]
		if list, ok := v.([]any); ok {
			out = append(out, list...)
		} else {
			out = append(out, v)
		}
	}
}

// Thin reports a screen with next to nothing on it.
func Thin(items []any) bool {
	if len(items) == 1 { // the answer to a sum
		if p, _ := items[0].(map[string]any); p["type"] == "number" {
			return false
		}
	}
	n := 0
	var count func([]any)
	count = func(items []any) {
		for _, i := range items {
			p, _ := i.(map[string]any)
			kids, _ := p["items"].([]any)
			switch p["type"] {
			case "list", "timeline", "bars", "balls", "table", "chart", "image":
				n += 4
			case "row", "column", "card":
				count(kids)
			case "divider", "space":
			case "text":
				text, _ := p["text"].(string)
				n += 1 + min(strings.Count(text, "\n"), 3) + len(text)/160
			default:
				n++
			}
		}
	}
	count(items)
	return n < 4
}

// balance drops brackets that close nothing and closes those left open.
func balance(text string) string {
	var b strings.Builder
	var open []byte
	quoted, escaped := false, false
	for i := range len(text) {
		c := text[i]
		switch {
		case escaped:
			escaped = false
		case quoted:
			escaped, quoted = c == '\\', c != '"'
		case c == '"':
			quoted = true
		case c == '{':
			open = append(open, '}')
		case c == '[':
			open = append(open, ']')
		case c == '}' || c == ']':
			for len(open) > 0 && open[len(open)-1] != c { // the inner ones were forgotten
				if !strings.Contains(string(open), string(c)) {
					break
				}
				b.WriteByte(open[len(open)-1])
				open = open[:len(open)-1]
			}
			if len(open) == 0 || open[len(open)-1] != c {
				continue
			}
			open = open[:len(open)-1]
		}
		b.WriteByte(c)
	}
	if quoted {
		b.WriteByte('"')
	}
	for i := len(open) - 1; i >= 0; i-- {
		b.WriteByte(open[i])
	}
	return b.String()
}

func size(v any, otherwise int) int {
	if f, ok := v.(float64); ok && f >= 40 {
		return int(f)
	}
	return otherwise
}
