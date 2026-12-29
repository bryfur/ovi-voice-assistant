package ui

import (
	"fmt"
	"regexp"
	"strings"
)

// Arrange lays out what a model made. Models stack everything in one column; it puts what belongs together
// side by side: figures in a row, cards beside each other, a headline next to
// its figures, and numbered lines in a list.
func Arrange(items []any) []any { return arrange(items, true) }

func arrange(items []any, top bool) []any {
	var out []any
	kind := func(v any) string {
		p, _ := v.(map[string]any)
		k, _ := p["type"].(string)
		return k
	}
	for _, item := range items {
		if p, ok := item.(map[string]any); ok {
			if kids, ok := p["items"].([]any); ok && kind(p) != "list" {
				p["items"] = arrange(kids, false)
			}
			if kind(p) == "text" {
				item = steps(p)
			}
			if kind(p) == "list" {
				list, others := rows(p)
				out = append(out, list)
				out = append(out, arrange(others, false)...)
				continue
			}
			if kind(p) == "row" || kind(p) == "column" { // of one is none
				if kids, _ := p["items"].([]any); len(kids) == 1 {
					item = kids[0]
				}
			}
		}
		out = append(out, item)
	}
	out = numbered(out, kind)

	small := map[string]bool{"number": true, "ring": true, "button": true, "icon": true}
	group := func(match func(string) bool, most int, gap float64) {
		var next []any
		for i := 0; i < len(out); {
			j := i
			for j < len(out) && j-i < most && match(kind(out[j])) && (j == i || kind(out[j]) == kind(out[i])) {
				j++
			}
			if j-i > 1 {
				next = append(next, map[string]any{"type": "row", "items": append([]any{}, out[i:j]...), "gap": gap})
				i = j
			} else {
				next = append(next, out[i])
				i++
			}
		}
		out = next
	}
	group(func(k string) bool { return small[k] }, 5, 40)
	if top {
		group(func(k string) bool { return k == "card" || k == "chart" }, 3, 18)
		out = headline(out, kind)
	}
	return out
}

// rows takes out of a list what is no row, such as a button, and icons that
// say nothing as they are all the same.
func rows(list map[string]any) (map[string]any, []any) {
	items, _ := list["items"].([]any)
	var in, others []any
	icons := map[any]bool{}
	for _, i := range items {
		p, ok := i.(map[string]any)
		if k, _ := p["type"].(string); ok && k != "" && k != "text" && k != "row" && p["text"] != nil && p["tap"] != nil || p["items"] != nil {
			others = append(others, i)
			continue
		}
		if ok {
			icons[p["icon"]] = true
		}
		in = append(in, i)
	}
	if len(icons) == 1 && len(in) > 2 {
		for _, i := range in {
			if p, ok := i.(map[string]any); ok && (p["icon"] == "info" || p["icon"] == "list") {
				delete(p, "icon")
			}
		}
	}
	list["items"] = in
	return list, others
}

// headline puts the figures that follow a title beside it.
func headline(items []any, kind func(any) string) []any {
	first, _ := first(items)
	if kind(first) != "text" || (first["size"] != "huge" && first["size"] != "title") {
		return items
	}
	words := 1
	if second, ok := at(items, 1); ok && kind(second) == "text" && second["size"] != "huge" && second["size"] != "title" {
		words = 2
	}
	figures, ok := at(items, words)
	if !ok {
		return items
	}
	beside := []any{figures}
	if kind(figures) == "row" {
		beside, _ = figures["items"].([]any)
	}
	if len(beside) == 0 || len(beside) > 3 {
		return items
	}
	for _, b := range beside {
		if k := kind(b); k != "number" && k != "ring" && k != "icon" && k != "image" {
			return items
		}
	}
	row := append([]any{map[string]any{"type": "column", "items": append([]any{}, items[:words]...)}}, beside...)
	return append([]any{map[string]any{"type": "row", "items": row, "gap": 44.0}}, items[words+1:]...)
}

func first(items []any) (map[string]any, bool) { return at(items, 0) }

func at(items []any, i int) (map[string]any, bool) {
	if i >= len(items) {
		return nil, false
	}
	p, ok := items[i].(map[string]any)
	return p, ok
}

var stepLine = regexp.MustCompile(`^\s*(\d+)[.):]\s+(.+)$`)

// steps turns "1. Do this\n2. Do that" into a list.
func steps(text map[string]any) any {
	s, _ := text["text"].(string)
	lines := strings.Split(strings.TrimSpace(s), "\n")
	if len(lines) < 2 {
		return text
	}
	var rows []any
	for _, l := range lines {
		m := stepLine.FindStringSubmatch(l)
		if m == nil {
			return text
		}
		rows = append(rows, map[string]any{"mark": m[1], "text": m[2]})
	}
	return map[string]any{"type": "list", "items": rows, "bare": true}
}

// numbered joins a run of number 1, words, number 2, words into a list.
func numbered(items []any, kind func(any) string) []any {
	var out []any
	for i := 0; i < len(items); {
		var rows []any
		j := i
		for n := 1; j < len(items); n++ {
			p, _ := at(items, j)
			value := strings.TrimRight(fmt.Sprint(p["value"]), ".")
			if kind(p) != "number" || value != fmt.Sprint(n) {
				break
			}
			row := map[string]any{"mark": value}
			var words []string
			for _, key := range []string{"label", "unit"} {
				if s, _ := p[key].(string); s != "" {
					words = append(words, s)
				}
			}
			for j++; j < len(items) && kind(items[j]) == "text"; j++ {
				t, _ := at(items, j)
				words = append(words, strings.ReplaceAll(fmt.Sprint(t["text"]), "\n", ". "))
			}
			if len(words) < 2 { // "1 onion, 2 carrots" are amounts, not steps
				rows = nil
				break
			}
			row["text"] = words[0]
			if len(words) > 1 {
				row["detail"] = strings.Join(words[1:], ". ")
			}
			rows = append(rows, row)
		}
		if len(rows) >= 2 {
			out = append(out, map[string]any{"type": "list", "items": rows})
			i = j
			continue
		}
		out = append(out, items[i])
		i++
	}
	return out
}
