package agent

import (
	"context"
	"strconv"
	"strings"
	"unicode"
	"unicode/utf8"
)

// The parts screens are made of, see ui.Description.

func part(kind string, more ...any) map[string]any {
	p := map[string]any{"type": kind}
	for i := 0; i+1 < len(more); i += 2 {
		p[more[i].(string)] = more[i+1]
	}
	return p
}

func words(text, size, color string) map[string]any {
	return part("text", "text", text, "size", size, "color", color)
}

func button(text, icon, tap string) map[string]any {
	return part("button", "text", text, "icon", icon, "tap", tap)
}

// anys is a list for a part to hold.
func anys[T any](from []T) []any {
	out := make([]any, len(from))
	for i, v := range from {
		out[i] = v
	}
	return out
}

// capital starts s with a capital letter, but for names such as iPhone.
func capital(s string) string {
	first, n := utf8.DecodeRuneInString(s)
	if second, _ := utf8.DecodeRuneInString(s[n:]); n == 0 || unicode.IsUpper(second) {
		return s
	}
	return string(unicode.ToUpper(first)) + s[n:]
}

// draw shows a screen of Ovi's own making.
func (e *Env) draw(ctx context.Context, title, accent string, body ...any) {
	if e.Screen != nil {
		_ = e.Screen.Compose(ctx, map[string]any{"title": title, "accent": accent, "body": body, "fixed": true})
		e.drawn = true
	}
}

// figure writes a value with its unit: "142,984 km", "$1.2 billion".
func figure(v float64, unit string) string {
	big := ""
	for _, u := range []struct {
		size float64
		name string
	}{{1e12, " trillion"}, {1e9, " billion"}, {1e7, " million"}} {
		if v >= u.size {
			if u.size == 1e7 {
				u.size = 1e6
			}
			v, big = v/u.size, u.name
			break
		}
	}
	s := strconv.FormatFloat(v, 'f', -1, 64)
	if v != float64(int64(v)) {
		s = strings.TrimSuffix(strconv.FormatFloat(v, 'f', 1, 64), ".0")
	}
	whole, rest, _ := strings.Cut(s, ".")
	for i := len(whole) - 3; i > 0; i -= 3 {
		whole = whole[:i] + "," + whole[i:]
	}
	if s = whole; rest != "" {
		s += "." + rest
	}
	switch s += big; {
	case unit == "$" || unit == "€" || unit == "£":
		return unit + s
	case unit == "%" || unit == "":
		return s + unit
	}
	return s + " " + unit
}
