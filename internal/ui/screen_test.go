package ui

import (
	"context"
	"encoding/json"
	"fmt"
	"image"
	"image/color"
	"strings"
	"testing"

	"github.com/bryfur/ovi-voice-assistant/internal/device"
)

type wire struct {
	texts []string
	part  []byte
	bytes int
}

func (w *wire) send(e device.Event, b []byte) error {
	if len(b) > 4093 {
		panic("frame too large for the device")
	}
	if e == device.EventPicture {
		w.bytes += len(b) - 10
		return nil
	}
	w.part = append(w.part, b[1:]...)
	if b[0] == 0 {
		w.texts = append(w.texts, string(w.part))
		w.part = nil
	}
	return nil
}

func TestLongMessagesAreSplitAndNewsIsSentOnce(t *testing.T) {
	w := &wire{}
	s := New(w.send)

	s.Send(Message{"t": "x", "text": strings.Repeat("ä", 9000)})
	s.Update(Message{"t": "music", "on": false})
	s.Update(Message{"t": "music", "on": false})
	s.Update(Message{"t": "music", "on": true})
	var none *Screen
	none.Send(Message{"t": "x"})

	if len(w.texts) != 3 || !json.Valid([]byte(w.texts[0])) || len(w.texts[0]) < 18000 {
		t.Fatalf("got %d messages", len(w.texts))
	}
}

func TestComposeTellsTheModelWhatIsWrong(t *testing.T) {
	w := &wire{}
	s := New(w.send)

	empty := s.Compose(context.Background(), map[string]any{"title": "x"})
	bad := s.Compose(context.Background(), map[string]any{"body": []any{map[string]any{"type": "row", "items": []any{map[string]any{"type": "wheel"}}}, map[string]any{"type": "chart"}}})
	good := s.Compose(context.Background(), map[string]any{"body": []any{"Just words", map[string]any{"type": "text", "text": "Hello"}}})

	if empty == nil || bad == nil || !strings.Contains(bad.Error(), "wheel") || !strings.Contains(bad.Error(), "body[1]") {
		t.Fatalf("empty=%v bad=%v", empty, bad)
	}
	if good != nil || len(w.texts) != 1 || !strings.Contains(w.texts[0], `"text":"Just words"`) {
		t.Fatalf("good=%v sent=%v", good, w.texts)
	}
}

func TestPrepareScalesAndPicksColors(t *testing.T) {
	img := image.NewRGBA(image.Rect(0, 0, 60, 30))
	for y := range 30 {
		for x := range 60 {
			img.Set(x, y, color.RGBA{200, 20, 20, 255})
			if x > 35 {
				img.Set(x, y, color.RGBA{20, 40, 190, 255})
			}
		}
	}
	w := &wire{}

	p := Prepare(img, 48, 48)
	id := New(w.send).Picture(p)

	if len(p.Pixels) != 48*48*2 || id != 1 || w.bytes != len(p.Pixels) {
		t.Fatalf("pixels=%d id=%d sent=%d", len(p.Pixels), id, w.bytes)
	}
	if !strings.HasPrefix(p.One, "#EB") || !strings.HasSuffix(p.Two, "EB") {
		t.Fatalf("colors %s and %s", p.One, p.Two)
	}
}

func TestLooselyRepairsWhatModelsWrite(t *testing.T) {
	for _, in := range []any{[]any{map[string]any{"type": "text"}}, `[{"type":"text"}]`, `[{"type":"row","items":[{"type":"text"}]`, `[{"type":"card","items":[{"type":"text"}}]`, `[{"type":"text"}]}`} {
		var body []any
		if err := Loosely(in, &body); err != nil || len(body) != 1 {
			t.Errorf("%v: %v, %v", in, body, err)
		}
	}
}

func TestArrangePutsThingsSideBySide(t *testing.T) {
	part := func(kind string, more ...string) any {
		p := map[string]any{"type": kind}
		for i := 0; i+1 < len(more); i += 2 {
			p[more[i]] = more[i+1]
		}
		return p
	}
	recipe := arrange([]any{part("text", "size", "huge"), part("number", "value", "25"), part("number", "value", "2"), part("card"), part("card"), part("button"), part("button")}, true)
	guide := arrange([]any{part("number", "value", "1", "label", "Heat"), part("text", "text", "To 400"), part("number", "value", "2", "label", "Bake"), part("text", "text", "12 minutes")}, true)
	lines := arrange([]any{part("text", "text", "1. Heat\n2. Bake")}, true)

	kinds := func(items []any) (s string) {
		for _, i := range items {
			p := i.(map[string]any)
			s += p["type"].(string) + " "
			if kids, ok := p["items"].([]any); ok {
				s += fmt.Sprint(len(kids)) + " "
			}
		}
		return
	}
	if got := kinds(recipe); got != "row 3 row 2 row 2 " {
		t.Errorf("recipe: %s", got)
	}
	if got := kinds(guide); got != "list 2 " {
		t.Errorf("guide: %s", got)
	}
	if got := kinds(lines); got != "list 2 " {
		t.Errorf("lines: %s", got)
	}
}

func TestPiecesAreJoinedAndThinScreensNoticed(t *testing.T) {
	var body []any
	err := Loosely(`[{"type":"text","text":"Soup"}],[{"type":"card","items":[]}], {"type":"list","items":[]}}`, &body)

	if err != nil || len(body) != 3 {
		t.Fatalf("%v, %v", body, err)
	}
	if !Thin(body[:1]) || Thin(body) {
		t.Fatal("thin screens are not told from full ones")
	}
}

func TestListsKeepOnlyRows(t *testing.T) {
	row := func(s string) any { return map[string]any{"icon": "info", "text": s} }
	out := arrange([]any{map[string]any{"type": "list", "items": []any{row("Mars"), row("Venus"), row("Earth"), map[string]any{"type": "button", "text": "Done", "tap": "done"}}}}, true)

	list := out[0].(map[string]any)["items"].([]any)
	if len(out) != 2 || len(list) != 3 || out[1].(map[string]any)["type"] != "button" || list[0].(map[string]any)["icon"] != nil {
		t.Fatalf("%v", out)
	}
}

func TestPagesOneAfterAnother(t *testing.T) {
	var pages []struct{ Aloud string }

	err := Loosely(`{"aloud": "One."}, {"aloud": "Two."}`, &pages)

	if err != nil || len(pages) != 2 || pages[1].Aloud != "Two." {
		t.Fatalf("%v %v", pages, err)
	}
}
