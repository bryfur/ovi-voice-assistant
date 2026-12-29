package stt

import (
	"strings"
	"sync"
	"unicode"

	sherpa "github.com/k2-fsa/sherpa-onnx-go/sherpa_onnx"
)

// Words shows what is being said, while it is: sure will hardly change any
// more, guess may.
type Words func(sure, guess string)

func bare(s string) string {
	return strings.ToLower(strings.TrimFunc(s, func(r rune) bool { return !unicode.IsLetter(r) && !unicode.IsDigit(r) }))
}

// blend continues what the exact model has so far with what the quick one
// heard after it. Their clocks differ by half a second, so the words tell
// where one leaves off. The exact model's last word may still be growing.
func blend(exact, quick string) (sure, guess string) {
	a, b := strings.Fields(exact), strings.Fields(quick)
	if len(a) == 0 {
		return "", strings.Join(b, " ")
	}
	last := len(a) - 1
	// cost[j] is how badly the words of a so far fit the first j of b
	cost := make([]int, len(b)+1)
	for j := range cost {
		cost[j] = j
	}
	for i, w := range a {
		before := cost[0]
		cost[0] = i + 1
		for j, v := range b {
			same := bare(w) == bare(v) || i == last && strings.HasPrefix(bare(v), bare(w))
			c := before
			if !same {
				c++
			}
			before = cost[j+1]
			cost[j+1] = min(c, cost[j+1]+1, cost[j]+1)
		}
	}
	best := 0
	for j, c := range cost {
		if c <= cost[best] {
			best = j
		}
	}
	tail := a[last]
	if best > 0 && strings.HasPrefix(bare(b[best-1]), bare(tail)) {
		tail = b[best-1]
	}
	return strings.Join(a[:last], " "), strings.Join(append([]string{tail}, b[best:]...), " ")
}

// live tells Words about news of either model.
type live struct {
	tell Words

	mu           sync.Mutex
	exact, quick string
	said         [2]string
	over         bool
	heard        int // samples given to the quick model
	news         int // of them when it last had a new word
}

func (l *live) update(set func()) {
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.over {
		return
	}
	set()
	sure, guess := blend(l.exact, l.quick)
	if now := [2]string{sure, guess}; now != l.said {
		l.said = now
		l.tell(sure, guess)
	}
}

// pause is how long there must be no new word before a turn ends. The quick
// model is up to 0.4 s behind.
const pause = SampleRate * 7 / 10

// talking reports whether there was a new word just now.
func (l *live) talking() bool {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.quick != "" && l.heard-l.news < pause
}

// listened notes what the quick model has made of n more samples.
func (l *live) listened(n int, text string) {
	l.update(func() {
		l.heard += n
		if text != l.quick {
			l.quick, l.news = text, l.heard
		}
	})
}

// end stops the news; the transcript follows.
func (l *live) end() {
	l.mu.Lock()
	defer l.mu.Unlock()
	l.over = true
}

// sketch decodes beside the exact model, on a stream of its own.
func sketch(rec *sherpa.OnlineRecognizer, audio <-chan []float32, news func(samples int, text string)) {
	stream := sherpa.NewOnlineStream(rec)
	defer sherpa.DeleteOnlineStream(stream)
	text := ""
	for s := range audio {
		stream.AcceptWaveform(SampleRate, s)
		for rec.IsReady(stream) {
			rec.Decode(stream)
			text = rec.GetResult(stream).Text
		}
		news(len(s), text)
	}
}
