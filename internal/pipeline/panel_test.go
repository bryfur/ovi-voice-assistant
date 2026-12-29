package pipeline

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/bryfur/ovi-voice-assistant/internal/agent"
	"github.com/bryfur/ovi-voice-assistant/internal/config"
	"github.com/bryfur/ovi-voice-assistant/internal/device"
)

// The whole server against a pretend panel on a real TCP link: only the
// models are fakes. These are the things a user does.

// model answers by what the user said; every reply is a step: text, or a
// tool call written as "tool{arguments}".
type model map[string][]string

func (m model) serve(t *testing.T) string {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Messages []struct{ Role, Content string }
		}
		_ = json.NewDecoder(r.Body).Decode(&req)
		step, asked := 0, ""
		for _, x := range req.Messages {
			if x.Role == "user" {
				asked = x.Content
			}
			if x.Role == "assistant" {
				step++
			}
		}
		if _, now, ok := strings.Cut(asked, "End of the reference.)\n\n"); ok {
			asked = now
		}
		asked, _, _ = strings.Cut(asked, "\n[")
		say := "I have no answer to " + asked
		if steps := m[asked]; step < len(steps) {
			say = steps[step]
		}
		w.Header().Set("Content-Type", "text/event-stream")
		chunk := func(delta map[string]any, end any) {
			b, _ := json.Marshal(map[string]any{"id": "c", "object": "chat.completion.chunk", "model": "m", "choices": []any{map[string]any{"index": 0, "delta": delta, "finish_reason": end}}})
			fmt.Fprintf(w, "data: %s\n\n", b)
		}
		if name, args, ok := strings.Cut(say, "{"); ok && !strings.Contains(name, " ") {
			chunk(map[string]any{"role": "assistant", "tool_calls": []any{map[string]any{"index": 0, "id": "1", "type": "function", "function": map[string]any{"name": name, "arguments": "{" + args}}}}, nil)
			chunk(map[string]any{}, "tool_calls")
		} else {
			for _, word := range strings.SplitAfter(say, " ") {
				chunk(map[string]any{"role": "assistant", "content": word}, nil)
			}
			chunk(map[string]any{}, "stop")
		}
		fmt.Fprint(w, "data: [DONE]\n\n")
	}))
	t.Cleanup(srv.Close)
	return srv.URL
}

type seen struct {
	kind string // the event's name, "AUDIO", or the "t" of a screen message
	msg  map[string]any
	size int
}

// panel is the device's side of the link.
type panel struct {
	t    *testing.T
	ln   net.Listener
	conn *Connection
	stt  *fakeSTT

	mu   sync.Mutex
	link net.Conn
	log  []seen
	news chan struct{}
	at   int // what expect has already looked at
	said int // and what spoken has
}

func newPanel(t *testing.T, m model) *panel {
	t.Helper()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	p := &panel{t: t, ln: ln, stt: &fakeSTT{speech: true}, news: make(chan struct{}, 1)}
	brain := agent.New(config.LLMConfig{BaseURL: m.serve(t), APIKey: "x", Model: "m", Reasoning: true})
	if err := brain.Load(); err != nil {
		t.Fatal(err)
	}
	port := ln.Addr().(*net.TCPAddr).Port
	go p.accept()
	p.conn, err = NewConnection(device.NewWiFi("127.0.0.1", port), "pcm", &VoiceAssistant{STT: p.stt, TTS: &slowTTS{delay: time.Millisecond}, Agent: brain}, nil)
	if err != nil {
		t.Fatal(err)
	}
	p.conn.SetupDelay = 0
	if err := p.conn.Start(); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		_ = p.conn.Stop()
		_ = ln.Close()
	})
	p.expect("AUDIO_CONFIG")
	p.tell(map[string]any{"t": "hello"})
	p.expect("alarms")
	return p
}

func (p *panel) accept() {
	for {
		c, err := p.ln.Accept()
		if err != nil {
			return
		}
		p.mu.Lock()
		p.link = c
		p.mu.Unlock()
		p.read(c)
	}
}

func (p *panel) read(c net.Conn) {
	var text []byte
	for {
		var head [2]byte
		if _, err := io.ReadFull(c, head[:]); err != nil {
			return
		}
		body := make([]byte, binary.LittleEndian.Uint16(head[:]))
		if _, err := io.ReadFull(c, body); err != nil {
			return
		}
		s := seen{size: len(body)}
		switch e := device.Event(body[0]); {
		case body[0] == 0x21:
			s.kind = "AUDIO"
		case e == device.EventUI:
			if text = append(text, body[2:]...); body[1] != 0 {
				p.add(seen{kind: "part", size: len(body)})
				continue
			}
			if err := json.Unmarshal(text, &s.msg); err != nil {
				p.t.Errorf("the screen got broken JSON: %v", err)
			}
			s.kind, text = fmt.Sprint(s.msg["t"]), nil
		default:
			s.kind = e.String()
		}
		p.add(s)
	}
}

func (p *panel) add(s seen) {
	p.mu.Lock()
	p.log = append(p.log, s)
	p.mu.Unlock()
	select {
	case p.news <- struct{}{}:
	default:
	}
}

func (p *panel) send(kind byte, payload []byte) {
	p.mu.Lock()
	defer p.mu.Unlock()
	b := binary.LittleEndian.AppendUint16(nil, uint16(1+len(payload)))
	_, _ = p.link.Write(append(append(b, kind), payload...))
}

// tell sends a message of the screen, in parts as the firmware does.
func (p *panel) tell(m map[string]any) {
	b, _ := json.Marshal(m)
	for len(b) > 0 {
		n := min(len(b), 240)
		more := byte(0)
		if n < len(b) {
			more = 1
		}
		p.send(byte(device.EventUI), append([]byte{more}, b[:n]...))
		b = b[n:]
	}
}

func (p *panel) say(text string) { p.tell(map[string]any{"t": "say", "text": text}) }
func (p *panel) tap(id string)   { p.tell(map[string]any{"t": "tap", "id": id, "text": id}) }

// wake says the wake word and then text.
func (p *panel) wake(text string) {
	p.stt.transcript = text
	p.send(byte(device.EventWakeWord), wakePayload(1000, 10, "hey_ovi"))
}

const patience = 5 * time.Second

// expect waits for something to arrive after what was expected before.
func (p *panel) expect(kind string, that ...func(map[string]any) bool) seen {
	p.t.Helper()
	deadline := time.After(patience)
	for {
		p.mu.Lock()
		for ; p.at < len(p.log); p.at++ {
			s := p.log[p.at]
			if s.kind == kind && (len(that) == 0 || that[0](s.msg)) {
				p.at++
				p.mu.Unlock()
				return s
			}
		}
		p.mu.Unlock()
		select {
		case <-p.news:
		case <-deadline:
			p.t.Fatalf("no %s came. All that did:\n%s", kind, p.story())
		}
	}
}

// never makes sure that nothing of a kind comes for a while.
func (p *panel) never(kind string, within time.Duration) {
	p.t.Helper()
	p.mu.Lock()
	from := len(p.log)
	p.mu.Unlock()
	time.Sleep(within)
	p.mu.Lock()
	defer p.mu.Unlock()
	for _, s := range p.log[from:] {
		if s.kind == kind {
			p.t.Fatalf("%s came", kind)
		}
	}
}

// spoken waits for the end of a reply and returns its words.
func (p *panel) spoken() string {
	p.t.Helper()
	p.expect("TTS_END")
	p.mu.Lock()
	defer p.mu.Unlock()
	from := p.said
	p.said = p.at
	var b strings.Builder
	for _, s := range p.log[from:p.at] {
		if s.kind == "voice" && s.msg["more"] != nil {
			b.WriteString(fmt.Sprint(s.msg["more"]))
		}
	}
	return strings.TrimSpace(b.String())
}

func (p *panel) biggest() (n int) {
	p.mu.Lock()
	defer p.mu.Unlock()
	for _, s := range p.log {
		n = max(n, s.size)
	}
	return n
}

func (p *panel) story() string {
	p.mu.Lock()
	defer p.mu.Unlock()
	var b strings.Builder
	for _, s := range p.log {
		m, _ := json.Marshal(s.msg)
		fmt.Fprintf(&b, "  %s %.200s\n", s.kind, m)
	}
	return b.String()
}

func list(m map[string]any) []any { l, _ := m["list"].([]any); return l }
func count(n int) func(map[string]any) bool {
	return func(m map[string]any) bool { return len(list(m)) == n }
}
func ringing(m map[string]any) bool {
	for _, x := range list(m) {
		if x.(map[string]any)["ringing"] == true {
			return true
		}
	}
	return false
}
func screen(name string) func(map[string]any) bool {
	return func(m map[string]any) bool { return m["screen"] == name }
}
func contains(s string) func(map[string]any) bool {
	return func(m map[string]any) bool { b, _ := json.Marshal(m); return strings.Contains(string(b), s) }
}

func alarmDue(at time.Time) agent.Alarm {
	return agent.Alarm{Label: "now", Due: at, Hour: at.Hour(), Minute: at.Minute()}
}
