package pipeline

import (
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/bryfur/ovi-voice-assistant/internal/device"
)

func TestPanelHearsAndIsAnswered(t *testing.T) {
	t.Parallel()
	p := newPanel(t, model{"what is two plus two": {"It is four. "}})

	p.wake("what is two plus two")

	p.expect("VAD_START")
	p.expect("voice", contains(`"guess":"what is two plus two"`))
	p.expect("MIC_STOP")
	p.expect("voice", contains(`"heard":"what is two plus two"`))
	p.expect("TTS_START")
	p.expect("AUDIO")
	p.expect("TTS_END")
}

func TestPanelIsAskedBack(t *testing.T) {
	t.Parallel()
	p := newPanel(t, model{"set a timer": {"How long? [LISTEN]"}, "ten minutes": {`set_timer{"minutes": 10}`}})

	p.wake("set a timer")
	said := p.spoken()
	p.expect("CONTINUE")
	p.wake("ten minutes") // the device goes on listening
	set := p.expect("timers", count(1))

	if said != "How long?" || list(set.msg)[0].(map[string]any)["total"] != 600.0 {
		t.Fatalf("%q %v", said, set.msg)
	}
}

func TestPanelHearsNothing(t *testing.T) {
	t.Parallel()
	p := newPanel(t, nil)

	p.wake("")

	p.expect("ERROR")
}

func TestPanelSetsTimersByTouch(t *testing.T) {
	t.Parallel()
	p := newPanel(t, nil)

	p.tell(map[string]any{"t": "timer", "do": "set", "seconds": 60})
	p.expect("timers", count(1))
	p.tell(map[string]any{"t": "timer", "do": "more", "label": ""})
	longer := p.expect("timers", func(m map[string]any) bool {
		return len(list(m)) == 1 && list(m)[0].(map[string]any)["total"].(float64) > 100
	})
	p.tell(map[string]any{"t": "timer", "do": "cancel", "label": ""})
	p.expect("timers", count(0))

	if left := list(longer.msg)[0].(map[string]any)["left"].(float64); left < 110 || left > 121 {
		t.Fatalf("%v left", left)
	}
}

func TestPanelRingsUntilItIsStopped(t *testing.T) {
	t.Parallel()
	p := newPanel(t, nil)

	p.tell(map[string]any{"t": "timer", "do": "set", "seconds": 0})
	p.expect("timers", ringing)
	p.expect("TTS_START") // the words
	p.expect("TTS_START") // the chime
	p.send(byte(device.EventStop), nil)
	p.expect("timers", count(0))
	p.expect("TTS_END")
	p.never("AUDIO", 1200*time.Millisecond)
}

func TestPanelSnoozesAndRepeatsAlarms(t *testing.T) {
	t.Parallel()
	p := newPanel(t, nil)
	now := time.Now()

	p.tell(map[string]any{"t": "alarm", "do": "set", "hour": 7, "minute": 30, "days": 127})
	set := p.expect("alarms", count(1))
	env := p.conn.Env()
	env.SetAlarm(alarmDue(now))
	p.expect("alarms", ringing)
	p.expect("AUDIO")
	p.tell(map[string]any{"t": "alarm", "do": "snooze"})
	p.expect("alarms", contains("Snoozed until"))
	for _, a := range env.Alarms() {
		p.tell(map[string]any{"t": "alarm", "do": "cancel", "number": a.ID})
	}
	p.expect("alarms", count(0))

	if a := list(set.msg)[0].(map[string]any); a["when"] != "Every day" || a["hour"] != 7.0 || a["minute"] != 30.0 {
		t.Fatalf("%v", a)
	}
}

func TestPanelStopsAnAlarmBySaying(t *testing.T) {
	t.Parallel()
	p := newPanel(t, model{"what time is it": {"Noon."}})

	p.conn.Env().SetAlarm(alarmDue(time.Now()))
	p.expect("alarms", ringing)
	p.expect("AUDIO")
	p.wake("what time is it")
	p.expect("voice", contains("Noon"))
	p.expect("TTS_END")
	p.expect("TTS_START") // it goes on ringing
	p.wake("okay, stop")
	p.expect("alarms", count(0))
	p.expect("voice", contains("Okay"))
	p.expect("TTS_END")
	p.never("AUDIO", 1200*time.Millisecond)
}

func TestPanelComesBackInTheMiddleOfAnAlarm(t *testing.T) {
	t.Parallel()
	p := newPanel(t, nil)

	p.conn.Env().SetAlarm(alarmDue(time.Now()))
	p.expect("AUDIO")
	p.mu.Lock()
	_ = p.link.Close()
	p.mu.Unlock()
	p.expect("AUDIO_CONFIG") // connected again
	p.tell(map[string]any{"t": "hello"})
	p.expect("alarms", ringing)
	p.expect("AUDIO")
}

const quiz = `show_ui{"aloud": "Here we go.", "title": "Quiz", "pages": [
	{"aloud": "One?", "body": [{"type": "text", "text": "One?"}, {"type": "choices", "items": ["A", "B"], "answer": "B", "why": "Because."}]},
	{"aloud": "Two?", "body": [{"text": "Two?"}, {"items": ["C", "D"], "answer": "C"}]}]}`

func TestPanelPlaysAQuizByTouch(t *testing.T) {
	t.Parallel()
	p := newPanel(t, model{"quiz me": {quiz}})

	p.say("quiz me")
	p.expect("canvas", contains(`"choose 1"`))
	opening := p.spoken()
	p.tap("choose 1")
	p.expect("canvas", contains(`"mint"`))
	right := p.spoken()
	p.tap("page 1")
	p.expect("canvas", contains("Two?"))
	p.spoken()
	p.tap("choose 1")
	p.spoken()
	p.tap("page 2")
	p.expect("canvas", contains("1 / 2"))

	if opening != "Here we go.\nOne?" || right != "Right! Because." {
		t.Fatalf("%q %q", opening, right)
	}
}

const tale = `show_ui{"aloud": "Once.", "auto": true, "title": "Tale", "pages": [{"aloud": "First.", "body": [{"type": "picture", "name": "star", "text": "First."}]},
	{"aloud": "Second.", "body": [{"type": "picture", "name": "cat", "text": "Second."}]}, {"aloud": "Third.", "body": [{"type": "picture", "name": "dog", "text": "Third."}]}]}`

func TestPanelIsReadAStory(t *testing.T) {
	t.Parallel()
	p := newPanel(t, model{"tell me a story": {tale}, "who are you": {"Ovi."}})

	p.say("tell me a story")
	p.expect("canvas", contains("First."))
	p.expect("canvas", contains("Second.")) // turned by itself
	p.wake("who are you")
	p.expect("voice", contains("Ovi."))
	p.expect("TTS_END")

	p.never("canvas", 900*time.Millisecond) // it has been interrupted
}

func TestPanelClosesWhatIsTalkedAbout(t *testing.T) {
	t.Parallel()
	long := strings.Repeat("This is one more long sentence about it. ", 400)
	p := newPanel(t, model{"explain": {`show_ui{"title": "It", "body": [{"type": "list", "items": ["a", "b"]}]}`, long}})

	p.say("explain")
	p.expect("canvas")
	p.expect("AUDIO")
	p.tell(map[string]any{"t": "closed"})
	p.expect("TTS_END")
	p.never("AUDIO", 300*time.Millisecond)
	p.tap("done")
	p.expect("show", screen("home"))
	p.never("voice", 200*time.Millisecond) // and the model is not asked about it
}

func TestPanelGetsBigScreensInPieces(t *testing.T) {
	t.Parallel()
	var rows []string
	for i := range 300 {
		rows = append(rows, fmt.Sprintf(`{"text": "Row %d", "detail": "%s"}`, i, strings.Repeat("ü", 40)))
	}
	p := newPanel(t, model{"show me a lot": {`show_ui{"aloud": "All.", "title": "Lot", "body": [{"type": "list", "items": [` + strings.Join(rows, ",") + `]}]}`}})

	p.say("show me a lot")
	p.expect("canvas", contains("Row 299"))

	if n := p.biggest(); n > 4094 {
		t.Fatalf("a frame of %d bytes", n)
	}
}

func TestPanelSendsNonsense(t *testing.T) {
	t.Parallel()
	p := newPanel(t, model{"hello": {"Hello."}})

	p.send(byte(device.EventUI), nil)
	p.send(byte(device.EventUI), []byte{0, '{', '{'})
	p.send(byte(device.EventUI), []byte("\x00[1, 2]"))
	p.send(0xEE, []byte("what"))
	p.send(byte(device.EventMicConfig), []byte{1})
	p.tell(map[string]any{"t": "timer", "do": "cancel", "label": "none"})
	p.tell(map[string]any{"t": "alarm", "do": "cancel", "number": 99})
	p.tap("choose 7")
	p.say("hello")

	p.expect("voice", contains("Hello."))
}

func TestPanelTurnsItUp(t *testing.T) {
	t.Parallel()
	p := newPanel(t, model{"louder": {`set_device{"what": "volume", "change": "up"}`}, "good night": {`set_device{"what": "screen off"}`}})

	p.tell(map[string]any{"t": "levels", "volume": 40, "brightness": 80})
	p.say("louder")
	p.expect("set", contains(`"value":55`))
	p.spoken()
	p.say("good night")
	p.expect("set", contains(`"key":"screen"`))
}

func TestPanelIsInterrupted(t *testing.T) {
	t.Parallel()
	p := newPanel(t, model{"talk": {strings.Repeat("On and on it goes without an end. ", 400)}, "what is up": {"Nothing much."}})

	p.say("talk")
	p.expect("AUDIO")
	p.wake("what is up")

	p.expect("voice", contains("Nothing"))
	p.expect("TTS_START")
	p.expect("TTS_END")
	p.never("AUDIO", 300*time.Millisecond)
}
