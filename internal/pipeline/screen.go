package pipeline

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"log/slog"
	"math"
	"regexp"
	"strings"
	"time"

	"github.com/bryfur/ovi-voice-assistant/internal/agent"
	"github.com/bryfur/ovi-voice-assistant/internal/config"
	"github.com/bryfur/ovi-voice-assistant/internal/device"
	"github.com/bryfur/ovi-voice-assistant/internal/info"
	"github.com/bryfur/ovi-voice-assistant/internal/ui"
)

const (
	weatherEvery = 10 * time.Minute
	stocksEvery  = 5 * time.Second
	artSize      = 360
	maxRinging   = 60 * time.Second
	maxAlarm     = 10 * time.Minute
)

// SetHome says where the device is and what its screens follow.
func (c *Connection) SetHome(home config.HomeConfig, market *info.Market) {
	c.env.Home, c.env.Market = home, market
}

// fromScreen takes a part of a message from the device's screen.
func (c *Connection) fromScreen(payload []byte) {
	if len(payload) == 0 || len(c.heard) > 1<<16 {
		c.heard = nil
		return
	}
	c.heard = append(c.heard, payload[1:]...)
	if payload[0] != 0 {
		return
	}
	var m struct {
		T, Do, Label, What, ID, Text string
		On                           bool
		Seconds                      float64
		Hour, Minute, Days, Number   int
		Volume, Brightness           int
	}
	err := json.Unmarshal(c.heard, &m)
	c.heard = nil
	if err != nil {
		slog.Warn("Unreadable screen message", "device", c.Name, "err", err)
		return
	}
	slog.Debug("Screen", "device", c.Name, "message", m.T, "do", m.Do, "id", m.ID)
	switch m.T {
	case "hello":
		c.attach()
	case "levels":
		c.env.SetLevel("volume", m.Volume)
		c.env.SetLevel("brightness", m.Brightness)
	case "watch":
		if m.What == "stocks" {
			c.watchStocks(m.On)
		}
	case "music":
		go c.musicButton(m.Do)
	case "timer":
		switch m.Do {
		case "set":
			c.env.SetTimer(time.Duration(m.Seconds)*time.Second, "")
		case "more":
			c.quiet()
			c.env.ExtendTimer(m.Label, time.Minute)
		case "cancel":
			c.quiet()
			c.env.CancelTimer(m.Label)
		}
	case "alarm":
		switch m.Do {
		case "set":
			a := agent.Alarm{Hour: min(max(m.Hour, 0), 23), Minute: min(max(m.Minute, 0), 59)}
			for d := time.Sunday; d <= time.Saturday; d++ {
				if m.Days&(1<<d) != 0 {
					a.Days = append(a.Days, d)
				}
			}
			c.env.SetAlarm(a)
		case "cancel":
			c.quiet()
			c.env.CancelAlarm(m.Number)
		case "snooze":
			c.quiet()
			c.env.Snooze(9 * time.Minute)
		}
	case "tap":
		if leaves(m.ID, m.Text) {
			c.hush()
			c.env.Screen.Send(ui.Message{"t": "show", "screen": "home"})
			return
		}
		if q, ok := strings.CutPrefix(m.ID, "say "); ok {
			c.ask(q)
			return
		}
		c.answer(agent.Tapped(m.ID, m.Text))
	case "closed": // the screen the talk is about is gone
		c.hush()
	case "say": // as if it had been said
		c.ask(m.Text)
	}
}

var leave = regexp.MustCompile(`(?i)^(?:done|close|exit|dismiss|got it|got-it|gotit|ok|okay|no|no,? thanks|finish|finished|home|back|cancel)$`)

// leaves reports whether a button only means that the user has seen enough.
func leaves(id, text string) bool {
	for _, ours := range []string{"cook", "page ", "choose ", "timer "} {
		if strings.HasPrefix(id, ours) {
			return false
		}
	}
	return leave.MatchString(strings.TrimSpace(id)) || leave.MatchString(strings.TrimSpace(text))
}

// hush ends what is being said, and lets music go on.
func (c *Connection) hush() {
	c.env.Interrupt()
	if !c.Busy() || c.env.Ringing() {
		return
	}
	go func() {
		c.stop()
		_ = c.t.SendEvent(device.EventTTSEnd, nil)
		c.continueMusic(context.Background())
	}()
}

// ask answers something as if it had been said.
func (c *Connection) ask(text string) {
	c.env.Resume()
	c.env.Screen.Send(ui.Message{"t": "voice", "heard": text})
	c.answer(text)
}

// answer speaks the reply to something that was not said aloud.
func (c *Connection) answer(text string) {
	c.start(func(ctx context.Context) {
		c.interruptMusic()
		c.speaker.Reset()
		again := c.voice.Respond(ctx, c.speaker, text, c.env)
		_ = c.speaker.Flush(ctx)
		c.mu.Lock()
		c.continuing = again
		c.mu.Unlock()
		if !again {
			c.goOn(ctx)
		}
	})
}

// attach fills the screens of a device that has just connected.
func (c *Connection) attach() {
	screen := c.env.Screen
	if screen == nil {
		screen = ui.New(c.t.SendEvent)
		c.env.Screen = screen
	}
	screen.Reset()
	c.artLock.Lock()
	c.artOf, c.artID = "", 0
	c.artLock.Unlock()
	ctx, cancel := context.WithCancel(context.Background())
	c.mu.Lock()
	if c.detach != nil {
		c.detach()
	}
	c.detach, c.screenCtx = cancel, ctx
	c.mu.Unlock()
	slog.Info("Screen attached", "device", c.Name)
	c.showTimers()
	c.showAlarms()
	go c.showMusic()
	go func() {
		for wait := time.Duration(0); ; {
			select {
			case <-ctx.Done():
				return
			case <-time.After(wait):
			}
			wait = weatherEvery
			h := c.env.Home
			if h.Latitude == 0 && h.Longitude == 0 {
				return
			}
			w, err := info.WeatherAt(ctx, info.Place{Name: h.Place, Latitude: h.Latitude, Longitude: h.Longitude}, h.Celsius)
			if err != nil {
				slog.Warn("No weather", "err", err)
				wait = 30 * time.Second
				continue
			}
			c.mu.Lock()
			c.weather = w
			c.mu.Unlock()
			screen.Update(w.Message())
			c.showAlarms() // "tomorrow" becomes "today"
		}
	}()
}

func (c *Connection) watchStocks(on bool) {
	c.mu.Lock()
	parent := c.screenCtx
	if c.unwatch != nil {
		c.unwatch()
		c.unwatch = nil
	}
	if !on || parent == nil || c.env.Market == nil {
		c.mu.Unlock()
		return
	}
	ctx, cancel := context.WithCancel(parent)
	c.unwatch = cancel
	c.mu.Unlock()
	screen, market := c.env.Screen, c.env.Market
	market.Renew()
	go func() {
		tick := time.NewTicker(stocksEvery)
		defer tick.Stop()
		for {
			if stocks, curves, err := market.Get(ctx); len(stocks) > 0 && ctx.Err() == nil {
				screen.Update(info.StocksMessage(stocks, curves))
			} else if err != nil && ctx.Err() == nil {
				slog.Warn("No stock prices", "err", err)
			}
			select {
			case <-ctx.Done():
				return
			case <-tick.C:
			}
		}
	}()
}

func (c *Connection) showTimers() {
	list := []map[string]any{}
	for _, t := range c.env.Timers() {
		list = append(list, map[string]any{"label": t.Label, "left": math.Round(t.Left().Seconds()*10) / 10, "total": t.Total.Seconds(), "ringing": t.Ringing})
	}
	c.env.Screen.Send(ui.Message{"t": "timers", "list": list})
}

// showMusic tells the screen what is playing, with its cover.
func (c *Connection) showMusic() {
	screen := c.env.Screen
	if c.player == nil || screen == nil {
		return
	}
	t := c.player.Current()
	if t == nil {
		screen.Update(ui.Message{"t": "music", "on": false})
		return
	}
	c.artLock.Lock()
	defer c.artLock.Unlock()
	m := func() ui.Message {
		m := ui.Message{"t": "music", "on": true, "paused": c.player.Paused(), "title": t.Title, "artist": t.Artist, "album": t.Album,
			"position": math.Round(c.player.Position().Seconds()), "length": t.Duration, "art": -1}
		if next := c.player.Next(); next != nil {
			m["next"] = next.Title + ", " + next.Artist
		}
		if c.artOf == t.ID {
			m["art"], m["one"], m["two"] = c.artID, c.art.One, c.art.Two
		}
		return m
	}
	screen.Update(m())
	if t.Art == "" || c.artOf == t.ID {
		return
	}
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	art, err := ui.Fetch(ctx, t.Art, artSize, artSize)
	if err != nil {
		slog.Debug("No cover", "title", t.Title, "err", err)
		return
	}
	old := c.artID
	c.art, c.artOf, c.artID = art, t.ID, screen.Picture(art)
	if now := c.player.Current(); now != nil && now.ID == t.ID {
		screen.Update(m())
	}
	if old > 0 {
		screen.Send(ui.Message{"t": "forget", "image": old})
	}
}

func (c *Connection) musicButton(do string) {
	if c.player == nil {
		return
	}
	switch do {
	case "pause":
		c.player.Pause()
	case "resume":
		c.player.Resume()
		c.player.Continue()
	case "next":
		c.player.Skip()
		c.player.Continue()
	case "stop":
		c.player.Stop()
	}
}

func (c *Connection) ringTimer(t agent.Timer) { c.ring(t.Done(), t.Due.Add(maxRinging), 0) }

// ringAlarm rises over most of a minute; words come after the first bells.
func (c *Connection) ringAlarm(a agent.Alarm) {
	if a.Reminder {
		c.ring("Here is your reminder: "+a.Label+".", a.Due.Add(maxRinging), 0)
		return
	}
	c.ring(c.alarmWords(a, time.Now()), a.Due.Add(maxAlarm), 45*time.Second)
}

func (c *Connection) alarmWords(a agent.Alarm, now time.Time) string {
	s := "It's " + now.Format("3:04 PM") + "."
	if a.Label != "" {
		s += " This is your alarm: " + a.Label + "."
	}
	if now.Hour() < 4 || now.Hour() > 10 {
		return s
	}
	s = "Good morning. " + s
	c.mu.Lock()
	w := c.weather
	c.mu.Unlock()
	if w != nil && now.Sub(w.At) < time.Hour {
		s += fmt.Sprintf(" Outside it is %.0f degrees, %s, going up to %.0f.", w.Temperature, info.Sky(w.Code), w.High)
	}
	return s
}

// ringOn goes on with what still rings, such as after the device was away.
func (c *Connection) ringOn() {
	for _, a := range c.env.Alarms() {
		if a.Ringing {
			c.ringAlarm(a)
			return
		}
	}
	for _, t := range c.env.Timers() {
		if t.Ringing {
			c.ringTimer(t)
			return
		}
	}
}

// ring says words and chimes until someone stops it or its time is over.
// With rising it starts softly, and with bells instead of words.
func (c *Connection) ring(words string, end time.Time, rising time.Duration) {
	c.start(func(ctx context.Context) {
		c.interruptMusic()
		c.speaker.Reset()
		began, rate := time.Now(), c.voice.Rate()
		if least := began.Add(20 * time.Second); end.Before(least) {
			end = least
		}
		if rising == 0 {
			c.voice.Announce(ctx, c.speaker, words)
			_ = c.speaker.Flush(ctx)
		}
		for n := 1; time.Now().Before(end) && ctx.Err() == nil && c.env.Ringing(); n++ {
			loud := 1.0
			if rising > 0 {
				loud = min(1, 0.15+0.85*float64(time.Since(began))/float64(rising))
			}
			if c.speaker.SendEvent(ctx, device.EventTTSStart, nil) != nil || c.speaker.SendAudio(ctx, chime(rate, loud)) != nil {
				return // it is away; ringOn when it is back
			}
			_ = c.speaker.Flush(ctx)
			_ = c.speaker.SendEvent(ctx, device.EventTTSEnd, nil)
			if rising > 0 && n%12 == 4 {
				c.voice.Announce(ctx, c.speaker, words)
				_ = c.speaker.Flush(ctx)
			}
			select {
			case <-ctx.Done():
			case <-time.After(900 * time.Millisecond):
			}
		}
		if ctx.Err() == nil {
			c.env.Silence()
			c.continueMusic(ctx)
		}
	})
}

func (c *Connection) showAlarms() {
	list, now := []map[string]any{}, time.Now()
	for _, a := range c.env.Alarms() {
		days := 0
		for _, d := range a.Days {
			days |= 1 << d
		}
		list = append(list, map[string]any{"id": a.ID, "label": a.Label, "hour": a.Hour, "minute": a.Minute, "when": a.When(now), "days": days, "ringing": a.Ringing, "reminder": a.Reminder})
	}
	c.env.Screen.Send(ui.Message{"t": "alarms", "list": list})
}

// quiet ends a ringing timer's noise.
func (c *Connection) quiet() {
	if !c.env.Ringing() {
		return
	}
	go func() {
		c.stop()
		_ = c.t.SendEvent(device.EventTTSEnd, nil)
		c.continueMusic(context.Background())
	}()
}

// chime is three notes of a bell, 16 bits mono.
func chime(rate int, loud float64) []byte {
	notes := []struct{ at, pitch float64 }{{0, 1046.5}, {0.16, 1318.5}, {0.32, 1568}}
	n := int(1.5 * float64(rate))
	out := make([]byte, 0, 2*n)
	for i := range n {
		now, v := float64(i)/float64(rate), 0.0
		for _, note := range notes {
			if t := now - note.at; t >= 0 {
				w := 2 * math.Pi * note.pitch * t
				v += (math.Sin(w) + 0.35*math.Sin(2.76*w)*math.Exp(-6*t) + 0.18*math.Sin(5.4*w)*math.Exp(-12*t)) * math.Exp(-3.6*t) * min(t*400, 1)
			}
		}
		out = binary.LittleEndian.AppendUint16(out, uint16(int16(6500*loud*v)))
	}
	return out
}
