// Package ui is a device's screen as the server sees it: messages that fill
// the built-in screens, pictures, and screens the model lays out itself.
package ui

import (
	"encoding/binary"
	"encoding/json"
	"log/slog"
	"sync"

	"github.com/bryfur/ovi-voice-assistant/internal/device"
)

// chunk is how much of a message fits a frame, headers aside.
const chunk = 4000

// Screen sends to one device's screen. A nil Screen has none: everything
// sent to it is dropped.
type Screen struct {
	send func(device.Event, []byte) error

	mu       sync.Mutex
	pictures int
	last     map[string]string // the last message of each kind, to send only news
}

// New makes a screen that sends through a device's transport.
func New(send func(device.Event, []byte) error) *Screen {
	return &Screen{send: send, last: map[string]string{}}
}

// Reset forgets what the screen has been told: the device has started anew.
func (s *Screen) Reset() {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.last = map[string]string{}
}

// Message is what a screen understands; "t" is its kind.
type Message map[string]any

// Send shows a message.
func (s *Screen) Send(m Message) {
	if s == nil {
		return
	}
	data, err := json.Marshal(m)
	if err != nil {
		slog.Error("Unusable screen message", "err", err)
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	s.write(data)
}

// Update sends a message unless the last one of its kind said the same.
func (s *Screen) Update(m Message) {
	if s == nil {
		return
	}
	data, err := json.Marshal(m)
	if err != nil {
		return
	}
	kind, _ := m["t"].(string)
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.last[kind] == string(data) {
		return
	}
	s.last[kind] = string(data)
	s.write(data)
}

func (s *Screen) write(data []byte) {
	for len(data) > 0 {
		n := min(len(data), chunk)
		more := byte(0)
		if n < len(data) {
			more = 1
		}
		if err := s.send(device.EventUI, append([]byte{more}, data[:n]...)); err != nil {
			return // the device is gone; it asks for everything when it is back
		}
		data = data[n:]
	}
}

// Picture sends an image and returns the number it is known by.
func (s *Screen) Picture(p *Picture) int {
	if s == nil || p == nil {
		return -1
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	s.pictures = s.pictures%60000 + 1
	id := s.pictures
	for at := 0; at < len(p.Pixels); at += chunk {
		head := binary.LittleEndian.AppendUint16(nil, uint16(id))
		head = binary.LittleEndian.AppendUint16(head, uint16(p.Width))
		head = binary.LittleEndian.AppendUint16(head, uint16(p.Height))
		head = binary.LittleEndian.AppendUint32(head, uint32(at))
		if s.send(device.EventPicture, append(head, p.Pixels[at:min(at+chunk, len(p.Pixels))]...)) != nil {
			return -1
		}
	}
	return id
}
