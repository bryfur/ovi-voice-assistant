package device

import (
	"context"
	"fmt"
	"log/slog"
	"time"
)

// Handler receives what a device sends. Callbacks run on the transport's
// receive goroutine and must return promptly.
type Handler struct {
	Event      func(e Event, payload []byte)
	Audio      func(frame []byte)
	Connect    func() // called whenever the link comes up
	Disconnect func()
}

// Transport carries events and audio frames to and from one device.
type Transport interface {
	fmt.Stringer
	// Connect opens the link and starts delivering to h. An unreachable
	// device is not an error: it is retried until it appears, as is a
	// link that drops.
	Connect(h Handler) error
	// Disconnect closes the link and stops reconnecting.
	Disconnect() error
	SendEvent(e Event, payload []byte) error
	SendAudio(frame []byte) error
}

// connect dials once and reports the link through h.Connect, leaving an
// unreachable device to reconnect.
func connect(ctx context.Context, what string, delay time.Duration, dial func() error, h Handler) {
	if err := dial(); err != nil {
		slog.Warn("Device unreachable, retrying", "to", what, "in", delay, "err", err)
		go reconnect(ctx, what, delay, dial, h)
		return
	}
	if h.Connect != nil {
		h.Connect()
	}
}

// reconnect retries dial after every delay until it succeeds or ctx ends,
// then reports the new link through h.Connect.
func reconnect(ctx context.Context, what string, delay time.Duration, dial func() error, h Handler) {
	for {
		select {
		case <-ctx.Done():
			return
		case <-time.After(delay):
		}
		slog.Info("Reconnecting", "to", what)
		if err := dial(); err != nil {
			slog.Warn("Reconnect failed, retrying", "to", what, "in", delay, "err", err)
			continue
		}
		slog.Info("Reconnected", "to", what)
		if h.Connect != nil {
			h.Connect()
		}
		return
	}
}
