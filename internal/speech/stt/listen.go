package stt

import (
	"context"
	"log/slog"
	"math"
	"time"

	sherpa "github.com/k2-fsa/sherpa-onnx-go/sherpa_onnx"

	"github.com/bryfur/ovi-voice-assistant/internal/speech/models"
)

// Listening limits; variables so tests can shorten them.
var (
	noSpeechTimeout = 5 * time.Second  // give up if nobody starts talking
	maxListen       = 60 * time.Second // hard cap on one utterance
)

const (
	minSpeech    = 0.3 // seconds of speech that make an utterance
	vadThreshold = 0.4
)

// vad is the voice-activity surface the listen loop needs; sherpa's VAD
// satisfies it and tests use a fake.
type vad interface {
	Accept(samples []float32)
	Speaking() bool
	Segment() ([]float32, bool)
	Flush()
	Reset()
}

// listen feeds mic audio through the VAD (and feed, when given) until an
// utterance ends or a timeout fires. It returns the utterance, or nil
// when nothing was said. talking, when given, tells from the words whether the
// user goes on: the VAD takes a trailing voice for silence.
func listen(ctx context.Context, mic <-chan []byte, v vad, onSpeech func(), feed func([]float32), talking func() bool) ([]float32, error) {
	v.Reset()
	spoke, got := false, 0
	var level leveler
	var said []float32                                           // before the VAD thought it was over
	start, timeout := time.Now(), time.NewTimer(noSpeechTimeout) // fires even if the mic goes quiet
	defer timeout.Stop()
	for {
		var chunk []byte
		var ok bool
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		case <-timeout.C:
			if spoke {
				slog.Warn("Max listen duration reached")
				return append(said, flush(v)...), nil
			}
			slog.Info("No speech detected, giving up")
			return nil, nil
		case chunk, ok = <-mic:
		}
		if !ok {
			return append(said, flush(v)...), nil
		}
		s := level.apply(samples(chunk))
		got += len(s)
		v.Accept(s)
		if feed != nil {
			feed(s)
		}
		if !spoke && v.Speaking() {
			spoke = true
			timeout.Reset(maxListen - time.Since(start))
			if onSpeech != nil {
				onSpeech()
			}
		}
		if seg, ok := v.Segment(); ok {
			said = append(said, seg...)
		}
		if said != nil && !v.Speaking() && (talking == nil || !talking()) {
			seg := said
			slog.Info("End of speech", "secs", float64(len(seg))/SampleRate, "after", time.Since(start).Round(time.Millisecond), "peak_db", peakDB(seg), "audio", time.Duration(got)*time.Second/SampleRate)
			return seg, nil
		}
	}
}

// leveler brings quiet speech up to where the models expect it. It follows
// the loudest of the last seconds, so words keep their proportions.
type leveler struct{ peak float64 }

const (
	wantedPeak = 0.35  // of full scale
	mostGain   = 10    // more only brings up the room
	quietest   = 0.004 // below this it is the room
)

func (l *leveler) apply(s []float32) []float32 {
	peak := 0.0
	for _, v := range s {
		peak = max(peak, math.Abs(float64(v)))
	}
	l.peak = max(peak, l.peak*math.Pow(0.75, float64(len(s))/SampleRate), quietest)
	gain := float32(min(max(wantedPeak/l.peak, 1), mostGain))
	for i := range s {
		s[i] = min(max(s[i]*gain, -1), 1)
	}
	return s
}

// peakDB is the loudest sample relative to full scale: around -20 to -6 for
// a healthy mic, near 0 when it clips.
func peakDB(s []float32) int {
	peak := 1e-5
	for _, v := range s {
		peak = max(peak, math.Abs(float64(v)))
	}
	return int(math.Round(20 * math.Log10(peak)))
}

// flush closes the open utterance, if any.
func flush(v vad) []float32 {
	v.Flush()
	seg, _ := v.Segment()
	return seg
}

// silero adapts sherpa's Silero VAD to the vad interface.
type silero struct{ v *sherpa.VoiceActivityDetector }

func newSilero(silence float64) (*silero, error) {
	if silence <= 0 {
		silence = 0.75
	}
	path, err := models.EnsureFile(models.ASR, "silero_vad.onnx")
	if err != nil {
		return nil, err
	}
	cfg := sherpa.VadModelConfig{SampleRate: SampleRate, NumThreads: 1, Provider: "cpu"}
	cfg.SileroVad = sherpa.SileroVadModelConfig{
		Model:              path,
		Threshold:          vadThreshold,
		MinSilenceDuration: float32(silence),
		MinSpeechDuration:  minSpeech,
		MaxSpeechDuration:  float32(maxListen.Seconds()),
		WindowSize:         512,
	}
	v := sherpa.NewVoiceActivityDetector(&cfg, float32(maxListen.Seconds()))
	if v == nil {
		return nil, errLoad("Silero VAD")
	}
	return &silero{v}, nil
}

func (s *silero) Accept(samples []float32) { s.v.AcceptWaveform(samples) }
func (s *silero) Speaking() bool           { return s.v.IsSpeech() }
func (s *silero) Flush()                   { s.v.Flush() }
func (s *silero) Reset()                   { s.v.Reset() }
func (s *silero) Close()                   { sherpa.DeleteVoiceActivityDetector(s.v) }

func (s *silero) Segment() ([]float32, bool) {
	if s.v.IsEmpty() {
		return nil, false
	}
	seg := s.v.Front()
	s.v.Pop()
	return seg.Samples, true
}
