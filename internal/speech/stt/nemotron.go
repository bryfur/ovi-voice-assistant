package stt

import (
	"context"
	"fmt"
	"log/slog"
	"sync"
	"time"

	sherpa "github.com/k2-fsa/sherpa-onnx-go/sherpa_onnx"

	"github.com/bryfur/ovi-voice-assistant/internal/config"
	"github.com/bryfur/ovi-voice-assistant/internal/speech/models"
)

const (
	nemotronPack    = "sherpa-onnx-nemotron-speech-streaming-en-0.6b-%s-int8-2026-04-25"
	nemotronDefault = "560ms"
)

var nemotronChunks = map[string]bool{"80ms": true, "160ms": true, "560ms": true, "1120ms": true}

// nemotron is NVIDIA Nemotron Speech 600M, a cache-aware streaming
// transducer: audio is decoded while the user is still talking, so the
// transcript is ready the moment the VAD closes the utterance.
type nemotron struct {
	cfg   config.STTConfig
	mu    sync.Mutex
	vad   *silero
	rec   *sherpa.OnlineRecognizer
	quick *sherpa.OnlineRecognizer // nil without
	chunk int                      // samples rec takes at a time
}

func (n *nemotron) Load() (err error) {
	chunk := n.cfg.Model
	if !nemotronChunks[chunk] {
		chunk = nemotronDefault
	}
	length, _ := time.ParseDuration(chunk)
	n.chunk = int(length.Seconds() * SampleRate)
	if n.rec, err = loadNemotron(chunk, threads()); err != nil {
		return err
	}
	if nemotronChunks[n.cfg.Live] && n.cfg.Live != chunk {
		if n.quick, err = loadNemotron(n.cfg.Live, max(threads()/2, 1)); err != nil {
			slog.Warn("No quick model, words will come in steps", "err", err)
			n.quick = nil
		}
	}
	if n.vad, err = newSilero(n.cfg.Silence); err != nil {
		return err
	}
	slog.Info("Nemotron STT ready", "chunk", chunk, "live", n.quick != nil)
	return nil
}

func loadNemotron(chunk string, threads int) (*sherpa.OnlineRecognizer, error) {
	dir, err := models.Ensure(models.ASR, fmt.Sprintf(nemotronPack, chunk))
	if err != nil {
		return nil, err
	}
	var enc, dec, join, tokens string
	for _, f := range []struct {
		dst   *string
		globs []string
	}{
		{&enc, []string{"encoder*.int8.onnx", "encoder*.onnx"}},
		{&dec, []string{"decoder*.int8.onnx", "decoder*.onnx"}},
		{&join, []string{"joiner*.int8.onnx", "joiner*.onnx"}},
		{&tokens, []string{"tokens.txt"}},
	} {
		if *f.dst, err = models.Find(dir, f.globs...); err != nil {
			return nil, err
		}
	}
	rc := sherpa.OnlineRecognizerConfig{DecodingMethod: "greedy_search"}
	rc.FeatConfig = sherpa.FeatureConfig{SampleRate: SampleRate, FeatureDim: 128}
	rc.ModelConfig = sherpa.OnlineModelConfig{Tokens: tokens, NumThreads: threads, Provider: "cpu", ModelType: "nemotron"}
	rc.ModelConfig.Transducer = sherpa.OnlineTransducerModelConfig{Encoder: enc, Decoder: dec, Joiner: join}
	rec := sherpa.NewOnlineRecognizer(&rc)
	if rec == nil {
		return nil, errLoad("Nemotron " + chunk)
	}
	return rec, nil
}

func (n *nemotron) Listen(ctx context.Context, mic <-chan []byte, onSpeech func(), onWords Words) (string, error) {
	n.mu.Lock()
	defer n.mu.Unlock()
	stream := sherpa.NewOnlineStream(n.rec)
	defer sherpa.DeleteOnlineStream(stream)
	decode := func() (fresh bool) {
		for n.rec.IsReady(stream) {
			n.rec.Decode(stream)
			fresh = true
		}
		return fresh
	}
	show := &live{tell: onWords}
	var audio chan []float32
	var talking func() bool
	if onWords != nil && n.quick != nil {
		audio = make(chan []float32, 6000) // a minute of 10 ms
		talking = show.talking
		done := make(chan struct{})
		go func() {
			defer close(done)
			sketch(n.quick, audio, show.listened)
		}()
		defer func() { close(audio); <-done }()
	}
	seg, err := listen(ctx, mic, n.vad, onSpeech, func(s []float32) {
		if audio != nil {
			select {
			case audio <- s:
			default:
			}
		}
		stream.AcceptWaveform(SampleRate, s)
		if decode() && onWords != nil {
			text := n.rec.GetResult(stream).Text
			show.update(func() { show.exact = text })
		}
	}, talking)
	show.end()
	if err != nil || seg == nil {
		return "", err
	}
	// The model works in chunks and never looks at an unfinished one: silence
	// fills it up, or the last words would be lost.
	stream.AcceptWaveform(SampleRate, make([]float32, n.chunk+SampleRate/4))
	stream.InputFinished()
	decode()
	text := n.rec.GetResult(stream).Text
	if show.quick != "" {
		slog.Debug("Heard", "exact", text, "quick", show.quick)
	}
	return text, nil
}

func (n *nemotron) Close() {
	for _, r := range []*sherpa.OnlineRecognizer{n.rec, n.quick} {
		if r != nil {
			sherpa.DeleteOnlineRecognizer(r)
		}
	}
	if n.vad != nil {
		n.vad.Close()
	}
}
