package stt

import (
	"bytes"
	"cmp"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log/slog"
	"mime/multipart"
	"net/http"
	"strings"
	"time"
)

// proofTime is how long the final transcript may take; after that the one
// from the streaming model has to do.
const proofTime = 1500 * time.Millisecond

// proofread has a larger model write the final transcript: it hears the whole
// utterance at once, where the streaming one has to decide as it goes.
type proofread struct {
	Recognizer
	url, language string
	model         string
}

func (p *proofread) Load() error {
	if err := p.Recognizer.Load(); err != nil {
		return err
	}
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	if err := p.find(ctx); err != nil {
		slog.Warn("The model for final transcripts does not answer yet", "url", p.url, "err", err)
		return nil
	}
	_, err := p.transcribe(ctx, make([]byte, 2*SampleRate)) // the first request is slow
	slog.Info("Final transcripts ready", "model", p.model, "err", err)
	return nil
}

// find asks the server for its model.
func (p *proofread) find(ctx context.Context) error {
	var list struct{ Data []struct{ ID string } }
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, p.url+"/models", nil)
	if err == nil {
		err = fetch(req, &list)
	}
	if err != nil {
		return err
	}
	if len(list.Data) == 0 {
		return fmt.Errorf("it has no model")
	}
	p.model = list.Data[0].ID
	return nil
}

func (p *proofread) Listen(ctx context.Context, mic <-chan []byte, onSpeech func(), onWords Words) (string, error) {
	through, heard := tee(mic)
	draft, err := p.Recognizer.Listen(ctx, through, onSpeech, onWords)
	pcm := heard()
	if err != nil || draft == "" {
		return draft, err
	}
	start := time.Now()
	limited, cancel := context.WithTimeout(ctx, proofTime)
	defer cancel()
	text, err := p.transcribe(limited, pcm)
	if err != nil || bare(text) == "" {
		slog.Warn("No final transcript, keeping the draft", "draft", draft, "err", err)
		return draft, ctx.Err()
	}
	slog.Info("Final transcript", "text", text, "draft", draft, "took", time.Since(start).Round(time.Millisecond))
	return text, nil
}

func (p *proofread) transcribe(ctx context.Context, pcm []byte) (string, error) {
	if p.model == "" { // it was not there at the start
		if err := p.find(ctx); err != nil {
			return "", err
		}
	}
	var body bytes.Buffer
	form := multipart.NewWriter(&body)
	for k, v := range map[string]string{"model": p.model, "language": cmp.Or(p.language, "en"), "transcript_mode": "clean", "temperature": "0"} {
		_ = form.WriteField(k, v)
	}
	if part, err := form.CreateFormFile("file", "speech.wav"); err == nil {
		_, _ = part.Write(wav(pcm))
	}
	_ = form.Close()
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, p.url+"/audio/transcriptions", &body)
	if err != nil {
		return "", err
	}
	req.Header.Set("Content-Type", form.FormDataContentType())
	var out struct{ Text string }
	err = fetch(req, &out)
	return strings.TrimSpace(out.Text), err
}

func fetch(req *http.Request, out any) error {
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	data, err := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if err != nil {
		return err
	}
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("%s: %.200s", resp.Status, data)
	}
	return json.Unmarshal(data, out)
}
