package stt

import (
	"bytes"
	"context"
	"encoding/binary"
	"log/slog"
	"os"
	"path/filepath"
	"slices"
	"time"
)

const recordings = 40 // the oldest make way

// recorder keeps what the microphone sent, to find out why something was
// misheard. Only when stt.record names a folder.
type recorder struct {
	Recognizer
	dir string
}

func (r recorder) Listen(ctx context.Context, mic <-chan []byte, onSpeech func(), onWords Words) (string, error) {
	through, heard := tee(mic)
	text, err := r.Recognizer.Listen(ctx, through, onSpeech, onWords)
	r.save(heard(), text)
	return text, err
}

// tee passes mic on and keeps what went through; heard ends it.
func tee(mic <-chan []byte) (through <-chan []byte, heard func() []byte) {
	var pcm []byte
	out, stop, done := make(chan []byte), make(chan struct{}), make(chan struct{})
	go func() {
		defer close(done)
		defer close(out)
		for {
			select {
			case <-stop:
				return
			case b, ok := <-mic:
				if !ok {
					return
				}
				pcm = append(pcm, b...)
				select {
				case out <- b:
				case <-stop:
					return
				}
			}
		}
	}()
	return out, func() []byte {
		close(stop)
		<-done
		return pcm
	}
}

// wav puts 16 kHz mono PCM into a WAV file.
func wav(pcm []byte) []byte {
	var b bytes.Buffer
	b.WriteString("RIFF")
	_ = binary.Write(&b, binary.LittleEndian, uint32(36+len(pcm)))
	b.WriteString("WAVEfmt ")
	for _, v := range []any{uint32(16), uint16(1), uint16(1), uint32(SampleRate), uint32(2 * SampleRate), uint16(2), uint16(16)} {
		_ = binary.Write(&b, binary.LittleEndian, v)
	}
	b.WriteString("data")
	_ = binary.Write(&b, binary.LittleEndian, uint32(len(pcm)))
	b.Write(pcm)
	return b.Bytes()
}

func (r recorder) save(pcm []byte, text string) {
	path := filepath.Join(r.dir, time.Now().Format("2006-01-02-150405.000")+".wav")
	err := os.MkdirAll(r.dir, 0o700)
	if err == nil {
		err = os.WriteFile(path, wav(pcm), 0o600)
	}
	if err != nil {
		slog.Error("Cannot record", "path", path, "err", err)
		return
	}
	slog.Info("Recorded", "path", path, "text", text)
	old, _ := filepath.Glob(filepath.Join(r.dir, "????-??-??-??????.???.wav"))
	slices.Sort(old)
	for _, f := range old[:max(len(old)-recordings, 0)] {
		_ = os.Remove(f)
	}
}
