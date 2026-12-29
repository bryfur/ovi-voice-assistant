package stt

import (
	"context"
	"os"
	"path/filepath"
	"testing"
)

type echo struct{ Recognizer }

func (echo) Listen(_ context.Context, mic <-chan []byte, _ func(), _ Words) (string, error) {
	n := 0
	for b := range mic {
		if n += len(b); n >= 1280 {
			break
		}
	}
	return "hi", nil
}

func TestRecorderKeepsWhatWasHeard(t *testing.T) {
	dir := t.TempDir()

	text, err := recorder{echo{}, dir}.Listen(context.Background(), chunks(2), nil, nil)

	files, _ := filepath.Glob(filepath.Join(dir, "*.wav"))
	if text != "hi" || err != nil || len(files) != 1 {
		t.Fatalf("%q %v %v", text, err, files)
	}
	if data, _ := os.ReadFile(files[0]); len(data) != 44+1280 || string(data[:4]) != "RIFF" || string(data[36:40]) != "data" {
		t.Fatalf("%d bytes", len(data))
	}
}
