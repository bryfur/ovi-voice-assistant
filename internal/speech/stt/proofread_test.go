package stt

import (
	"context"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"
)

type quiet struct{ echo }

func (quiet) Load() error { return nil }

func TestFinalTranscript(t *testing.T) {
	answer, size := `{"text": " Hi there. "}`, 0
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/v1/models" {
			fmt.Fprint(w, `{"data": [{"id": "big"}]}`)
			return
		}
		f, _, err := r.FormFile("file")
		if err != nil || r.FormValue("model") != "big" || r.FormValue("transcript_mode") != "clean" || r.FormValue("language") != "en" {
			http.Error(w, "bad request", http.StatusBadRequest)
			return
		}
		data, _ := io.ReadAll(f)
		size = len(data)
		fmt.Fprint(w, answer)
	}))
	defer srv.Close()
	p := &proofread{Recognizer: quiet{}, url: srv.URL + "/v1"}
	if err := p.Load(); err != nil {
		t.Fatal(err)
	}

	text, err := p.Listen(context.Background(), chunks(2), nil, nil)
	if text != "Hi there." || err != nil || size != 44+1280 {
		t.Fatalf("%q %v, %d bytes", text, err, size)
	}
	answer = `{"text": "."}`
	if text, _ = p.Listen(context.Background(), chunks(2), nil, nil); text != "hi" {
		t.Fatalf("an empty transcript replaced the draft: %q", text)
	}
	srv.Close()
	if text, err = p.Listen(context.Background(), chunks(2), nil, nil); text != "hi" || err != nil {
		t.Fatalf("without the server: %q %v", text, err)
	}
}
