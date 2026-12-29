package stt

import (
	"math"
	"testing"
)

func TestLevelerBringsQuietSpeechUp(t *testing.T) {
	tone := func(peak float64) []float32 {
		s := make([]float32, SampleRate/10)
		for i := range s {
			s[i] = float32(peak * math.Sin(float64(i)*0.2))
		}
		return s
	}
	var quiet, loud, silent leveler

	q, l, s := quiet.apply(tone(0.05)), loud.apply(tone(0.8)), silent.apply(tone(0.0005))

	if got := peakDB(q); got < -10 || got > -8 {
		t.Errorf("quiet speech is now %d dB", got)
	}
	if got := peakDB(l); got != -2 {
		t.Errorf("loud speech was changed to %d dB", got)
	}
	if got := peakDB(s); got > -40 {
		t.Errorf("silence was brought up to %d dB", got)
	}
}
