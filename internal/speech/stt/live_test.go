package stt

import "testing"

func TestBlend(t *testing.T) {
	for name, c := range map[string][4]string{ // exact, quick, sure, guess
		"only the quick one":      {"", "Will eye", "", "Will eye"},
		"a growing word":          {"Will I need an umbre", "Will eye need an umbrella this", "Will I need an", "umbrella this"},
		"the quick one is behind": {"call the dentist tom", "call the dentist", "call the dentist", "tom"},
		"the same word twice":     {"Remind me to", "Remind me to call the dentist to", "Remind me", "to call the dentist to"},
		"later on":                {"add milk to the shopping", "add milk to the shopping list to", "add milk to the", "shopping list to"},
		"a disagreement":          {"Play Lil Wayne", "Play little rain please", "Play Lil", "Wayne please"},
		"commas":                  {"Well I need", "Well, I need an", "Well I", "need an"},
		"without a quick one":     {"Set a timer", "", "Set a", "timer"},
	} {
		if sure, guess := blend(c[0], c[1]); sure != c[2] || guess != c[3] {
			t.Errorf("%s: %q + %q", name, sure, guess)
		}
	}
}
