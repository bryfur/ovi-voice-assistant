package agent

import (
	"regexp"
	"strconv"
	"strings"
)

// Models garble times now and then ("at five" becomes 17:55, "on Saturday"
// every Saturday). What was said decides.

const (
	hourWord   = `one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve`
	minuteWord = `(?:oh |o )?(?:one|two|three|four|five|six|seven|eight|nine)|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|(?:twenty|thirty|forty|fifty)(?:[ -](?:one|two|three|four|five|six|seven|eight|nine))?`
)

var (
	aTime = regexp.MustCompile(`\b(?:(at|for|around|by|until|till|half past|quarter past|quarter to) )?(\d{1,2}|` + hourWord + `)(?:[:. ]([0-5]\d)\b|[ -](` + minuteWord + `)\b)?(?: ?(o'?clock|[ap]\.? ?m\b\.?))?(?: (\w+))?`)

	am       = regexp.MustCompile(`\ba\.? ?m\b|\bmorning\b`)
	pm       = regexp.MustCompile(`\bp\.? ?m\b|\bafternoon\b|\bevening\b|\btonight\b|\bnight\b`)
	repeats  = regexp.MustCompile(`\b(?:every|each|daily|weekdays?|weekends?|repeat\w*|always|(?:mon|tues|wednes|thurs|fri|satur|sun)days)\b`)
	units    = regexp.MustCompile(`^(?:second|minute|min|hour|hr|day|week|month|people|percent|more)s?$`)
	goesOn   = regexp.MustCompile(`(?i)\b(?:then|also|and (?:play|set|tell|turn|what|how|show|remind|wake|add|start|stop|give|let|is|will|when|who))\b`)
	smallNum = map[string]int{"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
		"eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
		"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50}
)

func count(words string) (n int) {
	if d, err := strconv.Atoi(words); err == nil {
		return d
	}
	for _, w := range strings.FieldsFunc(words, func(r rune) bool { return r == ' ' || r == '-' }) {
		n += smallNum[w]
	}
	return n
}

// saidTime finds the one time of day in what was said, on a 12 or 24 hour
// clock; false if there is none, or more than one.
func saidTime(text string) (hour, minute int, ok bool) {
	for _, m := range aTime.FindAllStringSubmatch(strings.ToLower(text), -1) {
		if m[1] == "" && m[5] == "" || units.MatchString(m[6]) {
			continue
		}
		if ok {
			return 0, 0, false
		}
		hour, minute, ok = count(m[2]), count(m[3]+m[4]), true
		switch m[1] {
		case "half past":
			minute = 30
		case "quarter past":
			minute = 15
		case "quarter to":
			hour, minute = (hour+11)%12, 45
		}
	}
	return hour, minute, ok && hour < 24 && minute < 60
}

var aDay = regexp.MustCompile(`\b(?:today|tonight|tomorrow|(?:mon|tues|wednes|thurs|fri|satur|sun)day)\b`)

// saidDay is the one day in what was said, empty if there is none or more
// than one.
func saidDay(text string) string {
	if days := aDay.FindAllString(strings.ToLower(text), -1); len(days) == 1 {
		return days[0]
	}
	return ""
}

// asSaid corrects a time the model made from what was said.
func asSaid(text string, hour, minute int, reminder bool) (int, int) {
	h, m, ok := saidTime(text)
	if !ok {
		return hour, minute
	}
	if h > 12 {
		return h, m
	}
	low := strings.ToLower(text)
	h %= 12
	afternoon := h == 0 || h < 4 // an alarm
	if reminder {
		afternoon = h < 7
	}
	switch isAM, isPM := am.MatchString(low), pm.MatchString(low); {
	case isAM && !isPM:
		afternoon = false
	case isPM && !isAM:
		afternoon = h != 0 || !strings.Contains(low, "night")
	}
	if afternoon {
		h += 12
	}
	return h, m
}
