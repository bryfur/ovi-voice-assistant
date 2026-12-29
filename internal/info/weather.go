// Package info gets what Ovi can tell and show: weather, stocks, news and
// the web. Free services, no keys.
package info

import (
	"context"
	"fmt"
	"math"
	"net/url"
	"strings"
	"time"

	"github.com/bryfur/ovi-voice-assistant/internal/web"
)

// Place is somewhere with weather.
type Place struct {
	Name                string
	Latitude, Longitude float64
}

// Weather is now, the next hours and the next days, from open-meteo.com.
type Weather struct {
	Place                              string
	Temperature, Feels, Wind, Humidity float64
	High, Low                          float64
	Code                               int // WMO
	Day                                bool
	Hours                              []Hour
	Days                               []Day
	Sunrise, Sunset                    string
	Celsius                            bool
	At                                 time.Time
}

// Hour is an hour of the forecast.
type Hour struct {
	Hour        int
	Temperature float64
	Code        int
	Day         bool
	Rain        float64 // chance, percent
}

// Day is a day of the forecast.
type Day struct {
	Name      string
	Low, High float64
	Code      int
	Rain      float64
}

// Find looks a place up by its name.
func Find(ctx context.Context, name string) (Place, error) {
	var r struct {
		Results []struct {
			Name, Admin1, Country string
			Latitude, Longitude   float64
		}
	}
	// "Paris, France": the service wants the town alone
	town, rest, _ := strings.Cut(name, ",")
	if err := web.GetJSON(ctx, "https://geocoding-api.open-meteo.com/v1/search?count=8&name="+url.QueryEscape(strings.TrimSpace(town)), &r); err != nil {
		return Place{}, err
	}
	if len(r.Results) == 0 {
		return Place{}, fmt.Errorf("no place called %q", name)
	}
	best := r.Results[0]
	for _, x := range r.Results {
		if rest = strings.TrimSpace(rest); rest != "" && (strings.EqualFold(x.Admin1, rest) || strings.EqualFold(x.Country, rest)) {
			best = x
			break
		}
	}
	return Place{best.Name, best.Latitude, best.Longitude}, nil
}

// WeatherAt gets the weather of a place.
func WeatherAt(ctx context.Context, p Place, celsius bool) (*Weather, error) {
	units := "&temperature_unit=fahrenheit&wind_speed_unit=mph"
	if celsius {
		units = ""
	}
	var r struct {
		Current struct {
			Temperature float64 `json:"temperature_2m"`
			Feels       float64 `json:"apparent_temperature"`
			Humidity    float64 `json:"relative_humidity_2m"`
			Wind        float64 `json:"wind_speed_10m"`
			Code        int     `json:"weather_code"`
			Day         int     `json:"is_day"`
		}
		Hourly struct {
			Time        []string
			Temperature []float64 `json:"temperature_2m"`
			Code        []int     `json:"weather_code"`
			Day         []int     `json:"is_day"`
			Rain        []float64 `json:"precipitation_probability"`
		}
		Daily struct {
			Time            []string
			High            []float64 `json:"temperature_2m_max"`
			Low             []float64 `json:"temperature_2m_min"`
			Code            []int     `json:"weather_code"`
			Rain            []float64 `json:"precipitation_probability_max"`
			Sunrise, Sunset []string
		}
	}
	err := web.GetJSON(ctx, fmt.Sprintf("https://api.open-meteo.com/v1/forecast?latitude=%.4f&longitude=%.4f&timezone=auto&forecast_days=6&forecast_hours=12"+
		"&current=temperature_2m,apparent_temperature,relative_humidity_2m,wind_speed_10m,weather_code,is_day"+
		"&hourly=temperature_2m,weather_code,is_day,precipitation_probability"+
		"&daily=temperature_2m_max,temperature_2m_min,weather_code,precipitation_probability_max,sunrise,sunset%s", p.Latitude, p.Longitude, units), &r)
	if err != nil {
		return nil, err
	}
	c, d := r.Current, r.Daily
	if len(d.High) == 0 || len(r.Hourly.Time) == 0 {
		return nil, fmt.Errorf("no forecast for %s", p.Name)
	}
	w := &Weather{Place: p.Name, Temperature: c.Temperature, Feels: c.Feels, Wind: c.Wind, Humidity: c.Humidity, High: d.High[0], Low: d.Low[0],
		Code: c.Code, Day: c.Day == 1, Celsius: celsius, At: time.Now(), Sunrise: clock(d.Sunrise), Sunset: clock(d.Sunset)}
	for i, t := range r.Hourly.Time {
		at, _ := time.Parse("2006-01-02T15:04", t)
		w.Hours = append(w.Hours, Hour{at.Hour(), r.Hourly.Temperature[i], r.Hourly.Code[i], r.Hourly.Day[i] == 1, r.Hourly.Rain[i]})
	}
	for i, t := range d.Time {
		at, _ := time.Parse("2006-01-02", t)
		w.Days = append(w.Days, Day{at.Format("Mon"), d.Low[i], d.High[i], d.Code[i], d.Rain[i]})
	}
	return w, nil
}

func clock(times []string) string {
	if len(times) == 0 {
		return ""
	}
	at, err := time.Parse("2006-01-02T15:04", times[0])
	if err != nil {
		return ""
	}
	return at.Format("3:04 PM")
}

// Message is the weather for the screen.
func (w *Weather) Message() map[string]any {
	hours, days := [][]any{}, [][]any{}
	one := func(v float64) float64 { return math.Round(v) }
	for _, h := range w.Hours {
		day := 0
		if h.Day {
			day = 1
		}
		hours = append(hours, []any{h.Hour, one(h.Temperature), h.Code, day, one(h.Rain)})
	}
	for _, d := range w.Days {
		days = append(days, []any{d.Name, one(d.Low), one(d.High), d.Code, one(d.Rain)})
	}
	return map[string]any{"t": "weather", "place": w.Place, "temp": one(w.Temperature), "feels": one(w.Feels), "high": one(w.High), "low": one(w.Low),
		"wind": one(w.Wind), "humidity": one(w.Humidity), "code": w.Code, "day": w.Day, "hours": hours, "days": days}
}

// String is the weather for the model.
func (w *Weather) String() string {
	var b strings.Builder
	unit, speed := "°F", "mph"
	if w.Celsius {
		unit, speed = "°C", "km/h"
	}
	fmt.Fprintf(&b, "%s now: %s, %.0f%s, feels like %.0f, wind %.0f %s, humidity %.0f%%. Today %.0f to %.0f. Sunrise %s, sunset %s.\nHours:",
		w.Place, Sky(w.Code), w.Temperature, unit, w.Feels, w.Wind, speed, w.Humidity, w.Low, w.High, w.Sunrise, w.Sunset)
	for _, h := range w.Hours {
		fmt.Fprintf(&b, " %d:00 %.0f %s %.0f%% rain;", h.Hour, h.Temperature, Sky(h.Code), h.Rain)
	}
	b.WriteString("\nDays:")
	for _, d := range w.Days {
		fmt.Fprintf(&b, " %s %.0f to %.0f %s %.0f%% rain;", d.Name, d.Low, d.High, Sky(d.Code), d.Rain)
	}
	return b.String()
}

// Sky names a WMO weather code.
func Sky(code int) string {
	switch {
	case code == 0:
		return "clear"
	case code == 1:
		return "mostly clear"
	case code == 2:
		return "partly cloudy"
	case code == 3:
		return "cloudy"
	case code <= 48:
		return "fog"
	case code <= 57:
		return "drizzle"
	case code == 66 || code == 67:
		return "freezing rain"
	case code <= 65:
		return "rain"
	case code <= 77:
		return "snow"
	case code <= 82:
		return "showers"
	case code <= 86:
		return "snow showers"
	}
	return "thunderstorms"
}
