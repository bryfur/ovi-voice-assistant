package agent

import (
	"cmp"
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"

	"github.com/bryfur/ovi-voice-assistant/internal/config"
	"github.com/bryfur/ovi-voice-assistant/internal/info"
	"github.com/bryfur/ovi-voice-assistant/internal/ui"
)

// homeTools tell about the world and drive the screen.
func homeTools() []Tool {
	return []Tool{
		{
			Name:        "get_weather",
			Description: "Get the weather now, hour by hour and for the next days, and show it on the screen. For home unless a place is given.",
			Parameters:  schema(nil, map[string]any{"place": prop("string", "A town, with state or country if needed, such as 'Paris, France'. Leave out for home.")}),
			Run:         getWeather,
		},
		{
			Name:        "get_stocks",
			Description: "Get live stock prices and today's change, and show the market on the screen. The user's own watchlist unless symbols are given.",
			Parameters:  schema(nil, map[string]any{"symbols": prop("string", "Ticker symbols separated by commas, such as 'NVDA, AAPL'. Leave out for the watchlist.")}),
			Run:         getStocks,
		},
		{
			Name:        "look_up",
			Description: "Look up a person, place, thing, event or fact in Wikipedia, and show it on the screen with a picture. Use it for every question about who or what someone or something is, even if you know the answer.",
			Parameters:  schema([]string{"query"}, map[string]any{"query": prop("string", "What to look up.")}),
			Run:         lookUp,
		},
		{
			Name:        "get_news",
			Description: "Get the latest news headlines, about a topic if given.",
			Parameters:  schema(nil, map[string]any{"topic": prop("string", "What the news should be about. Leave out for the top stories.")}),
			Run:         getNews,
		},
		{
			Name:        "read_page",
			Description: "Read the text of a web page.",
			Parameters:  schema([]string{"url"}, map[string]any{"url": prop("string", "The page's address.")}),
			Run:         func(ctx context.Context, _ *Env, a Args) (string, error) { return info.Read(ctx, a.String("url", "")) },
		},
		{
			Name:        "change_list",
			Description: "Add to, remove from, clear or read one of the user's lists, such as shopping or to do, and show it on the screen.",
			Parameters: schema([]string{"list", "action"}, map[string]any{
				"list":   prop("string", "The list's name, such as 'shopping' or 'to do'."),
				"action": map[string]any{"type": "string", "enum": []string{"add", "remove", "clear", "read"}},
				"items":  map[string]any{"type": "array", "items": map[string]any{"type": "string"}, "description": "What to add or remove."},
			}),
			Run: changeList,
		},
		{
			Name:        "set_device",
			Description: "Change the volume or the screen's brightness of the device the user is talking to, or turn its screen off, also when they say good night.",
			Parameters: schema([]string{"what"}, map[string]any{
				"what":    map[string]any{"type": "string", "enum": []string{"volume", "brightness", "screen off"}},
				"percent": prop("integer", "0 to 100, only if they said a number, all the way, or off."),
				"change":  map[string]any{"type": "string", "enum": []string{"up", "down", "a lot up", "a lot down"}, "description": "For louder, quieter, brighter, darker."},
			}),
			Run: func(_ context.Context, env *Env, a Args) (string, error) {
				if env.Screen == nil {
					return "This device cannot be changed from here.", nil
				}
				what := a.String("what", "")
				if strings.HasPrefix(what, "screen") || what == "brightness" && a.Int("percent", -1) == 0 {
					env.Screen.Send(ui.Message{"t": "set", "key": "screen", "value": 0}) // once it is quiet
					env.words = "Okay."
					if strings.Contains(strings.ToLower(env.asked), "good night") {
						env.words = "Good night."
					}
					return "The screen goes dark in a moment.", nil
				}
				percent := a.Int("percent", -1)
				by := map[string]int{"up": 15, "down": -15, "a lot up": 35, "a lot down": -35}[a.String("change", "")]
				if by != 0 {
					percent = max(env.level(what)+by, 5)
				} else if percent < 0 {
					return "Error: give percent or change.", nil
				}
				percent = min(max(percent, 0), 100)
				env.SetLevel(what, percent)
				env.Screen.Send(ui.Message{"t": "set", "key": what, "value": percent})
				env.words = fmt.Sprintf("%s %d percent.", map[string]string{"volume": "Volume", "brightness": "Brightness"}[what], percent)
				return fmt.Sprintf("The %s is now %d percent.", what, percent), nil
			},
		},
		{
			Name:        "show_screen",
			Description: "Show one of the built-in screens.",
			Parameters: schema([]string{"screen"}, map[string]any{
				"screen": map[string]any{"type": "string", "enum": []string{"home", "music", "timers", "alarms", "weather", "stocks", "settings"}},
			}),
			Run: func(_ context.Context, env *Env, a Args) (string, error) {
				if env.Screen == nil {
					return "This device has no screen.", nil
				}
				env.Screen.Send(ui.Message{"t": "show", "screen": a.String("screen", "home")})
				return "Shown.", nil
			},
		},
	}
}

func getWeather(ctx context.Context, env *Env, a Args) (string, error) {
	h := env.Home
	at := info.Place{Name: h.Place, Latitude: h.Latitude, Longitude: h.Longitude}
	home := true
	if name := a.String("place", ""); name != "" && !strings.EqualFold(name, "home") && !strings.EqualFold(name, h.Place) {
		var err error
		if at, err = info.Find(ctx, name); err != nil {
			return "", err
		}
		home = false
	} else if h.Latitude == 0 && h.Longitude == 0 {
		return "The home location is not set. Ask the user for a town.", nil
	}
	w, err := info.WeatherAt(ctx, at, h.Celsius)
	if err != nil {
		return "", err
	}
	if home {
		env.Screen.Send(w.Message())
		env.Screen.Send(ui.Message{"t": "show", "screen": "weather"})
	} else {
		env.showWeather(ctx, w)
	}
	return w.String(), nil
}

var skies = map[string]string{"clear": "sun", "mostly clear": "sun", "partly cloudy": "cloud", "cloudy": "cloud", "fog": "cloud", "snow": "snow", "snow showers": "snow", "thunderstorms": "storm"}

func skyIcon(code int) string {
	if icon, ok := skies[info.Sky(code)]; ok {
		return icon
	}
	return "rain"
}

// showWeather is a screen for the weather of another place.
func (e *Env) showWeather(ctx context.Context, w *info.Weather) {
	var temps, hours, days []any
	for i, h := range w.Hours {
		temps = append(temps, h.Temperature)
		if i%3 == 0 {
			hours = append(hours, fmt.Sprintf("%d:00", h.Hour))
		}
	}
	line := func(text, size, color string) any {
		return part("text", "text", text, "size", size, "color", color, "align", "center")
	}
	degrees := func(v float64) string { return fmt.Sprintf("%.0f°", v) }
	for _, d := range w.Days[1:min(len(w.Days), 6)] {
		days = append(days, part("card", "items", []any{line(d.Name, "body", "soft"), line(degrees(d.High), "title", "white"), line(degrees(d.Low), "body", "dim")}))
	}
	e.draw(ctx, w.Place, "sky",
		part("row", "gap", 40, "items", []any{
			part("icon", "name", skyIcon(w.Code), "size", "huge"),
			part("number", "value", degrees(w.Temperature), "label", "Feels "+degrees(w.Feels), "color", "white"),
			part("chart", "values", temps, "labels", hours, "height", 110)}),
		part("row", "gap", 14, "items", days))
}

func getStocks(ctx context.Context, env *Env, a Args) (string, error) {
	var symbols []string
	for s := range strings.FieldsFuncSeq(strings.ToUpper(a.String("symbols", "")), func(r rune) bool { return r == ',' || r == ' ' || r == ';' }) {
		symbols = append(symbols, s)
	}
	var stocks []info.Stock
	var err error
	own := env.Market != nil && len(env.Market.Symbols) > 0
	listed := own && !slices.ContainsFunc(symbols, func(s string) bool { return !slices.Contains(env.Market.Symbols, s) })
	if listed {
		if stocks, _, err = env.Market.Get(ctx); err == nil {
			show := ui.Message{"t": "show", "screen": "stocks"}
			if len(symbols) > 0 {
				show["stock"] = symbols[0]
				stocks = slices.DeleteFunc(slices.Clone(stocks), func(s info.Stock) bool { return !slices.Contains(symbols, s.Symbol) })
			}
			env.Screen.Send(show)
		}
	} else if len(symbols) == 0 {
		return "No watchlist is set. Ask which stocks.", nil
	} else if stocks, err = info.Prices(ctx, symbols); err == nil && info.Curves(ctx, stocks) == nil {
		env.showStocks(ctx, stocks)
	}
	if err != nil {
		return "", err
	}
	if len(stocks) == 0 {
		return "There is no price for it right now.", nil
	}
	var b strings.Builder
	fmt.Fprintf(&b, "The market is %s.", map[string]string{"open": "open", "pre": "not open yet; pre-market prices", "post": "closed; after-hours prices", "closed": "closed"}[stocks[0].Session])
	for _, s := range stocks {
		fmt.Fprintf(&b, " %s (%s) $%.2f, %+.2f%% today;", s.Name, s.Symbol, s.Price, s.Change())
	}
	return b.String(), nil
}

// showStocks is a screen for stocks that are not on the watchlist.
func (e *Env) showStocks(ctx context.Context, stocks []info.Stock) {
	var cards []any
	for _, s := range stocks[:min(len(stocks), 3)] {
		color := "mint"
		if s.Change() < 0 {
			color = "coral"
		}
		items := []any{words(s.Name, "head", "white"),
			part("number", "value", fmt.Sprintf("%.2f", s.Price), "color", "white", "label", strings.Replace(fmt.Sprintf("%+.2f%%", s.Change()), "-", "−", 1))}
		if len(s.Curve) > 1 {
			items = append(items, part("chart", "values", anys(s.Curve), "color", color, "height", 150))
		}
		cards = append(cards, part("card", "items", items))
	}
	e.draw(ctx, "Stocks", "mint", part("row", "items", cards))
}

func lookUp(ctx context.Context, env *Env, a Args) (string, error) {
	facts, err := info.LookUp(ctx, a.String("query", ""))
	if err != nil {
		return "", err
	}
	var b strings.Builder
	for _, f := range facts {
		fmt.Fprintf(&b, "%s: %s\n", f.Title, f.Text)
		if f.Picture != "" {
			fmt.Fprintf(&b, "picture: %s\n", f.Picture)
		}
	}
	if env.Screen != nil {
		f := facts[0]
		about := part("column", "items", []any{words(f.Title, "huge", "white"), words(firstSentences(f.Text, 330), "body", "soft")})
		if f.Picture != "" {
			about = part("row", "gap", 40, "items", []any{part("image", "url", f.Picture, "w", 330.0, "h", 400.0), about})
		}
		env.draw(ctx, "", "violet", about)
		b.WriteString("It is on the screen. Answer the question in one to three spoken sentences.")
	}
	return b.String(), nil
}

// firstSentences cuts text at the end of a sentence, within most bytes if it can.
func firstSentences(text string, most int) string {
	if len(text) <= most {
		return text
	}
	if i := strings.LastIndex(text[:most], ". "); i > 60 {
		return text[:i+1]
	}
	return strings.ToValidUTF8(text[:most], "") + "…"
}

func getNews(ctx context.Context, env *Env, a Args) (string, error) {
	stories, err := info.News(ctx, a.String("topic", ""))
	if err != nil {
		return "", err
	}
	var items []any
	var b strings.Builder
	for _, s := range stories {
		fmt.Fprintf(&b, "%s (%s, %s)\n", s.Title, s.Source, s.When)
		items = append(items, map[string]any{"text": s.Title, "detail": s.Source + "   " + s.When, "tap": "news: " + s.Title})
	}
	if env.Screen != nil && len(items) > 0 {
		title := "News"
		if topic := a.String("topic", ""); topic != "" {
			title = "News: " + topic
		}
		env.draw(ctx, title, "sky", part("list", "items", items))
		b.WriteString("They are on the screen: sum up the two or three that matter most, do not read them all.")
	}
	return b.String(), nil
}

// -- Lists --

var listLock sync.Mutex

func listsPath() string { return filepath.Join(filepath.Dir(config.ConfigPath()), "lists.json") }

func changeList(ctx context.Context, env *Env, a Args) (string, error) {
	listLock.Lock()
	defer listLock.Unlock()
	lists := map[string][]string{}
	if data, err := os.ReadFile(listsPath()); err == nil {
		if err := json.Unmarshal(data, &lists); err != nil {
			return "", err
		}
	}
	name := cmp.Or(strings.TrimSuffix(strings.ToLower(strings.TrimSpace(a.String("list", ""))), " list"), "shopping")
	list := lists[name]
	var items []string
	raw, ok := a["items"].([]any)
	if !ok { // "milk, eggs"
		for s := range strings.SplitSeq(a.String("items", ""), ",") {
			raw = append(raw, s)
		}
	}
	for _, i := range raw {
		if s := strings.TrimSpace(fmt.Sprint(i)); s != "" {
			items = append(items, s)
		}
	}
	same := func(s string) func(string) bool { return func(o string) bool { return strings.EqualFold(o, s) } }
	switch a.String("action", "read") {
	case "add":
		for _, i := range items {
			if !slices.ContainsFunc(list, same(i)) {
				list = append(list, i)
			}
		}
	case "remove":
		for _, i := range items {
			list = slices.DeleteFunc(list, same(i))
		}
	case "clear":
		list = nil
	}
	lists[name] = list
	data, err := json.MarshalIndent(lists, "", "  ")
	if err == nil && a.String("action", "read") != "read" {
		if err = os.MkdirAll(filepath.Dir(listsPath()), 0o755); err == nil {
			err = os.WriteFile(listsPath(), data, 0o600)
		}
	}
	if err != nil {
		return "", err
	}
	if env.Screen != nil {
		body := []any{words("Nothing on it", "title", "soft")}
		if len(list) > 0 {
			var rows []any
			for _, i := range list {
				rows = append(rows, map[string]any{"text": capital(i), "icon": "check", "tap": "done with " + i + " on the " + name + " list"})
			}
			body = []any{part("list", "items", rows)}
		}
		_ = env.Screen.Compose(ctx, map[string]any{"title": capital(name) + " list", "accent": "mint", "calm": true, "fixed": true, "body": body})
	}
	if len(list) == 0 {
		return fmt.Sprintf("The %s list is empty.", name), nil
	}
	return fmt.Sprintf("The %s list: %s.", name, strings.Join(list, ", ")), nil
}
