package info

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"net/url"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/bryfur/ovi-voice-assistant/internal/web"
)

// Stock is a share's price and its day.
type Stock struct {
	Symbol, Name string
	Price, Close float64 // Close: what the change is measured from
	Session      string  // open, pre, post or closed
	Curve        []int   // the day until now, in 1/100 % from Close
	Length       float64 // how much of the session that is, 0 to 1
}

// Change is in percent.
func (s Stock) Change() float64 {
	if s.Close == 0 {
		return 0
	}
	return (s.Price/s.Close - 1) * 100
}

// curvePoints is how finely a day is drawn.
const curvePoints = 200

// Prices gets live prices from CNBC's quote service, all in one request.
func Prices(ctx context.Context, symbols []string) ([]Stock, error) {
	var r struct {
		FormattedQuoteResult struct {
			FormattedQuote json.RawMessage
		}
	}
	err := web.GetJSON(ctx, "https://quote.cnbc.com/quote-html-webservice/restQuote/symbolType/symbol?requestMethod=itv&noform=1&partnerId=2&fund=0&exthrs=1&output=json&symbols="+
		url.QueryEscape(strings.Join(symbols, "|")), &r)
	if err != nil {
		return nil, err
	}
	type quote struct {
		Symbol, OnAirName, Name, Last, Change, CurmktStatus string
		ExtendedMktQuote                                    struct{ Last, Type string }
	}
	var all []quote
	if err := json.Unmarshal(r.FormattedQuoteResult.FormattedQuote, &all); err != nil {
		var one quote
		if err := json.Unmarshal(r.FormattedQuoteResult.FormattedQuote, &one); err != nil {
			return nil, err
		}
		all = []quote{one}
	}
	found := map[string]Stock{}
	for _, q := range all {
		s := Stock{Symbol: q.Symbol, Name: company(q.OnAirName, q.Name), Price: number(q.Last), Session: session(q.CurmktStatus)}
		s.Close = s.Price - number(q.Change)
		if late := number(q.ExtendedMktQuote.Last); late > 0 && s.Session != "open" {
			if q.ExtendedMktQuote.Type == "PRE_MKT" { // before the bell, from the last close
				s.Close = s.Price
			}
			s.Price = late
		}
		if s.Price > 0 {
			found[q.Symbol] = s
		}
	}
	var out []Stock
	for _, symbol := range symbols {
		if s, ok := found[symbol]; ok {
			out = append(out, s)
		}
	}
	if len(out) == 0 {
		return nil, fmt.Errorf("no prices for %s", strings.Join(symbols, ", "))
	}
	return out, nil
}

// Curves adds the day's course from Yahoo Finance.
func Curves(ctx context.Context, stocks []Stock) error {
	type day struct {
		Timestamp  []int64
		Close      []*float64
		Start, End int64
	}
	all := map[string]day{}
	var mu sync.Mutex
	var wg sync.WaitGroup
	var failed error
	for at := 0; at < len(stocks); at += 20 {
		var names []string
		for _, s := range stocks[at:min(at+20, len(stocks))] {
			names = append(names, s.Symbol)
		}
		wg.Go(func() {
			part := map[string]day{}
			err := web.GetJSON(ctx, "https://query1.finance.yahoo.com/v8/finance/spark?range=1d&interval=1m&symbols="+url.QueryEscape(strings.Join(names, ",")), &part)
			mu.Lock()
			defer mu.Unlock()
			if err != nil {
				failed = err
			}
			for k, v := range part {
				all[k] = v
			}
		})
	}
	wg.Wait()
	if failed != nil && len(all) == 0 {
		return failed
	}
	length := 0.0
	for _, d := range all {
		if n := len(d.Timestamp); n > 1 && d.End > d.Start {
			length = max(length, float64(d.Timestamp[n-1]-d.Start)/float64(d.End-d.Start))
		}
	}
	length = min(max(length, 0.003), 1)
	for i := range stocks {
		s, d := &stocks[i], all[stocks[i].Symbol]
		s.Length = length
		var times, prices []float64
		for k, p := range d.Close {
			if p != nil && k < len(d.Timestamp) {
				times, prices = append(times, float64(d.Timestamp[k]-d.Start)/float64(d.End-d.Start)), append(prices, *p)
			}
		}
		if len(prices) < 2 || s.Close == 0 {
			continue
		}
		s.Curve = make([]int, curvePoints)
		k := 0
		for x := range curvePoints {
			t := length * float64(x) / (curvePoints - 1)
			for k+2 < len(times) && times[k+1] < t {
				k++
			}
			part := min(max((t-times[k])/max(times[k+1]-times[k], 1e-9), 0), 1)
			price := prices[k] + (prices[k+1]-prices[k])*part
			s.Curve[x] = int(math.Round((price/s.Close - 1) * 10000))
		}
	}
	return nil
}

// StocksMessage is the market for the screen; curves only when there are new ones.
func StocksMessage(stocks []Stock, curves bool) map[string]any {
	list := []map[string]any{}
	for _, s := range stocks {
		x := map[string]any{"s": s.Symbol, "p": math.Round(s.Price*1e4) / 1e4, "c": math.Round(s.Close*1e4) / 1e4}
		if curves {
			x["n"] = s.Name
			steps, last := make([]int, len(s.Curve)), 0 // steps are shorter to write
			for i, v := range s.Curve {
				steps[i], last = v-last, v
			}
			x["d"] = steps
		}
		list = append(list, x)
	}
	m := map[string]any{"t": "stocks", "session": stocks[0].Session, "list": list}
	if curves {
		m["length"] = stocks[0].Length
	}
	return m
}

func number(s string) float64 {
	v, _ := strconv.ParseFloat(strings.TrimPrefix(strings.ReplaceAll(s, ",", ""), "+"), 64)
	return v
}

func session(status string) string {
	switch status {
	case "REG_MKT":
		return "open"
	case "PRE_MKT":
		return "pre"
	case "POST_MKT":
		return "post"
	}
	return "closed"
}

// company shortens a name: "Nvidia Corp" is Nvidia.
func company(names ...string) string {
	name := ""
	for _, n := range names {
		if name = n; name != "" {
			break
		}
	}
	switch {
	case strings.HasPrefix(name, "Space Exploration"):
		return "SpaceX"
	case strings.HasPrefix(name, "Advanced Micro"):
		return "AMD"
	}
	name, _, _ = strings.Cut(name, ",")
	for _, end := range []string{" Class A", " Class C", " Corp", " Inc.", " Inc", " Group", " Trust", " Platforms"} {
		name = strings.TrimSuffix(name, end)
	}
	return name
}

// Market keeps a watchlist's prices fresh while someone is watching.
type Market struct {
	Symbols []string

	mu       sync.Mutex
	stocks   []Stock
	curvesAt time.Time
	pricesAt time.Time
}

// Get returns the market no older than a few seconds, and whether its curves are new.
func (m *Market) Get(ctx context.Context) ([]Stock, bool, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if len(m.Symbols) == 0 {
		return nil, false, fmt.Errorf("no stocks are configured")
	}
	if time.Since(m.pricesAt) < 4*time.Second {
		return m.stocks, false, nil
	}
	fresh, err := Prices(ctx, m.Symbols)
	if err != nil {
		return m.stocks, false, err
	}
	m.pricesAt = time.Now()
	same := slices.EqualFunc(fresh, m.stocks, func(a, b Stock) bool { return a.Symbol == b.Symbol })
	renew := !same || time.Since(m.curvesAt) > time.Minute
	if !renew {
		for i := range fresh {
			fresh[i].Curve, fresh[i].Length = m.stocks[i].Curve, m.stocks[i].Length
		}
	} else if err := Curves(ctx, fresh); err != nil {
		renew = false
	} else {
		m.curvesAt = time.Now()
	}
	m.stocks = fresh
	return fresh, renew, nil
}

// Renew makes the next Get bring the curves again.
func (m *Market) Renew() {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.curvesAt, m.pricesAt = time.Time{}, time.Time{}
}
