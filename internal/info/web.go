package info

import (
	"context"
	"encoding/xml"
	"fmt"
	"html"
	"net/url"
	"regexp"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/bryfur/ovi-voice-assistant/internal/web"
)

// Story is a piece of news.
type Story struct{ Title, URL, Source, When string }

var (
	tags       = regexp.MustCompile(`(?s)<script.*?</script>|<style.*?</style>|<nav.*?</nav>|<header.*?</header>|<footer.*?</footer>|<[^>]*>`)
	spaces     = regexp.MustCompile(`[ \t\r\f\v]+`)
	blankLines = regexp.MustCompile(`\n\s*\n+`)
)

// Fact is what Wikipedia has on something.
type Fact struct{ Title, Text, URL, Picture string }

// LookUp finds the pages of Wikipedia that suit a question best.
func LookUp(ctx context.Context, query string) ([]Fact, error) {
	var found struct{ Pages []struct{ Key, Title string } }
	address := "https://en.wikipedia.org/w/rest.php/v1/search/page?limit=3&q=" + url.QueryEscape(query)
	if err := web.GetJSON(ctx, address, &found); err != nil || len(found.Pages) == 0 {
		time.Sleep(300 * time.Millisecond) // its search is sometimes too busy
		address = "https://en.wikipedia.org/w/rest.php/v1/search/title?limit=3&q=" + url.QueryEscape(query)
		if err := web.GetJSON(ctx, address, &found); err != nil {
			return nil, err
		}
	}
	facts := make([]Fact, len(found.Pages))
	var wg sync.WaitGroup
	for i, p := range found.Pages {
		wg.Go(func() {
			var s struct {
				Title, Extract string
				Thumbnail      struct{ Source string }
				ContentURLs    struct{ Desktop struct{ Page string } } `json:"content_urls"`
			}
			if web.GetJSON(ctx, "https://en.wikipedia.org/api/rest_v1/page/summary/"+url.PathEscape(p.Key), &s) == nil {
				facts[i] = Fact{s.Title, s.Extract, s.ContentURLs.Desktop.Page, s.Thumbnail.Source}
			}
		})
	}
	wg.Wait()
	facts = slices.DeleteFunc(facts, func(f Fact) bool { return f.Text == "" })
	if len(facts) == 0 {
		return nil, fmt.Errorf("nothing found for %q", query)
	}
	return facts, nil
}

// Read gets the words of a page.
func Read(ctx context.Context, address string) (string, error) {
	page, err := web.Get(ctx, address, 8<<20)
	if err != nil {
		return "", err
	}
	text := html.UnescapeString(tags.ReplaceAllString(string(page), "\n"))
	text = strings.TrimSpace(blankLines.ReplaceAllString(spaces.ReplaceAllString(text, " "), "\n"))
	if len(text) > 6000 {
		text = strings.ToValidUTF8(text[:6000], "") + "…"
	}
	return text, nil
}

// News gets the headlines, about a topic if there is one.
func News(ctx context.Context, topic string) ([]Story, error) {
	address := "https://news.google.com/rss?hl=en-US&gl=US&ceid=US:en"
	if topic != "" {
		address = "https://news.google.com/rss/search?hl=en-US&gl=US&ceid=US:en&q=" + url.QueryEscape(topic)
	}
	data, err := web.Get(ctx, address, 8<<20)
	if err != nil {
		return nil, err
	}
	var feed struct {
		Items []struct {
			Title   string `xml:"title"`
			Link    string `xml:"link"`
			PubDate string `xml:"pubDate"`
			Source  string `xml:"source"`
		} `xml:"channel>item"`
	}
	if err := xml.Unmarshal(data, &feed); err != nil {
		return nil, err
	}
	var stories []Story
	for _, i := range feed.Items[:min(len(feed.Items), 8)] {
		h := Story{Title: strings.TrimSuffix(i.Title, " - "+i.Source), URL: i.Link, Source: i.Source}
		if at, err := time.Parse(time.RFC1123, i.PubDate); err == nil {
			h.When = ago(time.Since(at))
		}
		stories = append(stories, h)
	}
	return stories, nil
}

func ago(d time.Duration) string {
	switch {
	case d < time.Hour:
		return fmt.Sprintf("%d min ago", max(int(d.Minutes()), 1))
	case d < 24*time.Hour:
		return fmt.Sprintf("%d h ago", int(d.Hours()))
	}
	return fmt.Sprintf("%d days ago", int(d.Hours()/24))
}
