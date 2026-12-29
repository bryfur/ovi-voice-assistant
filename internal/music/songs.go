package music

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"regexp"
	"strconv"
	"strings"
	"time"
)

// musicAPI is what YouTube Music's own page searches with. Unlike yt-dlp's
// list it knows artists, albums, lengths and covers, and it is quicker.
const musicAPI = "https://music.youtube.com/youtubei/v1/search?prettyPrint=false"

const songsOnly = "EgWKAQIIAWoKEAkQBRAKEAMQBA=="

var (
	length   = regexp.MustCompile(`^(?:(\d+):)?(\d+):(\d\d)$`)
	artSized = regexp.MustCompile(`=w\d+-h\d+.*$`)
)

// songs searches YouTube Music for songs.
func (y *youtube) songs(ctx context.Context, limit int, query string) ([]Track, error) {
	if y.api == "" {
		return nil, nil
	}
	ctx, cancel := context.WithTimeout(ctx, 6*time.Second)
	defer cancel()
	body, _ := json.Marshal(map[string]any{
		"context": map[string]any{"client": map[string]any{"clientName": "WEB_REMIX", "clientVersion": "1." + time.Now().AddDate(0, 0, -14).Format("20060102") + ".01.00", "hl": "en", "gl": "US"}},
		"query":   query, "params": songsOnly,
	})
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, y.api, bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Origin", "https://music.youtube.com")
	req.Header.Set("User-Agent", "Mozilla/5.0")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("YouTube Music: %s", resp.Status)
	}
	var page any
	if err := json.NewDecoder(resp.Body).Decode(&page); err != nil {
		return nil, err
	}
	return parseSongs(page, limit), nil
}

// parseSongs reads the songs out of a page of results.
func parseSongs(page any, limit int) []Track {
	var tracks []Track
	each(page, "musicResponsiveListItemRenderer", func(item map[string]any) {
		if len(tracks) >= limit {
			return
		}
		t := Track{Service: "youtube"}
		if data, ok := item["playlistItemData"].(map[string]any); ok {
			t.ID, _ = data["videoId"].(string)
		}
		var columns []string
		each(item["flexColumns"], "text", func(text map[string]any) {
			var b strings.Builder
			runs, _ := text["runs"].([]any)
			for _, r := range runs {
				if run, ok := r.(map[string]any); ok {
					s, _ := run["text"].(string)
					b.WriteString(s)
				}
			}
			columns = append(columns, b.String())
		})
		if t.ID == "" || len(columns) < 2 {
			return
		}
		t.Title = columns[0]
		parts := strings.Split(columns[1], " • ") // artist • album • length
		if m := length.FindStringSubmatch(parts[len(parts)-1]); m != nil {
			h, _ := strconv.Atoi(m[1])
			min, _ := strconv.Atoi(m[2])
			sec, _ := strconv.Atoi(m[3])
			t.Duration, parts = h*3600+min*60+sec, parts[:len(parts)-1]
		}
		if len(parts) > 0 {
			t.Artist = parts[0]
		}
		if len(parts) > 1 {
			t.Album = parts[1]
		}
		each(item["thumbnail"], "thumbnail", func(thumb map[string]any) {
			all, _ := thumb["thumbnails"].([]any)
			if len(all) == 0 {
				return
			}
			last, _ := all[len(all)-1].(map[string]any)
			if u, _ := last["url"].(string); u != "" {
				t.Art = artSized.ReplaceAllString(u, "=w544-h544-l90-rj")
			}
		})
		tracks = append(tracks, t)
	})
	return tracks
}

// each calls f for every object called key inside v, outermost first.
func each(v any, key string, f func(map[string]any)) {
	switch v := v.(type) {
	case map[string]any:
		for k, inner := range v {
			if m, ok := inner.(map[string]any); ok && k == key {
				f(m)
			}
			each(inner, key, f)
		}
	case []any:
		for _, inner := range v {
			each(inner, key, f)
		}
	}
}
