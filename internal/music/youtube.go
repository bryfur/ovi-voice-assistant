package music

import (
	"bufio"
	"bytes"
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/url"
	"os/exec"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/bryfur/ovi-voice-assistant/internal/device"
)

// youtube plays YouTube Music: yt-dlp finds tracks and resolves stream
// URLs, ffmpeg decodes them to PCM.
type youtube struct {
	ytdlp, ffmpeg string
	api           string // YouTube Music's own search; empty in tests

	mu    sync.Mutex
	links map[string]link // by track ID
}

type link struct {
	get     func() (source, error)
	staleAt time.Time
}

// linkLife is how long a link is reused; YouTube's last about six hours.
const linkLife = 2 * time.Hour

// Search asks YouTube Music first and plain YouTube if that finds nothing.
func (y *youtube) Search(ctx context.Context, query string, limit int) ([]Track, error) {
	tracks, err := y.songs(ctx, limit, query)
	if err != nil || len(tracks) == 0 {
		slog.Debug("YouTube Music itself found nothing", "query", query, "err", err)
		tracks, err = y.list(ctx, limit, "https://music.youtube.com/search?q="+url.QueryEscape(query)+"#songs")
	}
	if err != nil || len(tracks) == 0 {
		if tracks, err = y.list(ctx, limit, fmt.Sprintf("ytsearch%d:%s", limit, query)); err != nil {
			return nil, err
		}
	}
	slog.Info("YouTube Music search", "query", query, "results", len(tracks))
	return tracks, nil
}

func (y *youtube) list(ctx context.Context, limit int, target string) ([]Track, error) {
	out, err := y.run(ctx, "-j", "--flat-playlist", "--no-warnings", "--ignore-errors",
		"--playlist-end", strconv.Itoa(limit), target)
	if err != nil && len(out) == 0 {
		return nil, err
	}
	return parseTracks(out), nil
}

// Play resolves a direct audio URL and pipes it through ffmpeg as s16le PCM.
func (y *youtube) Play(ctx context.Context, track Track, out device.Output) error {
	return y.PlayFrom(ctx, track, 0, out)
}

// PlayFrom starts in the middle of a track.
func (y *youtube) PlayFrom(ctx context.Context, track Track, from time.Duration, out device.Output) error {
	src, err := y.link(track.ID)()
	if err != nil {
		y.forget(track.ID)
		return err
	}
	select {
	case <-time.After(time.Until(src.validFrom)):
	case <-ctx.Done():
		return ctx.Err()
	}
	cmd := exec.CommandContext(ctx, y.ffmpeg,
		"-reconnect", "1", "-reconnect_streamed", "1", "-reconnect_delay_max", "5",
		"-ss", strconv.FormatFloat(from.Seconds(), 'f', 1, 64), "-i", src.url, "-f", "s16le", "-ar", strconv.Itoa(Rate), "-ac", strconv.Itoa(Channels),
		"-loglevel", "error", "pipe:1")
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	pcm, err := cmd.StdoutPipe()
	if err != nil {
		return err
	}
	if err := cmd.Start(); err != nil {
		return fmt.Errorf("start ffmpeg: %w", err)
	}
	wait := sync.OnceValue(cmd.Wait)
	defer func() { _ = cmd.Process.Kill(); _ = wait() }()

	buf := make([]byte, Rate*Channels*2*20/1000) // 20 ms
	for {
		n, err := io.ReadFull(pcm, buf)
		if n > 0 {
			if err := out.SendAudio(ctx, buf[:n]); err != nil {
				return err
			}
		}
		if errors.Is(err, io.EOF) || errors.Is(err, io.ErrUnexpectedEOF) {
			if err := wait(); err != nil {
				y.forget(track.ID)
				return fmt.Errorf("ffmpeg: %w: %.300s", err, strings.TrimSpace(stderr.String()))
			}
			return nil
		} else if err != nil {
			return err
		}
	}
}

// source is where a track's audio is.  YouTube refuses a new link for its
// first few seconds.
type source struct {
	url       string
	validFrom time.Time
}

// Prepare looks a track up ahead of time, so that Play starts without a wait.
func (y *youtube) Prepare(track Track) { go y.link(track.ID)() }

// link returns the lookup of a track's audio, shared by everyone who asks.
func (y *youtube) link(id string) func() (source, error) {
	y.mu.Lock()
	defer y.mu.Unlock()
	if l, ok := y.links[id]; ok && time.Now().Before(l.staleAt) {
		return l.get
	}
	if y.links == nil {
		y.links = map[string]link{}
	}
	get := sync.OnceValues(func() (source, error) { return y.resolve(id) })
	y.links[id] = link{get, time.Now().Add(linkLife)}
	return get
}

func (y *youtube) forget(id string) {
	y.mu.Lock()
	defer y.mu.Unlock()
	delete(y.links, id)
}

func (y *youtube) resolve(id string) (source, error) {
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	out, err := y.run(ctx, "-f", "bestaudio/best", "--print", "%(available_at|0)s", "--print", "%(url)s",
		"--no-warnings", "--no-playlist", "https://music.youtube.com/watch?v="+id)
	if err != nil {
		return source{}, err
	}
	at, audio, _ := strings.Cut(strings.TrimSpace(string(out)), "\n")
	if audio == "" {
		return source{}, fmt.Errorf("yt-dlp returned no URL for %s", id)
	}
	from, _ := strconv.ParseInt(at, 10, 64)
	return source{audio, time.Unix(from, 0)}, nil
}

func (y *youtube) run(ctx context.Context, args ...string) ([]byte, error) {
	cmd := exec.CommandContext(ctx, y.ytdlp, args...)
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	out, err := cmd.Output()
	if err != nil {
		return out, fmt.Errorf("yt-dlp: %w: %s", err, strings.TrimSpace(stderr.String()))
	}
	return out, nil
}

// parseTracks reads yt-dlp's newline-delimited JSON.
func parseTracks(data []byte) []Track {
	var tracks []Track
	sc := bufio.NewScanner(bytes.NewReader(data))
	sc.Buffer(nil, 16<<20)
	for sc.Scan() {
		var e struct {
			ID, Title, Artist, Album, Creator, Uploader, Channel string
			Artists                                              []string
			Duration                                             float64
		}
		if err := json.Unmarshal(sc.Bytes(), &e); err != nil || e.ID == "" {
			continue
		}
		artist := cmp.Or(e.Artist, strings.Join(e.Artists, ", "), e.Creator, e.Uploader, e.Channel)
		tracks = append(tracks, Track{
			Title: e.Title, Artist: strings.TrimSuffix(artist, " - Topic"), Album: e.Album,
			Duration: int(e.Duration), ID: e.ID, Service: "youtube",
		})
	}
	return tracks
}
