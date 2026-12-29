package music

import (
	"encoding/json"
	"testing"
)

const songsPage = `{"contents":[{"musicShelfRenderer":{"contents":[{"musicResponsiveListItemRenderer":{
 "playlistItemData":{"videoId":"abc"},
 "thumbnail":{"musicThumbnailRenderer":{"thumbnail":{"thumbnails":[{"url":"https://x/a=w60-h60-l90-rj"},{"url":"https://x/a=w120-h120-l90-rj"}]}}},
 "flexColumns":[
  {"musicResponsiveListItemFlexColumnRenderer":{"text":{"runs":[{"text":"I'm Me"}]}}},
  {"musicResponsiveListItemFlexColumnRenderer":{"text":{"runs":[{"text":"Lil Wayne"},{"text":" • "},{"text":"The Leak"},{"text":" • "},{"text":"4:56"}]}}}]}},
 {"musicResponsiveListItemRenderer":{"flexColumns":[]}}]}}]}`

func TestParseSongs(t *testing.T) {
	var page any
	if err := json.Unmarshal([]byte(songsPage), &page); err != nil {
		t.Fatal(err)
	}

	got := parseSongs(page, 5)

	want := Track{Title: "I'm Me", Artist: "Lil Wayne", Album: "The Leak", Duration: 296, ID: "abc", Service: "youtube", Art: "https://x/a=w544-h544-l90-rj"}
	if len(got) != 1 || got[0] != want {
		t.Fatalf("got %+v", got)
	}
}
