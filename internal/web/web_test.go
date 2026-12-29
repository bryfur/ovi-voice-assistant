package web

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestStaysOnTheInternet(t *testing.T) {
	for address, ok := range map[string]bool{"93.184.215.14:443": true, "[2606:2800:21f:cb07::1]:443": true,
		"127.0.0.1:80": false, "192.168.1.1:80": false, "10.0.0.5:80": false, "172.16.3.4:80": false, "169.254.169.254:80": false, "100.100.1.1:80": false,
		"0.0.0.0:80": false, "[::1]:80": false, "[fe80::1]:80": false, "[fd00::1]:80": false, "[::ffff:192.168.1.1]:80": false} {
		if err := public("tcp", address, nil); (err == nil) != ok {
			t.Errorf("%s: %v", address, err)
		}
	}
}

func TestGet(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/" {
			http.NotFound(w, r)
			return
		}
		fmt.Fprint(w, `{"a": 5}`)
	}))
	defer srv.Close()
	var v struct{ A int }

	refused := GetJSON(context.Background(), srv.URL, &v)
	Local = true
	defer func() { Local = false }()
	err := GetJSON(context.Background(), srv.URL, &v)
	some, _ := Get(context.Background(), srv.URL, 3)
	_, missing := Get(context.Background(), srv.URL+"/nothing", 100)
	_, file := Get(context.Background(), "file:///etc/passwd", 100)

	if !errors.Is(refused, errLocal) || err != nil || v.A != 5 || string(some) != `{"a` || missing == nil || file == nil {
		t.Fatalf("%v %v %v %q %v %v", refused, err, v, some, missing, file)
	}
}
