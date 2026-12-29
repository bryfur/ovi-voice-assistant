// Package web fetches from the internet, and only from there. Addresses come
// from the model and from pages it has read, which must not lead it to the
// router, a camera, or anything else on the network the server is in.
package web

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/netip"
	"syscall"
	"time"
)

// browser is who we say we are: some services turn away programs.
const browser = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0 Safari/537.36"

// Local lets tests fetch from this computer.
var Local = false

var errLocal = errors.New("not an address on the internet")

var client = &http.Client{Timeout: 15 * time.Second, Transport: &http.Transport{
	DialContext:       (&net.Dialer{Timeout: 5 * time.Second, Control: public}).DialContext, // for redirects too, and after names are looked up
	ForceAttemptHTTP2: true, TLSHandshakeTimeout: 5 * time.Second, IdleConnTimeout: time.Minute, MaxIdleConnsPerHost: 4,
}}

var carrier = netip.MustParsePrefix("100.64.0.0/10") // shared address space, such as a VPN's

func public(_, address string, _ syscall.RawConn) error {
	at, err := netip.ParseAddrPort(address)
	if err != nil {
		return err
	}
	ip := at.Addr().Unmap()
	if !Local && (!ip.IsGlobalUnicast() || ip.IsPrivate() || carrier.Contains(ip)) {
		return fmt.Errorf("%s: %w", address, errLocal)
	}
	return nil
}

// Get reads what is at an address, at most so many bytes of it.
func Get(ctx context.Context, address string, most int64) ([]byte, error) {
	ctx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, address, nil)
	if err != nil {
		return nil, err
	}
	if req.URL.Scheme != "http" && req.URL.Scheme != "https" {
		return nil, fmt.Errorf("not a web address: %s", address)
	}
	req.Header.Set("User-Agent", browser)
	resp, err := client.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("%s: %s", req.URL.Host, resp.Status)
	}
	return io.ReadAll(io.LimitReader(resp.Body, most))
}

// GetJSON reads JSON into v.
func GetJSON(ctx context.Context, address string, v any) error {
	data, err := Get(ctx, address, 8<<20)
	if err != nil {
		return err
	}
	return json.Unmarshal(data, v)
}
