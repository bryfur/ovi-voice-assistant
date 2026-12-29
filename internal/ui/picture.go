package ui

import (
	"bytes"
	"context"
	"fmt"
	"image"
	"image/color"
	_ "image/gif"
	_ "image/jpeg"
	_ "image/png"
	"math"

	"golang.org/x/image/draw"
	_ "golang.org/x/image/webp"

	"github.com/bryfur/ovi-voice-assistant/internal/web"
)

// Picture is an image in the panel's format, with the two colors that suit it.
type Picture struct {
	Width, Height int
	Pixels        []byte // RGB565, little endian, dithered
	One, Two      string // "#rrggbb"
}

const (
	maxPicture = 12 << 20 // bytes
	maxPixels  = 50e6     // a small file can hold a picture that fills the memory
)

// Fetch gets a picture from the web, cut to fill width x height.
func Fetch(ctx context.Context, url string, width, height int) (*Picture, error) {
	data, err := web.Get(ctx, url, maxPicture)
	if err != nil {
		return nil, err
	}
	head, _, err := image.DecodeConfig(bytes.NewReader(data))
	if err != nil {
		return nil, err
	}
	if head.Width < 1 || head.Height < 1 || head.Width*head.Height > maxPixels {
		return nil, fmt.Errorf("a picture of %d x %d", head.Width, head.Height)
	}
	img, _, err := image.Decode(bytes.NewReader(data))
	if err != nil {
		return nil, err
	}
	return Prepare(img, width, height), nil
}

var bayer = [4][4]int{{0, 8, 2, 10}, {12, 4, 14, 6}, {3, 11, 1, 9}, {15, 7, 13, 5}}

// Prepare scales and cuts an image to fill width x height.
func Prepare(img image.Image, width, height int) *Picture {
	b := img.Bounds()
	scale := max(float64(width)/float64(b.Dx()), float64(height)/float64(b.Dy()))
	w, h := int(float64(width)/scale), int(float64(height)/scale)
	from := image.Rect(0, 0, w, h).Add(b.Min).Add(image.Pt((b.Dx()-w)/2, (b.Dy()-h)/2))
	dst := image.NewRGBA(image.Rect(0, 0, width, height))
	draw.CatmullRom.Scale(dst, dst.Bounds(), img, from, draw.Src, nil)

	p := &Picture{Width: width, Height: height, Pixels: make([]byte, 0, width*height*2)}
	for y := range height {
		for x := range width {
			c, n := dst.RGBAAt(x, y), bayer[y&3][x&3]
			r, g, b := min(int(c.R)+n/2, 255)>>3, min(int(c.G)+n/4, 255)>>2, min(int(c.B)+n/2, 255)>>3
			v := r<<11 | g<<5 | b
			p.Pixels = append(p.Pixels, byte(v), byte(v>>8))
		}
	}
	p.One, p.Two = palette(dst)
	return p
}

// palette picks the strongest color and the strongest one unlike it, made
// bright enough to be light.
func palette(img *image.RGBA) (one, two string) {
	const slots = 24
	var weight [slots]float64
	var sum [slots][3]float64
	b := img.Bounds()
	for y := b.Min.Y; y < b.Max.Y; y += 3 {
		for x := b.Min.X; x < b.Max.X; x += 3 {
			c := img.RGBAAt(x, y)
			h, s, v := hsv(c)
			w := s * s * v
			i := int(h*slots) % slots
			weight[i] += w
			sum[i][0] += w * float64(c.R)
			sum[i][1] += w * float64(c.G)
			sum[i][2] += w * float64(c.B)
		}
	}
	best := func(far int) int {
		at := -1
		for i, w := range weight {
			d := 0
			if far >= 0 {
				d = min((i-far+slots)%slots, (far-i+slots)%slots)
			}
			if (far < 0 || d >= 4) && w > 0 && (at < 0 || w > weight[at]) {
				at = i
			}
		}
		return at
	}
	name := func(i int, otherwise string) string {
		if i < 0 || weight[i] < 4 {
			return otherwise
		}
		r, g, b := sum[i][0]/weight[i], sum[i][1]/weight[i], sum[i][2]/weight[i]
		up := 235 / max(r, g, b, 1)
		return fmt.Sprintf("#%02X%02X%02X", int(r*up), int(g*up), int(b*up))
	}
	first := best(-1)
	return name(first, "#8FA0C8"), name(best(first), "#5A6BFF")
}

func hsv(c color.RGBA) (h, s, v float64) {
	r, g, b := float64(c.R)/255, float64(c.G)/255, float64(c.B)/255
	hi, lo := max(r, g, b), min(r, g, b)
	d := hi - lo
	if d == 0 {
		return 0, 0, hi
	}
	switch hi {
	case r:
		h = math.Mod((g-b)/d+6, 6)
	case g:
		h = (b-r)/d + 2
	default:
		h = (r-g)/d + 4
	}
	return h / 6, d / hi, hi
}
