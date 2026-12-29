"""Turns the fonts and icons into the one block of data the UI draws from.

Layout, little endian: "OVI1", u16 fonts; per font: u16 id, i16 height, i16 cap
top, u16 glyphs, u32 offset of its table.  Per glyph, sorted by code: u32 code,
u32 offset of its bitmap, i16 advance, x, y, w, h, 0.  Bitmaps: 4 bits a pixel, rows
on whole bytes.
"""

from pathlib import Path
import struct

LATIN = "".join(chr(c) for c in range(32, 127)) + "°·•–—‘’“”…−×÷©®€£¥½¼¾" + "".join(chr(c) for c in range(0xC0, 0x180))
DIGITS = "0123456789"
# What a page of a story may show, large
STORY = """STAR MOON SUN CLOUD RAIN SNOW STORM HOME LEAF HEART FIRE BIRD CAT DOG FISH RABBIT BUTTERFLY TREE FLOWER MOUNTAINS BOAT ROCKET CASTLE CROWN
BED GHOST HORSE SPARKLE GIFT BOOK MUSIC FOOD CAR PLANE TROPHY""".split()
# name: (weight or None for icons, size, letters)
FONTS = {
    "CLOCK": (200, 268, DIGITS + ":"),
    "PRICE": (200, 190, DIGITS + "−-°"),
    "CENTS": (200, 84, DIGITS + ".:°−%"),
    "HUGE": (300, 64, LATIN),
    "TITLE": (400, 44, LATIN),
    "HEAD": (500, 34, LATIN),
    "BODY": (500, 27, LATIN),
    "TEXT": (500, 23, LATIN),
    "STRONG": (600, 27, LATIN),
    "ICON_HUGE": (None, 132, None),
    "ICON_BIG": (None, 72, None),
    "ICON": (None, 38, None),
    "PICTURE": (None, 210, STORY),
}


def icons(header: Path) -> dict[str, int]:
    """The icons' names and codes, from icons.h."""
    out = {}
    for line in header.read_text().splitlines():
        parts = line.replace("=", " ").replace(";", " ").replace(",", " ").split()
        for name, code in zip(parts, parts[1:]):
            if code.startswith("0xE") and name.isupper():
                out[name] = int(code, 16)
    return out


def bake(ttf_of_weight, icon_ttf: Path, here: Path) -> bytes:
    import freetype

    named = icons(here / "icons.h")
    codes = "".join(map(chr, sorted(set(named.values()))))
    head, tables, bitmaps = [], [], bytearray()
    for number, (weight, size, letters) in enumerate(FONTS.values()):
        face = freetype.Face(str(icon_ttf if weight is None else ttf_of_weight(weight)))
        face.set_pixel_sizes(0, size)
        ascent, descent = face.size.ascender >> 6, -(face.size.descender >> 6)
        glyphs = []
        if letters is STORY:
            letters = [chr(named[name]) for name in STORY]
        for letter in sorted(set(letters or codes)):
            if face.get_char_index(letter) == 0:
                if weight is None:
                    raise ValueError(f"no icon {ord(letter):#x} in {icon_ttf}")
                continue
            face.load_char(letter, freetype.FT_LOAD_RENDER | freetype.FT_LOAD_TARGET_LIGHT)
            g, bm = face.glyph, face.glyph.bitmap
            glyphs.append((ord(letter), len(bitmaps), round(g.linearHoriAdvance / 65536), g.bitmap_left, ascent - g.bitmap_top, bm.width, bm.rows))
            for y in range(bm.rows):
                row = [min(15, (v + 8) // 17) for v in bm.buffer[y * bm.pitch : y * bm.pitch + bm.width]]
                row += [0] * (len(row) & 1)
                bitmaps += bytes(a << 4 | b for a, b in zip(row[::2], row[1::2]))
        cap = next((g[4] for g in glyphs if chr(g[0]) in "H0"), 0)
        head.append((number, ascent + descent, cap, len(glyphs)))
        tables.append(glyphs)
    start = 6 + 12 * len(head)
    base = start + sum(20 * len(t) for t in tables)
    out, at = bytearray(b"OVI1" + struct.pack("<H", len(head))), start
    for h, t in zip(head, tables):
        out += struct.pack("<HhhHI", *h, at)
        at += 20 * len(t)
    for t in tables:
        for code, offset, *box in t:
            out += struct.pack("<II6h", code, base + offset, *box, 0)
    return bytes(out + bitmaps)
