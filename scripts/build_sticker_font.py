"""Build the font that draws cat stickers inside a text field.

Usage:
    python scripts/build_sticker_font.py

A text field can only hold characters, so in the composer each sticker is one
private-use character and this font draws it (see Doc/stickers.md). The ids and
their order come from STICKERS in frontend/src/lib/stickers.js and the pictures
from frontend/public/stickers/cat/<id>.webp. Run it again whenever either
changes; tests/test_stickers.py fails when the font is behind.

The format is COLR/CPAL version 0, flat coloured layers, because that is the
one colour-font format Safari, Chrome, Edge and Firefox all draw (all but Safari
17.0 and 17.1, which had a bug). Each picture
is cut into LAYERS shades, darkest at the bottom; a layer covers its own shade
and every lighter one, so no gap can show between two of them.

Needs fontTools, Pillow, numpy and opencv-python-headless.
"""
import hashlib
import re
from pathlib import Path

import cv2
import numpy as np
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import newTable
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
PICTURES = ROOT / 'frontend/public/stickers/cat'
OUT = ROOT / 'frontend/src/components/cat-stickers.woff'
LIB = (ROOT / 'frontend/src/lib/stickers.js').read_text(encoding='utf-8')
IDS = re.findall(r"'([a-z]+)'", re.search(r'STICKERS = \[(.*?)\]', LIB, re.S).group(1))
FIRST = int(re.search(r'FIRST_CHAR = (0x[0-9A-Fa-f]+)', LIB).group(1), 16)

UPEM = 1000
SIZE = 1550                 # drawn width and height, in 1/1000 em
SIDE = 25                   # space on each side
MIDDLE = 345                # centre above the baseline: level with the words
WORK = 1024                 # pixels the pictures are traced at
LAYERS = 14
DETAIL = 2.0                # how far, in pixels at WORK, an outline may stray


def shades(picture):
    """(colour, mask) from the bottom layer up."""
    im = Image.open(picture).convert('RGBA')
    a = np.asarray(im).astype(np.float32) / 255
    a[..., :3] *= a[..., 3:]
    a = cv2.resize(a, (WORK, WORK), interpolation=cv2.INTER_CUBIC)
    a = cv2.GaussianBlur(a, (0, 0), 1.5)
    solid = a[..., 3] > .5
    rgb = np.clip(a[..., :3] / np.maximum(a[..., 3:], 1e-3), 0, 1)
    pixels = rgb[solid]
    cv2.setRNGSeed(1)
    _, label, colour = cv2.kmeans(
        pixels[::7], LAYERS, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 60, 1e-4),
        3, cv2.KMEANS_PP_CENTERS)
    colour = colour[np.argsort(colour @ np.float32([.299, .587, .114]))]
    nearest = np.concatenate([
        np.argmin(((part[:, None] - colour[None]) ** 2).sum(-1), 1)
        for part in np.array_split(pixels, 40)])
    rank = np.full(solid.shape, -1)
    rank[solid] = nearest
    for i, c in enumerate(colour):
        yield tuple(float(v) for v in c), (rank >= i).astype(np.uint8)


def outline(mask):
    pen = TTGlyphPen(None)
    k = SIZE / WORK
    contours, _ = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    for c in contours:      # holes come back wound the other way, as a font wants
        if cv2.contourArea(c) < 30:
            continue
        c = cv2.approxPolyDP(c, DETAIL, True)[:, 0]
        if len(c) < 3:
            continue
        points = [(round(SIDE + (x + .5) * k), round(MIDDLE + SIZE / 2 - (y + .5) * k)) for x, y in c]
        pen.moveTo(points[0])
        for p in points[1:]:
            pen.lineTo(p)
        pen.closePath()
    return pen.glyph()


def build():
    glyphs = {'.notdef': TTGlyphPen(None).glyph()}
    palette, colr = [], {}
    for sticker in IDS:
        layers = []
        for i, (colour, mask) in enumerate(shades(PICTURES / f'{sticker}.webp')):
            name = f'{sticker}.{i}'
            glyphs[name] = outline(mask)
            if colour not in palette:
                palette.append(colour)
            layers.append((name, palette.index(colour)))
        glyphs[sticker] = glyphs[f'{sticker}.0']     # the shape alone, without colour support
        colr[sticker] = layers
    order = ['.notdef', *IDS, *(g for g in glyphs if '.' in g and g != '.notdef')]
    fb = FontBuilder(UPEM, isTTF=True)
    fb.setupGlyphOrder(order)
    fb.setupCharacterMap({FIRST + i: s for i, s in enumerate(IDS)})
    fb.setupGlyf(glyphs)
    fb.setupHorizontalMetrics({g: (SIZE + 2 * SIDE, glyphs[g].xMin if glyphs[g].numberOfContours else 0) for g in order})
    # Ordinary text metrics: the picture is taller, but must not stretch its line.
    fb.setupHorizontalHeader(ascent=900, descent=-250)
    fb.setupOS2(sTypoAscender=900, sTypoDescender=-250, sTypoLineGap=0, usWinAscent=1150, usWinDescent=450)
    # The test compares this with the pictures of the day.
    made_from = hashlib.sha256(b''.join((PICTURES / f'{i}.webp').read_bytes() for i in IDS)).hexdigest()
    fb.setupNameTable({'familyName': 'Arch Bay Stickers', 'styleName': 'Regular', 'uniqueFontIdentifier': made_from})
    fb.setupPost(keepGlyphNames=True)
    fb.setupCOLR(colr, version=0)
    fb.setupCPAL([[(*c, 1.0) for c in palette]])
    gasp = fb.font['gasp'] = newTable('gasp')
    gasp.version, gasp.gaspRange = 1, {0xFFFF: 0x000A}     # smooth, never snapped to pixels
    fb.font.flavor = 'woff'
    fb.font['head'].created = fb.font['head'].modified = 3_849_724_800     # same input, same file
    fb.font.recalcTimestamp = False
    fb.save(OUT)
    print(f'{len(IDS)} stickers, {OUT.stat().st_size / 1024:.0f} KB')


if __name__ == '__main__':
    build()
