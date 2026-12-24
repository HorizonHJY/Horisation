"""Server-side share card for a seller's active listings.

The card used to be drawn in the browser with html2canvas, which meant a
CORS dance for every R2 photo, a Google Fonts wait for Chinese glyphs and a
rasteriser that stalled on phone networks. Here Pillow draws the same card
from the listing rows: one bundled font (Noto Serif CJK SC, subset to
GB2312 + Latin, see Backend/assets/fonts/README.md), photos fetched with
`requests` on a thread pool, placeholders for anything that fails.

Public API:
    export_card_png(listings, username, lang, categories) -> bytes  (cached 60 s)
    render_card(listings, username, lang, categories, fetch=...) -> bytes
    cache_key(username, lang, listings) -> str

Only active listings should be passed in; the controller filters. No seller
name, view counts or dates go on the card: it is meant for strangers.
"""
from __future__ import annotations

import hashlib
import io
from functools import partial
import logging
import threading
import time
import unicodedata
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from PIL import Image, ImageDraw, ImageFont, ImageOps

log = logging.getLogger(__name__)

# ── Geometry (2× of the 420 px card the browser used to draw) ─────────────────
SCALE = 2
WIDTH = 420 * SCALE                 # 840
PAD_X = 24 * SCALE
PAD_Y = 20 * SCALE
THUMB = 88 * SCALE                  # 176 px cover-cropped square
THUMB_RADIUS = 6 * SCALE
GAP = 12 * SCALE
ROW_PAD = 12 * SCALE
TEXT_W = WIDTH - 2 * PAD_X - THUMB - GAP
CARD_RADIUS = 8 * SCALE

# ── Palette (matches the old in-page card) ────────────────────────────────────
INK = (26, 26, 26)
MUTED = (102, 102, 102)
META = (90, 98, 112)
PRICE = (165, 50, 31)
RULE = (236, 232, 224)
HEADER_RULE = (216, 211, 200)
TAG_BG = (238, 241, 245)
THUMB_BG = (245, 245, 245)
PLACEHOLDER_INK = (201, 201, 201)
BADGE_BG = (26, 26, 26, 184)
WHITE = (255, 255, 255)

FONT_PATH = Path(__file__).resolve().parents[1] / 'assets' / 'fonts' / 'NotoSerifCJKsc-Regular.subset.otf'

FETCH_TIMEOUT = 5          # seconds per photo, per attempt
FETCH_RETRY_PAUSE = 0.3    # before the one retry (timeout, connection error, 429, 5xx)
FETCH_WORKERS = 4
THUMB_CACHE_MAX = 256      # cover-cropped thumbnails kept in memory
PNG_TTL = 60               # seconds a finished card is served from memory

CONDITION_LABELS = {
    'en': {'new': 'Brand new', 'used_6m': 'Used ~6 months', 'used_1y': 'Used ~1 year', 'used_1y_plus': 'Used 1 year+'},
    'zh': {'new': '全新', 'used_6m': '使用半年', 'used_1y': '使用一年', 'used_1y_plus': '使用一年以上'},
}
DELIVERY_LABELS = {
    'en': {'pickup': 'Pickup', 'free': 'Free delivery', 'fee': 'Delivery {fee}'},
    'zh': {'pickup': '可自提', 'free': '可免费配送', 'fee': '配送费 {fee}'},
}


def money(n) -> str:
    """Always $12.00, whatever the language (same as the client's fmt.money)."""
    return f'${float(n):.2f}'


# ── Fonts ─────────────────────────────────────────────────────────────────────
_fonts: dict[int, ImageFont.FreeTypeFont] = {}
_font_lock = threading.Lock()


def _font(size: int) -> ImageFont.FreeTypeFont:
    with _font_lock:
        f = _fonts.get(size)
        if f is None:
            f = _fonts[size] = ImageFont.truetype(str(FONT_PATH), size)
        return f


def _is_cjk(ch: str) -> bool:
    cp = ord(ch)
    return (0x2E80 <= cp <= 0x9FFF) or (0xF900 <= cp <= 0xFAFF) or (0xFF00 <= cp <= 0xFFEF)


def clean_text(s) -> str:
    """One line of printable text. Newlines collapse to spaces; emoji and other
    astral-plane characters, variation selectors and zero-width joiners are
    dropped because the subset font has no glyphs for them and a row of tofu
    boxes is worse than nothing. Characters inside the BMP that the subset
    does not cover (rare hanzi, Hangul) render as the font's .notdef box."""
    if s is None:
        return ''
    out = []
    for ch in str(s):
        cp = ord(ch)
        if ch in '\r\n\t':
            out.append(' ')
        elif cp > 0xFFFF or 0xFE00 <= cp <= 0xFE0F or cp in (0x200D, 0x200B, 0x200C, 0xFEFF):
            continue
        elif unicodedata.category(ch).startswith('C'):
            continue
        else:
            out.append(ch)
    return ' '.join(''.join(out).split())


def _units(text: str) -> list[str]:
    """Break text into wrap units: each CJK character on its own, Latin words
    whole, spaces attached to the unit before them."""
    units, cur = [], ''
    for ch in text:
        if _is_cjk(ch):
            if cur:
                units.append(cur)
                cur = ''
            units.append(ch)
        elif ch == ' ':
            cur += ch
            units.append(cur)
            cur = ''
        else:
            cur += ch
    if cur:
        units.append(cur)
    return units


def _fit_prefix(text: str, font, width: int, suffix: str = '') -> int:
    """Length of the longest prefix of `text` that, with `suffix` appended,
    is no wider than `width`.

    The probe doubles from a few characters and then bisects, so the cost
    follows the length of the answer (one line of text), not the length of
    `text`. Measuring a 4,000-character string once is already slow, and the
    old one-character-at-a-time trim did it 4,000 times: about 35 s for one
    listing, with the worker blocked the whole time."""
    n = len(text)
    lo, hi = 0, 1
    while hi < n and font.getlength(text[:hi] + suffix) <= width:
        lo, hi = hi, hi * 2
    hi = min(hi, n)
    if hi == n and font.getlength(text + suffix) <= width:
        return n
    while lo < hi - 1:
        mid = (lo + hi) // 2
        if font.getlength(text[:mid] + suffix) <= width:
            lo = mid
        else:
            hi = mid
    return lo


def _ellipsize(line: str, font, width: int) -> str:
    # Same cap as wrap_text: at most one character per pixel of the column,
    # so a run of zero-width marks is cut instead of measured whole.
    line = line[:int(width) + 1].rstrip()
    # Jump close to the answer first; the loop below then runs a step or two
    # and keeps the exact trimming rule (drop a character, drop the spaces
    # before it) the card has always used.
    line = line[:_fit_prefix(line, font, width, '…') + 1].rstrip()
    while line and font.getlength(line + '…') > width:
        line = line[:-1].rstrip()
    return line + '…'


def wrap_text(text: str, font, width: int, max_lines: int) -> list[str]:
    """Greedy wrap for mixed CJK/Latin. Latin words stay whole unless a single
    word is wider than the column; the last allowed line ends in an ellipsis
    when text remains."""
    text = clean_text(text)
    if not text:
        return []
    lines, cur = [], ''
    units = _units(text)
    i = 0
    while i < len(units):
        u = units[i]
        # A unit can be a whole description typed without a space, and a
        # line can be made of zero-width marks that never fill the column.
        # A line with more characters than the column has pixels is taken as
        # full without measuring it, so no line grows with the text; the
        # split below still finds what fits of an over-long unit.
        if len(cur) + len(u) <= width and font.getlength(cur + u.rstrip()) <= width:
            cur += u
            i += 1
            continue
        if not cur:
            # A single unit wider than the column: split it by character.
            head = u[:_fit_prefix(u, font, width)] or u[0]
            lines.append(head)
            units[i] = u[len(head):]
            if not units[i]:
                i += 1
        else:
            lines.append(cur.rstrip())
            cur = ''
        if len(lines) == max_lines:
            rest = cur + ''.join(units[i:])
            if rest.strip():
                lines[-1] = _ellipsize(lines[-1] + ' ' + rest if lines[-1] else rest, font, width)
            return lines
    if cur.strip():
        lines.append(cur.rstrip())
    return lines[:max_lines]


# ── Photos ────────────────────────────────────────────────────────────────────
_thumb_cache: OrderedDict[str, Image.Image] = OrderedDict()
_thumb_lock = threading.Lock()
_pool = ThreadPoolExecutor(max_workers=FETCH_WORKERS, thread_name_prefix='export-card')


def _fetch_bytes(url: str, timeout: float = FETCH_TIMEOUT) -> bytes:
    """One download attempt."""
    r = requests.get(url, timeout=timeout, headers={'User-Agent': 'ArchBay-export-card/1'})
    r.raise_for_status()
    return r.content


def _retryable(exc: Exception) -> bool:
    """Worth a second try: the request timed out, the connection dropped, or
    the bucket answered 429 / 5xx. A 404 or a 403 will not get better."""
    if isinstance(exc, requests.HTTPError):
        status = exc.response.status_code if exc.response is not None else 0
        return status == 429 or status >= 500
    return isinstance(exc, (requests.Timeout, requests.ConnectionError, TimeoutError))


def fetch_bytes(url: str, *, deadline_at: float | None = None, clock=time.monotonic, sleep=time.sleep) -> bytes:
    """The photo's bytes, with one retry after a timeout, a dropped
    connection, a 429 or a 5xx. `deadline_at` (on `clock`) is the caller's
    limit for the whole export: no attempt starts after it and no attempt may
    run past it, so a retry never makes an export longer than it was."""
    for attempt in (0, 1):
        timeout = FETCH_TIMEOUT
        if deadline_at is not None:
            left = deadline_at - clock()
            if left <= 0.05:
                raise TimeoutError('the export time limit passed before this photo was downloaded')
            timeout = min(FETCH_TIMEOUT, left)
        try:
            return _fetch_bytes(url, timeout)
        except Exception as exc:
            if attempt or not _retryable(exc):
                raise
            if deadline_at is None or deadline_at - clock() > FETCH_RETRY_PAUSE + 0.05:
                sleep(FETCH_RETRY_PAUSE)
    raise AssertionError('unreachable')


def decode_photo(raw: bytes, work):
    """`work(image)` on the decoded photo. A JPEG whose last bytes are
    missing (browsers show it; Pillow raises "image file is truncated") gets
    one more try with an end-of-image marker appended to a copy of this one
    photo: the decoder then fills the lost rows with grey instead of refusing
    the picture. ImageFile.LOAD_TRUNCATED_IMAGES is process-wide and stays
    off."""
    try:
        with Image.open(io.BytesIO(raw)) as src:
            return work(src)
    except OSError as exc:
        if 'truncated' not in str(exc).lower() or raw[:2] != b'\xff\xd8':
            raise
    with Image.open(io.BytesIO(raw + b'\xff\xd9')) as src:
        return work(src)


# Why a photo did not make it into an export: url -> (reason, seconds spent).
# The fetchers write here, the renderers read it when they log the listing.
_failures: 'OrderedDict[str, tuple[str, float]]' = OrderedDict()
_failure_lock = threading.Lock()


def note_failure(url: str, exc: Exception, seconds: float):
    with _failure_lock:
        _failures[url] = (f'{type(exc).__name__}: {exc}'[:300], seconds)
        _failures.move_to_end(url)
        while len(_failures) > 512:
            _failures.popitem(last=False)


def log_missing_photo(kind: str, listing_id, url: str, *, pending_after: float | None = None):
    """One warning per photo an export had to leave out: which listing,
    which address, what went wrong and how long it took."""
    with _failure_lock:
        reason, seconds = _failures.pop(url, (None, None))
    if pending_after is not None and reason is None:
        reason, seconds = 'still downloading when the export time limit passed', pending_after
    log.warning('%s export: photo not loaded, listing=%s url=%s error=%s elapsed=%s',
                kind, listing_id, url, reason or 'unknown',
                f'{seconds:.2f}s' if seconds is not None else 'n/a')


def _cover_thumb(src: Image.Image, size: int) -> Image.Image:
    # Decode straight to a reduced JPEG scale: a 12-24 MP phone photo
    # takes 0.5 s at full size, 0.1 s at 2x the tile, with the same
    # 312 px result. Cold 36-photo exports then finish inside the
    # photo deadline instead of leaving the last categories blank.
    src.draft('RGB', (size * 2, size * 2))
    img = ImageOps.exif_transpose(src)
    return ImageOps.fit(img.convert('RGB'), (size, size), Image.Resampling.LANCZOS)


def fetch_thumbnail(url: str, size: int = THUMB, *, deadline_at: float | None = None) -> Image.Image | None:
    """Cover-cropped size×size RGB image for `url`, or None when the fetch
    or decode fails (the caller draws a placeholder and logs the listing;
    the reason is kept for it by note_failure). Successes are cached
    by URL + size; R2 object names are unique per upload so a URL never
    changes content. `size` defaults to the share card's thumbnail; the
    category boards (export_collection) ask for a larger tile."""
    key = url if size == THUMB else f'{url}|{size}'
    with _thumb_lock:
        img = _thumb_cache.get(key)
        if img is not None:
            _thumb_cache.move_to_end(key)
            return img
    started = time.monotonic()
    try:
        raw = fetch_bytes(url, deadline_at=deadline_at)
        img = decode_photo(raw, lambda src: _cover_thumb(src, size))
    except Exception as exc:
        note_failure(url, exc, time.monotonic() - started)
        return None
    with _thumb_lock:
        _thumb_cache[key] = img
        while len(_thumb_cache) > THUMB_CACHE_MAX:
            _thumb_cache.popitem(last=False)
    return img


def _fetch_all(urls: list[str], fetch) -> dict[str, Image.Image | None]:
    urls = list(dict.fromkeys(u for u in urls if u))
    if not urls:
        return {}
    return dict(zip(urls, _pool.map(fetch, urls)))


# ── Drawing helpers ───────────────────────────────────────────────────────────
def _rounded_paste(canvas: Image.Image, img: Image.Image, xy, radius: int):
    mask = Image.new('L', img.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, img.width - 1, img.height - 1), radius, fill=255)
    canvas.paste(img, xy, mask)


def _placeholder(size: int = THUMB) -> Image.Image:
    """Grey size×size tile with a simple picture glyph: frame, sun, two hills."""
    img = Image.new('RGB', (size, size), THUMB_BG)
    d = ImageDraw.Draw(img)
    s = size
    fx0, fy0, fx1, fy1 = s * 0.30, s * 0.34, s * 0.70, s * 0.66
    d.rounded_rectangle((fx0, fy0, fx1, fy1), radius=s * 0.03, outline=PLACEHOLDER_INK, width=max(2, s // 60))
    r = s * 0.035
    d.ellipse((fx0 + s * 0.07 - r, fy0 + s * 0.07 - r, fx0 + s * 0.07 + r, fy0 + s * 0.07 + r), fill=PLACEHOLDER_INK)
    d.polygon([(fx0 + s * 0.03, fy1 - s * 0.03), (fx0 + s * 0.15, fy0 + s * 0.14),
               (fx0 + s * 0.25, fy1 - s * 0.10), (fx0 + s * 0.31, fy0 + s * 0.20),
               (fx1 - s * 0.03, fy1 - s * 0.03)], fill=PLACEHOLDER_INK)
    return img


def _pill(d: ImageDraw.ImageDraw, x: int, y: int, text: str, font, *, fill=TAG_BG, color=META, pad_x=6 * SCALE, h=None):
    w = int(font.getlength(text)) + 2 * pad_x
    h = h or int(font.size * 1.45)
    d.rounded_rectangle((x, y, x + w, y + h), radius=h // 2, fill=fill)
    d.text((x + pad_x, y + h / 2), text, font=font, fill=color, anchor='lm')
    return w, h


# ── Labels ────────────────────────────────────────────────────────────────────
def category_label(slug, categories: dict, lang: str) -> str:
    cat = (categories or {}).get(slug) or {}
    if lang == 'zh' and cat.get('label_zh'):
        return cat['label_zh']
    return cat.get('label') or (str(slug).replace('_', ' ').title() if slug else '')


def delivery_text(l: dict, lang: str) -> str:
    labels = DELIVERY_LABELS['zh' if lang == 'zh' else 'en']
    dt = l.get('delivery_type')
    pickup = l.get('pickup_available')
    if pickup is None:
        pickup = dt in ('pickup', 'both')
    delivery = l.get('delivery_available')
    if delivery is None:
        delivery = dt in ('delivery', 'both')
    fee = l.get('delivery_fee')
    parts = []
    if pickup:
        parts.append(labels['pickup'])
    if delivery:
        parts.append(labels['fee'].format(fee=money(fee)) if fee and float(fee) > 0 else labels['free'])
    return ' · '.join(parts) or labels['pickup']


def condition_label(code, lang: str) -> str | None:
    return CONDITION_LABELS['zh' if lang == 'zh' else 'en'].get(code)


# ── Layout ────────────────────────────────────────────────────────────────────
F_WORDMARK = 22 * SCALE
F_URL = 12 * SCALE
F_TITLE = 14 * SCALE
F_PRICE = 16 * SCALE
F_ORIG = 12 * SCALE
F_TAG = 11 * SCALE
F_DESC = 11 * SCALE
F_BADGE = 10 * SCALE
TITLE_LINES = 2
DESC_LINES = 2


def _row_layout(l: dict, lang: str, categories: dict) -> dict:
    """Measure one row so the canvas height is known before drawing."""
    f_title, f_tag, f_desc = _font(F_TITLE), _font(F_TAG), _font(F_DESC)
    title = wrap_text(l.get('title'), f_title, TEXT_W, TITLE_LINES)
    tags = [category_label(l.get('category'), categories, lang)]
    cond = condition_label(l.get('condition'), lang)
    if cond:
        tags.append(cond)
    tags.append(delivery_text(l, lang))
    tags = [clean_text(t) for t in tags if clean_text(t)]
    # Pills flow left to right and wrap to a new line when the column is full.
    pill_h = int(f_tag.size * 1.45)
    pill_gap = 4 * SCALE
    rows, x = 1, 0
    for t in tags:
        w = int(f_tag.getlength(t)) + 12 * SCALE
        if x and x + w > TEXT_W:
            rows += 1
            x = 0
        x += w + pill_gap
    desc = wrap_text(l.get('description'), f_desc, TEXT_W, DESC_LINES)
    h = 0
    h += len(title) * int(F_TITLE * 1.3) + 3 * SCALE
    h += int(F_PRICE * 1.3)
    h += 4 * SCALE + rows * pill_h + (rows - 1) * pill_gap
    if desc:
        h += 4 * SCALE + len(desc) * int(F_DESC * 1.4)
    return {'title': title, 'tags': tags, 'desc': desc, 'text_h': h, 'row_h': max(THUMB, h),
            'pill_h': pill_h, 'pill_gap': pill_gap}


CARD_DEADLINE = 10.0       # seconds for all of one card's photo downloads, retries and stand-ins included


def render_card(listings: list[dict], username: str, lang: str = 'en', categories: dict | None = None,
                *, fetch=None) -> bytes:
    """Draw the card and return PNG bytes. `fetch(url) -> Image | None` is
    injectable so tests never touch the network; None means fetch_thumbnail
    under one CARD_DEADLINE for the whole card, so retries and stand-in
    photos cannot make a card take longer than its photos used to."""
    deadline_at = time.monotonic() + CARD_DEADLINE
    if fetch is None:                      # resolved now, so a test's patch is seen
        fetch = partial(fetch_thumbnail, deadline_at=deadline_at)
    lang = 'zh' if lang == 'zh' else 'en'
    categories = categories or {}
    layouts = [_row_layout(l, lang, categories) for l in listings]
    urls = [(l.get('images') or [{}])[0].get('url') for l in listings]
    thumbs = _fetch_all([u for u in urls if u], fetch)
    # A cover that would not load is replaced by the listing's next photo
    # that does; the grey tile is the last resort. Every photo left out is
    # logged with its listing.
    for idx, l in enumerate(listings):
        if not urls[idx] or thumbs.get(urls[idx]) is not None:
            continue
        log_missing_photo('share card', l.get('id'), urls[idx])
        for other in [i.get('url') for i in (l.get('images') or [])[1:] if i.get('url')]:
            if time.monotonic() >= deadline_at:
                break                       # out of time: the grey tile, not another wait
            img = fetch(other)
            if img is not None:
                urls[idx] = other
                thumbs[other] = img
                break
            log_missing_photo('share card', l.get('id'), other)

    f_mark, f_url = _font(F_WORDMARK), _font(F_URL)
    header_h = int(F_WORDMARK * 1.2) + (4 * SCALE + int(F_URL * 1.3) if username else 0) + 12 * SCALE + 2 + 16 * SCALE
    body_h = sum(lay['row_h'] + 2 * ROW_PAD for lay in layouts) + max(0, len(layouts) - 1) * 2
    height = PAD_Y + header_h + body_h + PAD_Y

    img = Image.new('RGB', (WIDTH, height), WHITE)
    d = ImageDraw.Draw(img, 'RGBA')
    y = PAD_Y

    # Header: wordmark + public profile link, one hairline under them.
    d.text((WIDTH / 2, y), 'Arch Bay', font=f_mark, fill=INK, anchor='mt', stroke_width=1, stroke_fill=INK)
    y += int(F_WORDMARK * 1.2)
    if username:
        y += 4 * SCALE
        d.text((WIDTH / 2, y), f'horizonyhj.com/u/{username}', font=f_url, fill=MUTED, anchor='mt')
        y += int(F_URL * 1.3)
    y += 12 * SCALE
    d.line((PAD_X, y, WIDTH - PAD_X, y), fill=HEADER_RULE, width=2)
    y += 2 + 16 * SCALE

    f_title, f_price, f_orig = _font(F_TITLE), _font(F_PRICE), _font(F_ORIG)
    f_tag, f_desc, f_badge = _font(F_TAG), _font(F_DESC), _font(F_BADGE)
    placeholder = None
    for idx, (l, lay) in enumerate(zip(listings, layouts)):
        y += ROW_PAD
        row_top = y
        # Thumbnail (cover crop) or placeholder, +N badge when more photos exist.
        thumb = thumbs.get(urls[idx]) if urls[idx] else None
        if thumb is None:
            placeholder = placeholder or _placeholder()
            thumb = placeholder
        _rounded_paste(img, thumb, (PAD_X, row_top), THUMB_RADIUS)
        photos = len(l.get('images') or [])
        if photos > 1:
            label = f'+{photos - 1}'
            bw = int(f_badge.getlength(label)) + 12 * SCALE
            bh = int(F_BADGE * 1.4)
            bx = PAD_X + THUMB - 4 * SCALE - bw
            by = row_top + THUMB - 4 * SCALE - bh
            d.rounded_rectangle((bx, by, bx + bw, by + bh), radius=bh // 2, fill=BADGE_BG)
            d.text((bx + bw / 2, by + bh / 2), label, font=f_badge, fill=WHITE, anchor='mm', stroke_width=1, stroke_fill=WHITE)

        # Text column.
        tx = PAD_X + THUMB + GAP
        ty = row_top
        for line in lay['title']:
            d.text((tx, ty), line, font=f_title, fill=INK, stroke_width=1, stroke_fill=INK)
            ty += int(F_TITLE * 1.3)
        ty += 3 * SCALE
        price = money(l.get('price') or 0)
        d.text((tx, ty), price, font=f_price, fill=PRICE, stroke_width=1, stroke_fill=PRICE)
        orig = l.get('original_price')
        if orig and float(orig) > float(l.get('price') or 0):
            ox = tx + f_price.getlength(price) + 6 * SCALE
            otext = money(orig)
            oy = ty + int(F_PRICE * 1.3) - int(F_ORIG * 1.3)   # baseline-align with the price
            d.text((ox, oy), otext, font=f_orig, fill=MUTED)
            mid = oy + int(F_ORIG * 0.72)
            d.line((ox, mid, ox + f_orig.getlength(otext), mid), fill=MUTED, width=max(1, SCALE // 2))
        ty += int(F_PRICE * 1.3) + 4 * SCALE
        px = tx
        for t in lay['tags']:
            w = int(f_tag.getlength(t)) + 12 * SCALE
            if px > tx and px + w > tx + TEXT_W:
                px = tx
                ty += lay['pill_h'] + lay['pill_gap']
            _pill(d, px, ty, t, f_tag, h=lay['pill_h'])
            px += w + lay['pill_gap']
        ty += lay['pill_h']
        if lay['desc']:
            ty += 4 * SCALE
            for line in lay['desc']:
                d.text((tx, ty), line, font=f_desc, fill=MUTED)
                ty += int(F_DESC * 1.4)

        y = row_top + lay['row_h'] + ROW_PAD
        if idx < len(listings) - 1:
            d.line((PAD_X, y, WIDTH - PAD_X, y), fill=RULE, width=2)
            y += 2

    out = io.BytesIO()
    img.save(out, format='PNG', optimize=True)
    return out.getvalue()


# ── Finished-card cache ───────────────────────────────────────────────────────
_png_cache: dict[str, tuple[float, bytes]] = {}
_png_lock = threading.Lock()


def listing_revision(listings: list[dict]) -> str:
    """Changes whenever a listing on the card is added, removed, edited or
    gets different photos: id + updated_at + image URLs, in order."""
    h = hashlib.sha1()
    for l in listings:
        h.update(f"{l.get('id')}|{l.get('updated_at')}|".encode())
        h.update(','.join(i.get('url') or '' for i in (l.get('images') or [])).encode())
        h.update(b';')
    return h.hexdigest()[:16]


def cache_key(username: str, lang: str, listings: list[dict]) -> str:
    return f"{username}|{'zh' if lang == 'zh' else 'en'}|{listing_revision(listings)}"


def export_card_png(listings: list[dict], username: str, lang: str, categories: dict | None = None,
                    *, now=time.monotonic) -> bytes:
    """render_card with a 60-second memory cache keyed by user + language +
    listing revision, so a double tap or Download-then-Share does not draw
    and fetch twice."""
    key = cache_key(username, lang, listings)
    t = now()
    with _png_lock:
        for k in [k for k, (exp, _) in _png_cache.items() if exp <= t]:
            del _png_cache[k]
        hit = _png_cache.get(key)
        if hit:
            return hit[1]
    png = render_card(listings, username, lang, categories)
    with _png_lock:
        _png_cache[key] = (t + PNG_TTL, png)
    return png
