"""Category display boards: every active market listing, one PNG per category.

Horizon's one-click export (GET /api/market/admin/export-collection) hands
back a ZIP with one promotion board per non-empty category. Each board is a
1080 px wide, three-column grid of the listings currently on Browse
(status='active'): cover photo, title (two lines), price. A header names the
category in the requested language; a footer carries `horizonyhj.com` and
the day. No seller name, no view counts, no listing dates: the boards go to
strangers, like the share card.

Drawing reuses the share card's helpers (export_card.py): the bundled Noto
Serif CJK subset, clean_text / wrap_text, the photo fetcher with its
thumbnail cache, the placeholder tile, the palette.

Public API:
    group_by_category(listings, categories) -> OrderedDict[slug, [listing]]
    render_boards(listings, lang, categories, *, fetch=..., date=...) -> {slug: png bytes}
    export_boards(listings, lang, categories, *, date=...) -> same, cached 60 s
    build_zip(boards) -> bytes                      entries `<slug>.png`
    cache_key(lang, listings, date) -> str
"""
from __future__ import annotations

import io
import re
import threading
import time
import zipfile
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, wait
from datetime import date as _date
from functools import partial

from PIL import Image, ImageDraw

from Backend.Service import export_card
from Backend.Service.export_card import (
    HEADER_RULE, INK, MUTED, PRICE, RULE, WHITE,
    _font, _placeholder, _rounded_paste, category_label, clean_text, listing_revision, money, wrap_text,
)

# ── Geometry ──────────────────────────────────────────────────────────────────
WIDTH = 1080
COLS = 3
PAD_X = 48
PAD_TOP = 44
PAD_BOTTOM = 40
GAP_X = 24
ROW_GAP = 36
TILE = (WIDTH - 2 * PAD_X - (COLS - 1) * GAP_X) // COLS     # 312 px cover-cropped square
TILE_RADIUS = 14
ICON = 56                                                     # category badge diameter

F_LABEL = 40
F_MARK = 22
F_TITLE = 26
F_PRICE = 30
F_FOOT = 20
TITLE_LINES = 2
TITLE_LH = int(F_TITLE * 1.3)
PRICE_LH = int(F_PRICE * 1.25)
TEXT_H = 14 + TITLE_LINES * TITLE_LH + 8 + PRICE_LH
CARD_H = TILE + TEXT_H
HEADER_H = ICON + 28 + 2 + 32
FOOTER_H = 28 + 2 + 16 + int(F_FOOT * 1.3)

SITE = 'horizonyhj.com'

# Badge colours, picked per category by a stable hash of the slug so the same
# category always gets the same colour across exports.
BADGE_COLORS = [
    (165, 50, 31), (31, 92, 136), (46, 112, 72), (142, 84, 32),
    (96, 64, 128), (28, 110, 118), (160, 72, 96), (84, 92, 48),
]

FETCH_WORKERS = 8
FETCH_DEADLINE = 8.0       # seconds the whole photo pass may take before placeholders fill in
PNG_TTL = 60               # seconds a finished export is served from memory

_pool = ThreadPoolExecutor(max_workers=FETCH_WORKERS, thread_name_prefix='export-boards')


# ── Grouping ──────────────────────────────────────────────────────────────────
def group_by_category(listings: list[dict], categories: dict | None) -> 'OrderedDict[str, list[dict]]':
    """Active listings only, bucketed by category slug. Buckets follow the
    categories table's display order; a slug the table does not know (a
    category deleted after its listings were posted) goes last, alphabetical.
    Order inside a bucket is the caller's (Browse is newest first). Empty
    buckets never appear, so every key here becomes one board."""
    categories = categories or {}
    order = {slug: (cat.get('order') or 0, i) for i, (slug, cat) in enumerate(categories.items())}
    groups: dict[str, list[dict]] = {}
    for l in listings:
        if l.get('status') != 'active':
            continue
        groups.setdefault(l.get('category') or 'other', []).append(l)

    def key(slug):
        return (0, order[slug], slug) if slug in order else (1, (0, 0), slug)
    return OrderedDict((slug, groups[slug]) for slug in sorted(groups, key=key))


def file_slug(slug) -> str:
    """ZIP-safe entry stem: lowercase ASCII, digits, `_` and `-`."""
    s = re.sub(r'[^a-z0-9_-]+', '-', str(slug or '').lower()).strip('-')
    return s or 'other'


# ── Photos ────────────────────────────────────────────────────────────────────
fetch_tile = partial(export_card.fetch_thumbnail, size=TILE)


def _fetch_all(urls: list[str], fetch, deadline: float = FETCH_DEADLINE) -> dict[str, Image.Image | None]:
    """Fetch every URL on the pool and stop waiting at `deadline`: a photo
    still in flight is drawn as a placeholder this time (its thread finishes
    and fills export_card's thumbnail cache for the next click), so twenty
    listings behind a slow bucket cannot hold the request past ~10 s."""
    urls = list(dict.fromkeys(u for u in urls if u))
    if not urls:
        return {}
    futures = {u: _pool.submit(fetch, u) for u in urls}
    wait(list(futures.values()), timeout=deadline)
    out: dict[str, Image.Image | None] = {}
    for u, f in futures.items():
        img = None
        if f.done():
            try:
                img = f.result()
            except Exception:
                img = None
        out[u] = img
    return out


def _cover_url(l: dict) -> str | None:
    return ((l.get('images') or [{}])[0] or {}).get('url')


# ── Drawing ───────────────────────────────────────────────────────────────────
def _badge_color(slug: str) -> tuple[int, int, int]:
    h = 0
    for ch in str(slug):
        h = (h * 31 + ord(ch)) & 0xFFFFFFFF
    return BADGE_COLORS[h % len(BADGE_COLORS)]


def _monogram(label: str) -> str:
    label = clean_text(label)
    return label[:1].upper() if label else '·'


def _board_height(count: int) -> int:
    rows = max(1, -(-count // COLS))
    return PAD_TOP + HEADER_H + rows * CARD_H + (rows - 1) * ROW_GAP + FOOTER_H + PAD_BOTTOM


def render_board(slug: str, listings: list[dict], lang: str, categories: dict | None,
                 thumbs: dict[str, Image.Image | None], date: str) -> bytes:
    """One category's board as PNG bytes. `thumbs` maps cover URL to a
    TILE×TILE image or None (placeholder)."""
    lang = 'zh' if lang == 'zh' else 'en'
    label = clean_text(category_label(slug, categories or {}, lang)) or file_slug(slug)
    height = _board_height(len(listings))
    img = Image.new('RGB', (WIDTH, height), WHITE)
    d = ImageDraw.Draw(img, 'RGBA')
    f_label, f_mark, f_title, f_price, f_foot = _font(F_LABEL), _font(F_MARK), _font(F_TITLE), _font(F_PRICE), _font(F_FOOT)

    # Header: category badge + label on the left, wordmark on the right.
    y = PAD_TOP
    color = _badge_color(slug)
    d.ellipse((PAD_X, y, PAD_X + ICON, y + ICON), fill=color)
    d.text((PAD_X + ICON / 2, y + ICON / 2), _monogram(label), font=_font(int(ICON * 0.5)), fill=WHITE,
           anchor='mm', stroke_width=1, stroke_fill=WHITE)
    lx = PAD_X + ICON + 18
    mark = 'Arch Bay'
    mark_w = f_mark.getlength(mark)
    label_w = WIDTH - PAD_X - mark_w - 24 - lx
    label_line = wrap_text(label, f_label, int(label_w), 1)
    d.text((lx, y + ICON / 2), label_line[0] if label_line else label, font=f_label, fill=INK, anchor='lm',
           stroke_width=1, stroke_fill=INK)
    d.text((WIDTH - PAD_X, y + ICON / 2), mark, font=f_mark, fill=MUTED, anchor='rm')
    y += ICON + 28
    d.line((PAD_X, y, WIDTH - PAD_X, y), fill=HEADER_RULE, width=2)
    y += 2 + 32

    # Grid.
    placeholder = None
    for idx, l in enumerate(listings):
        row, col = divmod(idx, COLS)
        x = PAD_X + col * (TILE + GAP_X)
        top = y + row * (CARD_H + ROW_GAP)
        url = _cover_url(l)
        tile = thumbs.get(url) if url else None
        if tile is None:
            placeholder = placeholder or _placeholder(TILE)
            tile = placeholder
        _rounded_paste(img, tile, (x, top), TILE_RADIUS)
        d.rounded_rectangle((x, top, x + TILE - 1, top + TILE - 1), TILE_RADIUS, outline=RULE, width=1)
        ty = top + TILE + 14
        for line in wrap_text(l.get('title'), f_title, TILE, TITLE_LINES):
            d.text((x, ty), line, font=f_title, fill=INK)
            ty += TITLE_LH
        py = top + TILE + 14 + TITLE_LINES * TITLE_LH + 8
        d.text((x, py), money(l.get('price') or 0), font=f_price, fill=PRICE, stroke_width=1, stroke_fill=PRICE)

    # Footer: site left, date right.
    fy = height - PAD_BOTTOM - FOOTER_H + 28
    d.line((PAD_X, fy, WIDTH - PAD_X, fy), fill=RULE, width=2)
    fy += 2 + 16
    d.text((PAD_X, fy), SITE, font=f_foot, fill=MUTED)
    d.text((WIDTH - PAD_X, fy), clean_text(date), font=f_foot, fill=MUTED, anchor='ra')

    out = io.BytesIO()
    img.save(out, format='PNG', optimize=True)
    return out.getvalue()


def render_boards(listings: list[dict], lang: str = 'en', categories: dict | None = None, *,
                  fetch=fetch_tile, date: str | None = None) -> 'OrderedDict[str, bytes]':
    """All boards for `listings`: {file slug: PNG bytes}, in category order.
    Photos for every board are fetched in one pass under one deadline.
    `fetch(url) -> Image | None` is injectable so tests never touch the
    network."""
    date = date or _date.today().isoformat()
    groups = group_by_category(listings, categories)
    urls = [_cover_url(l) for ls in groups.values() for l in ls]
    thumbs = _fetch_all([u for u in urls if u], fetch)
    boards: 'OrderedDict[str, bytes]' = OrderedDict()
    for slug, ls in groups.items():
        stem = file_slug(slug)
        n = 2
        while stem in boards:                        # two slugs that sanitise alike
            stem = f'{file_slug(slug)}-{n}'
            n += 1
        boards[stem] = render_board(slug, ls, lang, categories, thumbs, date)
    return boards


def build_zip(boards: dict[str, bytes]) -> bytes:
    """ZIP with one `<slug>.png` per board. PNG is already compressed, so
    entries are stored, not deflated."""
    out = io.BytesIO()
    with zipfile.ZipFile(out, 'w', compression=zipfile.ZIP_STORED) as z:
        for stem, png in boards.items():
            z.writestr(f'{stem}.png', png)
    return out.getvalue()


# ── Finished-export cache ─────────────────────────────────────────────────────
_cache: dict[str, tuple[float, 'OrderedDict[str, bytes]']] = {}
_cache_lock = threading.Lock()


def cache_key(lang: str, listings: list[dict], date: str = '') -> str:
    """Language + day + listing revision (ids, updated_at, photo URLs, in
    order; see export_card.listing_revision): any listing added, removed,
    edited or re-photographed gives a new key."""
    return f"{'zh' if lang == 'zh' else 'en'}|{date}|{listing_revision(listings)}"


def export_boards(listings: list[dict], lang: str, categories: dict | None = None, *,
                  date: str | None = None, now=time.monotonic) -> 'OrderedDict[str, bytes]':
    """render_boards behind a 60-second memory cache, so a double click does
    not fetch twenty photos and draw every board twice."""
    date = date or _date.today().isoformat()
    key = cache_key(lang, listings, date)
    t = now()
    with _cache_lock:
        for k in [k for k, (exp, _) in _cache.items() if exp <= t]:
            del _cache[k]
        hit = _cache.get(key)
        if hit:
            return hit[1]
    boards = render_boards(listings, lang, categories, date=date)
    with _cache_lock:
        _cache[key] = (t + PNG_TTL, boards)
    return boards
