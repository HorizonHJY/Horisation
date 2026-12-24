"""Server-side PDF of a seller's active listings: a cover and one page per item.

GET /api/market/export-listings.pdf hands back a US Letter document:

- a deep-green cover with the seller's display name, a link to their public
  page, the contact details they ticked (none by default), how many items
  there are per category, and a panel of thumbnails that jump to each item;
- one page per listing: up to three photos, the whole title, price,
  struck-through original price, "negotiable", category / condition /
  delivery, the whole description (it runs on to a second page rather than
  being cut or shrunk) and one button that opens the listing on the site.

Text is real text (embedded subsets of Noto Serif CJK SC and Playfair
Display), so it can be selected and searched. No web address is printed
anywhere: links are words you can click.

A browser-side PDF (html2canvas + jspdf) was removed on 2026-12-07 because
it froze phones. Nothing here runs in the browser.

The file goes to strangers. It carries the seller's display name, their
public profile link and the listing fields above. The listing's free-text
contact, view counts and "reserved for" never go in; phone, WeChat and
address go on the cover only when the seller ticks them for this export.

Reused from the share card (export_card.py) and the boards
(export_collection.py), not copied: the photo downloader with its retry and
tolerant decode, text cleaning, the category / condition wording, money(),
listing_revision() and the deadline-bounded fetch pass.

The service runs on eventlet. Photo downloads are green I/O on the boards'
thread pool under one deadline; the CPU work (JPEG recompression, building
the file) goes through eventlet.tpool when the process is monkey-patched, so
one export cannot stall every other request.

Public API:
    pdf_plan(listings, username, lang, categories, date, display_name='', contacts=None)
        -> every string the file shows
    plan_strings(plan) -> flat list of those strings
    plan_items(plan) -> the listings, in page order
    render_pdf(listings, username, lang, categories, *, display_name='', contacts=None,
               fetch=None, date=...) -> result dict
    export_pdf(...same..., ids=None) -> result dict, cached 60 s
    cache_key(username, lang, listings, date, ids, display_name, contacts) -> str
    default_filename(display_name, username, date, lang) / safe_filename(name, default)
The result dict is {'pdf': bytes, 'pages': int, 'count': int, 'complete': bool,
'missing': int}; `missing` is the number of photos that could not be loaded.
"""
from __future__ import annotations

import hashlib
import io
import json
import logging
import threading
import time
from collections import OrderedDict
from contextlib import contextmanager
from datetime import date as _date
from functools import lru_cache, partial

from urllib.parse import quote

from fpdf import FPDF
from PIL import Image, ImageFilter, ImageFont, ImageOps

from Backend.Service import export_card, export_collection
from Backend.Service.export_card import (
    FONT_PATH, category_label, clean_text, condition_label, listing_revision, money,
)

# build_pdf runs in an OS thread under eventlet; keep fpdf2's missing-glyph
# chatter out of the shared logging handlers.
logging.getLogger('fpdf').setLevel(logging.ERROR)
logging.getLogger('fontTools').setLevel(logging.ERROR)

# Links always point at the production site, never at the request's Host
# header: the file is opened long after, somewhere else.
SITE = export_collection.SITE
ORIGIN = f'https://{SITE}'

# ── Page geometry, in points (US Letter, portrait) ────────────────────────────
PAGE_W, PAGE_H = 612, 792
MARGIN_X = 40
CONTENT_W = PAGE_W - 2 * MARGIN_X          # 532
HEAD_Y = 32                                # top of the running header (mark, date)
CONTENT_TOP = 66
BUTTON_Y, BUTTON_H, BUTTON_W = 712, 38, 172
BODY_BOTTOM = 694                          # nothing but the button and the page number below this
BODY_H = BODY_BOTTOM - CONTENT_TOP

# ── Palette ───────────────────────────────────────────────────────────────────
GREEN_CENTER = (58, 93, 78)                # cover, middle
GREEN_EDGE = (29, 50, 42)                  # cover, corners
GREEN = (38, 68, 56)                       # button
CREAM = (248, 245, 237)                    # item pages and the cover panel
BOX = (239, 234, 223)                      # description box
INK = (31, 35, 32)
MUTED = (118, 116, 108)
RULE = (216, 210, 197)
PRICE = (160, 52, 32)
SAGE = (224, 233, 225)                     # no-photo panel
SAGE_LINE = (190, 207, 195)
SAGE_INK = (112, 142, 126)
WHITE = (255, 255, 255)

# ── Type ──────────────────────────────────────────────────────────────────────
F_NAME_MAX, F_NAME_MIN = 66, 34            # the seller's name on the cover
F_SUB = 30
F_TITLE, LH_TITLE = 27, 34
F_PRICE = 28
F_ORIG = 14
F_LABEL, LH_LABEL = 10.5, 14
F_VALUE, LH_VALUE = 13.5, 19
F_BODY, LH_BODY = 13, 20.5                 # description text is never smaller than this
F_SMALL = 10

PHOTO_GAP = 11
PHOTO_RADIUS = 9
SINGLE_MAX_H = 390                         # one photo: the full row, at most this tall
PHOTO_MIN_H = 220                          # how far a frame gives way so an item stays on one page
PLACEHOLDER_H = 300
MAX_PHOTOS = 3
MAX_CROPPED = 1 / 3                        # crop more than this and the photo is shown whole instead
PRICE_H = 38
DESC_PAD = 16
DESC_HEAD = DESC_PAD + 15 + 7              # padding, the "Description" label, a gap
SPLIT_MIN_LINES = 2                        # a split description leaves at least this many lines on each side

DESC_MAX_LINES = 400   # and this many wrapped lines (about fifteen pages)
DESC_MAX = 6000    # characters of one description that go in the file (a guard against a pasted book, not a layout limit)
MAX_PIXELS = 40_000_000   # a photo larger than this is not decoded (decompression bombs)

# ── Photos ────────────────────────────────────────────────────────────────────
PHOTO_EDGE = 1200          # long edge of a photo shown alone, px
SMALL_EDGE = 720           # two or three side by side
PHOTO_QUALITY = 80
MIN_EDGE, MIN_SMALL_EDGE = 480, 320
EST_BYTES, EST_SMALL_BYTES = 220_000, 85_000   # a typical 1200 / 720 px JPEG at q80
PHOTO_BUDGET = 8_000_000   # what the photos may add up to, by estimate
MAX_BYTES = 10 * 1024 * 1024
FETCH_DEADLINE = 10.0      # seconds for the whole photo pass; late ones are left out and counted
PHOTO_CACHE_BYTES = 48 * 1024 * 1024

PDF_TTL = 60
PDF_CACHE_BYTES = 64 * 1024 * 1024

# ── Cover panel ───────────────────────────────────────────────────────────────
PANEL_X, PANEL_BOTTOM, PANEL_RADIUS, PANEL_PAD = 26, 26, 16, 18
TILE_GAP = 10
TILES_FEW, TILES_MANY, TILE_ROWS = 4, 5, 3     # up to 8 items: 4 a row; more: 5 a row, 3 rows
TILE_MAX = TILES_MANY * TILE_ROWS              # 15 thumbnails, then "and N more"

LABELS = {
    'en': {
        'exported': 'Exported', 'subtitle': 'FOR SALE', 'profile': 'See my profile',
        'unit_one': 'item for sale', 'unit_other': 'items for sale',
        'more': 'and {n} more on the following pages', 'more_cats': '+{n} more',
        'negotiable': 'Negotiable', 'category': 'Category', 'condition': 'Condition', 'delivery': 'Delivery',
        'description': 'Description', 'details': 'View details', 'continued': '{title} (continued)',
        'no_photo': 'No photo', 'photo_failed': 'Photo could not be loaded',
        'address': 'Address', 'phone': 'Phone', 'wechat': 'WeChat',
        'cut': 'The description is longer than this file shows; the rest is on the listing page.',
        'pickup_only': 'Pickup only', 'pickup': 'Pickup', 'delivery_only': 'Delivery only',
        'free': 'Free delivery', 'fee': 'Delivery fee {fee}', 'file': 'listings',
    },
    'zh': {
        'exported': '导出日期', 'subtitle': '闲置', 'profile': '点这里看我的个人主页',
        'unit_one': '件闲置', 'unit_other': '件闲置',
        'more': '还有 {n} 件，见后页', 'more_cats': '另 {n} 类',
        'negotiable': '可议价', 'category': '分类', 'condition': '成色', 'delivery': '配送',
        'description': '物品描述', 'details': '详情查询', 'continued': '{title}（续）',
        'no_photo': '暂无照片', 'photo_failed': '照片未能加载',
        'address': '地址', 'phone': '电话', 'wechat': '微信',
        'cut': '描述较长，这里没有放完，其余内容见商品页。',
        'pickup_only': '仅自提', 'pickup': '自提', 'delivery_only': '仅配送',
        'free': '免费配送', 'fee': '配送费 {fee}', 'file': '二手listing',
    },
}
CONTACT_KEYS = ('address', 'phone', 'wechat')          # the order they are printed in
CONTACT_ICONS = {'address': 'location-dot', 'phone': 'phone', 'wechat': 'comment'}


def _offload(fn, *args):
    """Run CPU work off the event loop: in a real OS thread (eventlet.tpool)
    when the process is monkey-patched, inline otherwise (local dev, tests)."""
    try:
        from eventlet import patcher
        if patcher.is_monkey_patched('thread'):
            from eventlet import tpool
            return tpool.execute(fn, *args)
    except ImportError:
        pass
    return fn(*args)


def photo_spec(n_first: int, n_rest: int) -> tuple[int, int, int]:
    """(first-photo edge, other-photo edge, JPEG quality) for this many
    photos (`n_first` shown alone, `n_rest` side by side). 1200 px / q80 until the estimate passes the budget, then both
    edges shrink together so a hundred listings still land under 10 MB."""
    est = n_first * EST_BYTES + n_rest * EST_SMALL_BYTES
    if est <= PHOTO_BUDGET:
        return PHOTO_EDGE, SMALL_EDGE, PHOTO_QUALITY
    s = (PHOTO_BUDGET / est) ** 0.5
    return max(MIN_EDGE, int(PHOTO_EDGE * s)), max(MIN_SMALL_EDGE, int(SMALL_EDGE * s)), PHOTO_QUALITY


def compress_photo(raw: bytes, edge: int, quality: int = PHOTO_QUALITY) -> tuple[bytes, int, int]:
    """One photo → (JPEG bytes, width, height): upright per EXIF, long edge at
    most `edge`, aspect kept, transparency flattened onto white. A JPEG with
    its last bytes missing is still drawn (export_card.decode_photo)."""
    return export_card.decode_photo(raw, lambda src: _compress(src, edge, quality))


def _compress(src: Image.Image, edge: int, quality: int) -> tuple[bytes, int, int]:
    # Reduced decode for big JPEGs: the smallest scale that still covers
    # `edge`. A 12 MP phone photo decodes at half size (3 MP) for a
    # 1200 px result; asking for 2x the edge, as this did before, decoded
    # all 12 MP and cost four times the CPU on every cold export.
    src.draft('RGB', (edge, edge))
    # After draft: a 50 MP phone JPEG decodes at 1/8 scale and passes; a
    # huge PNG (no draft mode) is refused before any pixel is read.
    if src.width * src.height > MAX_PIXELS:
        raise ValueError('photo too large to decode')
    img = ImageOps.exif_transpose(src)
    if img.mode in ('RGBA', 'LA', 'P'):
        rgba = img.convert('RGBA')
        flat = Image.new('RGB', rgba.size, (255, 255, 255))
        flat.paste(rgba, mask=rgba.getchannel('A'))
        img = flat
    else:
        img = img.convert('RGB')
    img.thumbnail((edge, edge), Image.Resampling.LANCZOS)
    out = io.BytesIO()
    img.info.clear()                 # no COM comment, EXIF, XMP or ICC rides into the file
    img.save(out, format='JPEG', quality=quality, optimize=True, comment=b'')
    return out.getvalue(), img.width, img.height


_photo_cache: 'OrderedDict[tuple, tuple[bytes, int, int]]' = OrderedDict()
_photo_cache_bytes = 0
_photo_lock = threading.Lock()


def fetch_photo(url: str, edge: int = PHOTO_EDGE, quality: int = PHOTO_QUALITY, *,
                deadline_at: float | None = None):
    """(JPEG bytes, width, height) for `url`, or None when the download or the
    decode fails (the reason is kept for the log by export_card.note_failure;
    the caller draws another photo of the listing). The download is retried
    once after a timeout, 429 or 5xx, inside `deadline_at`. One photo at a time: the
    original is dropped as soon as the small JPEG exists. Successes are
    cached by URL + size; R2 object names are unique per upload."""
    global _photo_cache_bytes
    key = (url, edge, quality)
    with _photo_lock:
        hit = _photo_cache.get(key)
        if hit is not None:
            _photo_cache.move_to_end(key)
            return hit
    started = time.monotonic()
    try:
        raw = export_card.fetch_bytes(url, deadline_at=deadline_at)
        photo = _offload(compress_photo, raw, edge, quality)
    except Exception as exc:
        export_card.note_failure(url, exc, time.monotonic() - started)
        return None
    with _photo_lock:
        if key not in _photo_cache:
            _photo_cache[key] = photo
            _photo_cache_bytes += len(photo[0])
        while _photo_cache_bytes > PHOTO_CACHE_BYTES and _photo_cache:
            _, old = _photo_cache.popitem(last=False)
            _photo_cache_bytes -= len(old[0])
    return photo


# ── Fonts and text ────────────────────────────────────────────────────────────
# Four embedded faces (see Backend/assets/fonts/README.md, all SIL OFL 1.1):
#   latin  Playfair Display SemiBold   numbers and Latin in titles and prices
#   cjk    Noto Serif CJK SC SemiBold  Chinese in titles
#   body   Noto Serif CJK SC Regular   running text (the share card's face, TrueType outlines)
#   icon   Font Awesome 6 Free Solid   arrows, category icons
# A string is drawn through a chain of faces: each character takes the first
# face that has a glyph for it, and a character none of them has is left out,
# so nothing in the file can come out as an empty box.
FONT_DIR = FONT_PATH.parent
FACES = {
    'latin': FONT_DIR / 'PlayfairDisplay-SemiBold.subset.ttf',
    'cjk': FONT_DIR / 'NotoSerifCJKsc-SemiBold.subset.ttf',
    'body': FONT_DIR / 'NotoSerifCJKsc-Regular.subset.ttf',
    'icon': FONT_DIR / 'FontAwesome6Free-Solid.subset.ttf',
}
TITLE = ('latin', 'cjk', 'body')
BODY = ('body', 'cjk')
ICON = ('icon',)

_MEASURE = 4       # Pillow measures at 4× the point size; widths scale linearly
_NO_LINE_START = '，。、；：！？）》」』】,.;:!?)'


@lru_cache(maxsize=None)
def _coverage(face: str) -> frozenset:
    from fontTools.ttLib import TTFont
    font = TTFont(str(FACES[face]), lazy=True)
    try:
        return frozenset(font.getBestCmap())
    finally:
        font.close()


@lru_cache(maxsize=None)
def _icon_map() -> dict:
    raw = json.loads((FONT_DIR / 'fa-solid-map.json').read_text(encoding='utf-8'))
    return {name: chr(int(cp, 16)) for name, cp in raw.items()}


def icon_char(name) -> str:
    """The glyph for a Font Awesome name ('fa-couch', 'couch'); a tag when the
    name is unknown or belongs to another Font Awesome style."""
    icons = _icon_map()
    name = str(name or '').strip().lower()
    for part in reversed(name.split()):                 # "fas fa-couch" -> "fa-couch"
        key = part[3:] if part.startswith('fa-') else part
        if key in icons:
            return icons[key]
    return icons['tag']


@lru_cache(maxsize=65536)
def _face(ch: str, chain: tuple) -> str | None:
    cp = ord(ch)
    for face in chain:
        if cp in _coverage(face):
            return face
    return None


def printable(text, chain: tuple = BODY) -> str:
    """One clean line (export_card.clean_text) with every character the
    chain has no glyph for removed."""
    return ''.join(ch for ch in clean_text(text) if _face(ch, chain)).strip()


# No lock around this cache: it is read both on the event loop (the plan) and
# in tpool's OS threads (the build), and a lock shared across those two can
# leave a waiter asleep for good under eventlet. Two threads loading the same
# face at once only costs one spare load.
_pil_fonts: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}
_width_cache: dict[tuple[str, int, str], float] = {}


def _char_w(face: str, ch: str, px: int) -> float:
    key = (face, px, ch)
    w = _width_cache.get(key)
    if w is None:
        font = _pil_fonts.get((face, px))
        if font is None:
            font = _pil_fonts[(face, px)] = ImageFont.truetype(str(FACES[face]), px)
        if len(_width_cache) > 80_000:
            _width_cache.clear()
        w = _width_cache[key] = font.getlength(ch)
    return w


def text_width(text: str, size: float, chain: tuple = BODY) -> float:
    """Width in points of an already printable string."""
    px = int(size * _MEASURE)
    return sum(_char_w(_face(c, chain) or chain[0], c, px) for c in text) / px * size


def split_runs(text: str, chain: tuple) -> list[tuple[str, str]]:
    """[(face, run), …] for a printable string."""
    runs: list[tuple[str, str]] = []
    for ch in text:
        face = _face(ch, chain)
        if face is None:
            continue
        if runs and runs[-1][0] == face:
            runs[-1] = (face, runs[-1][1] + ch)
        else:
            runs.append((face, ch))
    return runs


def _tokens(text: str):
    """Latin words stay whole, every other character (CJK, punctuation,
    space) is its own token."""
    word = ''
    for ch in text:
        if ch.isascii() and (ch.isalnum() or ch in "'-_@#$%&/+=~"):
            word += ch
            continue
        if word:
            yield word
            word = ''
        yield ch
    if word:
        yield word


def _wrap(text, size: float, width: float, chain: tuple = BODY) -> list[str]:
    """Wrap one paragraph at a PDF point size, no line limit. Linear in the
    length of the text: widths are summed per character from a cache, never
    re-measured per line, because this runs on the event loop and a member can
    paste a description of any length. A line may not open with closing
    punctuation: one mark hangs at the end of the line above instead; a run of
    them wraps like any other text. A word wider than the column is cut by
    character."""
    text = printable(text, chain)
    if not text:
        return []
    px = int(size * _MEASURE)
    limit = (width - 2) * _MEASURE
    lines: list[str] = []
    cur, cur_w = '', 0.0

    def flush():
        nonlocal cur, cur_w
        lines.append(cur.rstrip())
        cur, cur_w = '', 0.0

    def cw(c):
        return _char_w(_face(c, chain), c, px)

    for tok in _tokens(text):
        if tok == ' ' and not cur:
            continue                        # no line opens with a space
        tok_w = sum(cw(c) for c in tok)
        if cur_w + tok_w <= limit or (tok == ' ' and cur):
            cur += tok
            cur_w += tok_w
            continue
        if len(tok) == 1 and tok in _NO_LINE_START and cur:
            cur += tok                      # hang one mark, then break
            flush()
            continue
        if cur:
            flush()
        if tok == ' ':
            continue
        if tok_w <= limit:
            cur, cur_w = tok, tok_w
            continue
        for c in tok:                       # one word wider than the column
            w = cw(c)
            if cur and cur_w + w > limit:
                flush()
            cur += c
            cur_w += w
    if cur.strip():
        flush()
    return [l for l in lines if l]


def wrap_paragraphs(text, size: float, width: float, chain: tuple = BODY) -> list[str]:
    """The whole text, wrapped, with the author's line breaks kept. A run of
    blank lines becomes one; leading and trailing blanks go."""
    lines: list[str] = []
    for para in str(text or '').replace('\r\n', '\n').replace('\r', '\n').split('\n'):
        wrapped = _wrap(para, size, width, chain)
        if wrapped:
            lines.extend(wrapped)
        elif lines and lines[-1] != '':
            lines.append('')
    while lines and lines[-1] == '':
        lines.pop()
    return lines


def fit_line(text, size: float, width: float, chain: tuple = BODY) -> str:
    """One line no wider than `width`; a longer text ends in an ellipsis."""
    text = printable(text, chain)
    if text_width(text, size, chain) <= width:
        return text
    room = width - text_width('…', size, chain)
    out, used = '', 0.0
    for ch in text:
        w = text_width(ch, size, chain)
        if used + w > room:
            break
        out += ch
        used += w
    return out.rstrip() + '…'


def listing_url(listing_id) -> str:
    return f'{ORIGIN}/market/l/{listing_id}'


def seller_name(display_name, username) -> str:
    """What the cover calls the seller: the display name, the username when
    that is empty (or made only of characters no bundled face can draw)."""
    import unicodedata
    shown = printable(display_name, TITLE)
    # Dropping an emoji from a name is fine; dropping a letter prints a
    # different name (朱镕基 would read 朱基), so then the username stands in.
    lost = any(unicodedata.category(ch).startswith('L') and not _face(ch, TITLE) for ch in str(display_name or ''))
    if shown and not lost:
        return shown
    return printable(username, TITLE) or shown or 'Arch Bay'


def pdf_delivery_text(l: dict, lang: str) -> str:
    """How the item changes hands, in the PDF's own words (the share card
    keeps export_card.delivery_text):
        pickup only                  -> Pickup only
        pickup, delivery for a fee   -> Pickup / Delivery fee $3.00
        pickup, free delivery        -> Pickup / Free delivery
        delivery only, for a fee     -> Delivery only / Delivery fee $3.00
        delivery only, free          -> Delivery only / Free delivery"""
    lab = LABELS['zh' if lang == 'zh' else 'en']
    dt = l.get('delivery_type')
    pickup = l.get('pickup_available')
    if pickup is None:
        pickup = dt in ('pickup', 'both')
    delivery = l.get('delivery_available')
    if delivery is None:
        delivery = dt in ('delivery', 'both')
    if not delivery:
        return lab['pickup_only']
    fee = l.get('delivery_fee')
    cost = lab['fee'].format(fee=money(fee)) if fee and float(fee) > 0 else lab['free']
    return f"{lab['pickup'] if pickup else lab['delivery_only']} / {cost}"


# ── File name ─────────────────────────────────────────────────────────────────
_FORBIDDEN = '/\\:*?"<>|'
FILENAME_MAX = 120
FILENAME_MAX_BYTES = 200
FILENAME_WHO_MAX = 40          # of the display name in the default name, so the date and suffix always fit


def _clean_stem(name) -> str:
    import unicodedata
    s = ''.join(' ' if ch in '\r\n\t' else ch for ch in str(name or '')
                if ch not in _FORBIDDEN and (ch in '\r\n\t' or not unicodedata.category(ch).startswith('C')))
    s = ' '.join(s.split())
    if s.lower().endswith('.pdf'):
        s = s[:-4]
    s = s.strip(' .')
    s = s[:FILENAME_MAX]
    while len(s.encode('utf-8')) > FILENAME_MAX_BYTES:      # file systems count bytes (255), not characters
        s = s[:-1]
    return s.rstrip(' .')


def default_filename(display_name, username, date: str, lang: str = 'zh') -> str:
    """<display name>_<date>_二手listing.pdf; the username when the display
    name is empty."""
    who = (_clean_stem(display_name) or _clean_stem(username) or 'arch-bay')[:FILENAME_WHO_MAX].rstrip(' .')
    return f"{who}_{date}_{LABELS['zh' if lang == 'zh' else 'en']['file']}.pdf"


def safe_filename(name, default: str) -> str:
    """The name the seller typed, minus / \\ : * ? " < > | and control
    characters, always ending in .pdf; `default` when nothing is left."""
    stem = _clean_stem(name)
    return f'{stem}.pdf' if stem else default


# ── Plan: every string the file shows, wrapped, before anything is drawn ──────
def _photo_urls(l: dict) -> list[str]:
    images = sorted(l.get('images') or [], key=lambda i: i.get('order') or 0)
    return [i['url'] for i in images if i.get('url')]


def _description_lines(text, lab: dict) -> list[str]:
    """The description, wrapped to the box. It is never cut to fit a page.
    DESC_MAX only stops a pasted book from becoming a hundred pages (and a
    stalled worker); past it the text says where the rest is."""
    text = str(text or '')
    width = CONTENT_W - 2 * DESC_PAD
    cut = len(text) > DESC_MAX
    lines = wrap_paragraphs(text[:DESC_MAX].rstrip() + '…' if cut else text, F_BODY, width)
    if len(lines) > DESC_MAX_LINES:             # thousands of one-character lines
        lines, cut = lines[:DESC_MAX_LINES], True
    return lines + ['', *_wrap(lab['cut'], F_BODY, width)] if cut else lines


def _continued_line(title: str, lab: dict) -> str:
    """"<title> (continued)" on one line; a long title is cut, the suffix never."""
    suffix = lab['continued'].format(title='')
    room = CONTENT_W - text_width(printable(suffix, TITLE), 11, TITLE)
    return lab['continued'].format(title=fit_line(title, 11, room, TITLE))


def _yield_loop():
    """Let other requests run between listings when the worker is green."""
    try:
        from eventlet import patcher, sleep
        if patcher.is_monkey_patched('thread'):
            sleep(0)
    except Exception:
        pass


def _meta_cells(pairs: list[tuple[str, str]]) -> tuple[list[dict], float]:
    """Category | condition | delivery: one row, the last cell the widest
    because delivery says the most. Returns (cells, row height)."""
    shares = {1: [1.0], 2: [0.4, 0.6], 3: [0.27, 0.27, 0.46]}[len(pairs)]
    cells, x = [], 0.0
    for i, ((label, value), share) in enumerate(zip(pairs, shares)):
        w = CONTENT_W * share
        inner = w - (18 if i else 0) - 14
        cells.append({'label': label, 'lines': _wrap(value, F_VALUE, inner, TITLE) or [''], 'x': x, 'w': w})
        x += w
    return cells, LH_LABEL + 3 + max(len(c['lines']) for c in cells) * LH_VALUE


def _item_plan(l: dict, lang: str, categories: dict) -> dict:
    _yield_loop()
    lab = LABELS[lang]
    price = float(l.get('price') or 0)
    orig = l.get('original_price')
    slug = l.get('category')
    cat = printable(category_label(slug, categories, lang), TITLE)
    pairs = [(lab['category'], cat)] if cat else []
    cond = condition_label(l.get('condition'), lang)
    if cond:
        pairs.append((lab['condition'], cond))
    pairs.append((lab['delivery'], pdf_delivery_text(l, lang)))
    meta, meta_h = _meta_cells(pairs)
    title = printable(l.get('title'), TITLE)
    urls = _photo_urls(l)
    return {
        'id': l.get('id'),
        'title': title,
        'title_lines': _wrap(title, F_TITLE, CONTENT_W, TITLE) or [''],
        'price': money(price),
        'original': money(orig) if orig and float(orig) > price else None,
        'negotiable': lab['negotiable'] if l.get('negotiable') else None,
        'meta': meta,
        'meta_h': meta_h,
        'desc_label': lab['description'],
        'desc_lines': _description_lines(l.get('description'), lab),
        # Shown at the top of a page the description runs over to.
        'cont_line': _continued_line(title, lab),
        'button': lab['details'],
        'url': listing_url(l.get('id')),
        'photos': urls[:MAX_PHOTOS],
        # "No photo" is only for a listing that has none; one whose photos
        # would not load says so instead.
        'empty_text': lab['photo_failed'] if urls else lab['no_photo'],
        'icon': (categories.get(slug) or {}).get('icon') or 'tag',
        'category': cat,
        'slug': slug or 'other',
    }


def _fit_name(name: str) -> tuple[int, list[str]]:
    """The largest size from 66 pt down at which the name fits on one line;
    a very long one wraps to two lines at the smallest size."""
    width = PAGE_W - 2 * 56
    for size in range(F_NAME_MAX, F_NAME_MIN - 1, -2):
        if text_width(name, size, TITLE) <= width:
            return size, [name]
    lines = _wrap(name, F_NAME_MIN, width, TITLE)
    if len(lines) > 2:
        lines = [lines[0], fit_line(''.join(lines[1:]), F_NAME_MIN, width, TITLE)]
    return F_NAME_MIN, lines


def _category_counts(items: list[dict], total_w: float, lab: dict) -> tuple[list[dict], str | None]:
    """Count per category, most first, as many as fit on two lines beside the
    total; the rest are summed up as "+N more"."""
    counts: 'OrderedDict[str, list]' = OrderedDict()
    for it in items:
        counts.setdefault(it['slug'], [it['category'] or it['slug'], 0])[1] += 1
    ordered = sorted(counts.values(), key=lambda c: -c[1])
    room = PAGE_W - 2 * (PANEL_X + 8) - total_w - 37
    shown, x, line = [], 0.0, 1
    for label, n in ordered:
        w = text_width(str(n), 17, TITLE) + 5 + text_width(label, 12.5, BODY) + 20
        if x and x + w - 20 > room:
            line, x = line + 1, 0.0
            if line > 2:
                break
        shown.append({'n': str(n), 'label': printable(label, BODY), 'line': line, 'x': x})
        x += w
    left = len(ordered) - len(shown)
    return shown, (lab['more_cats'].format(n=left) if left else None)


def tile_columns(n: int) -> int:
    return TILES_MANY if n > 2 * TILES_FEW else TILES_FEW


def _cover_plan(items: list[dict], username: str, display_name: str, contacts: dict | None,
                lang: str, date: str) -> dict:
    lab = LABELS[lang]
    name = seller_name(display_name, username)
    size, lines = _fit_name(name)
    n = len(items)
    total = str(n)
    unit = lab['unit_one' if n == 1 else 'unit_other']
    total_w = text_width(total, 44, TITLE) + 8 + text_width(unit, 14, BODY)
    cats, more_cats = _category_counts(items, total_w, lab)
    cols = tile_columns(n)
    tile_w = (PAGE_W - 2 * PANEL_X - 2 * PANEL_PAD - (cols - 1) * TILE_GAP) / cols
    shown = items[:TILE_MAX]
    contact_rows = []
    for key in CONTACT_KEYS:
        value = (contacts or {}).get(key)
        if value and printable(value):
            label = lab[key]
            width = 430 - text_width(label, 11.5, BODY) - 30
            contact_lines = _wrap(value, 11.5, width)
            if len(contact_lines) > 2:          # two lines at most; a longer one ends in an ellipsis, visibly cut
                contact_lines = [contact_lines[0], fit_line(' '.join(contact_lines[1:]), 11.5, width)]
            contact_rows.append({'key': key, 'label': label, 'lines': contact_lines})
    return {
        'name': name, 'name_size': size, 'name_lines': lines,
        'subtitle': lab['subtitle'],
        'profile': lab['profile'],
        'profile_url': f"{ORIGIN}/u/{quote(str(username), safe='')}" if username else ORIGIN,
        'contacts': contact_rows,
        'date_label': lab['exported'], 'date': printable(date, TITLE),
        'total': total, 'unit': unit, 'total_w': total_w,
        'categories': cats, 'more_cats': more_cats,
        'tiles': [{'id': it['id'], 'title': fit_line(it['title'], 9.5, tile_w - 2), 'icon': it['icon']} for it in shown],
        'more': lab['more'].format(n=n - len(shown)) if n > len(shown) else None,
    }


def pdf_plan(listings: list[dict], username: str, lang: str, categories: dict | None, date: str,
             display_name: str = '', contacts: dict | None = None) -> dict:
    """Every string the file will show, wrapped, before anything is drawn.
    The builder draws exactly this, so a test can assert what is in the file
    (whole title, whole description, the ticked contact details) and what is
    not (anything else) without parsing a PDF. `contacts` holds only what the
    seller ticked for this export: {'address': …, 'phone': …, 'wechat': …}."""
    lang = 'zh' if lang == 'zh' else 'en'
    categories = categories or {}
    items = [_item_plan(l, lang, categories) for l in listings]
    return {
        'lang': lang,
        'date': printable(date, TITLE),
        'count': len(items),
        'cover': _cover_plan(items, username, display_name, contacts, lang, date),
        'items': items,
    }


def plan_items(plan: dict) -> list[dict]:
    """Every listing in the plan, in page order."""
    return plan['items']


def plan_strings(plan: dict) -> list[str]:
    """Flat list of every text the plan draws (page numbers aside)."""
    c = plan['cover']
    out = [*c['name_lines'], c['subtitle'], c['profile'], c['date_label'], c['date'], c['total'], c['unit']]
    for row in c['contacts']:
        out.extend([row['label'], *row['lines']])
    for cat in c['categories']:
        out.extend([cat['n'], cat['label']])
    out.extend(x for x in (c['more_cats'], c['more']) if x)
    out.extend(t['title'] for t in c['tiles'])
    for it in plan['items']:
        out.extend(it['title_lines'])
        out.append(it['price'])
        out.extend(x for x in (it['original'], it['negotiable']) if x)
        for cell in it['meta']:
            out.extend([cell['label'], *cell['lines']])
        out.extend([it['desc_label'], *it['desc_lines'], it['cont_line'], it['button'], it['empty_text']])
    return out


# ── Drawing ───────────────────────────────────────────────────────────────────
# The site's arch mark (frontend/src/components/Sidebar.jsx ArchMark, viewBox
# 160 × 130): the outer band, the small inner arch, and the outer curve alone
# for the hairlines behind the name.
_ARCH_BAND = [('m', 14, 118), ('c', 14, 118, 14, 34, 80, 16), ('c', 146, 34, 146, 118, 146, 118), ('l', 128, 118),
              ('c', 128, 118, 128, 50, 80, 34), ('c', 32, 50, 32, 118, 32, 118), ('h',)]
_ARCH_DOOR = [('m', 48, 118), ('c', 48, 92, 112, 92, 112, 118), ('h',)]
_ARCH_LINE = [('m', 14, 118), ('c', 14, 118, 14, 34, 80, 16), ('c', 146, 34, 146, 118, 146, 118)]
ARCH_W, ARCH_TOP, ARCH_FOOT = 160, 16, 118


@lru_cache(maxsize=1)
def _cover_background() -> bytes:
    """The cover's green: lighter in the middle, darker toward the corners,
    a soft light at the top centre and a fine grain so it is not one flat
    colour. Drawn once per process (fixed seed) and reused by every export."""
    import numpy as np
    w, h = 918, 1188                                    # 1.5 px per point
    y, x = np.mgrid[0:h, 0:w].astype('float32')
    u, v = x / (w - 1) - 0.5, y / (h - 1) - 0.46
    d = np.clip(np.sqrt((u / 0.62) ** 2 + (v / 0.72) ** 2), 0, 1) ** 1.25
    glow = np.exp(-((u / 0.34) ** 2 + ((y / (h - 1)) / 0.26) ** 2)) * 0.13
    grain = np.random.default_rng(20261224).normal(0.0, 1.9, (h, w)).astype('float32')
    out = np.empty((h, w, 3), 'float32')
    for i in range(3):
        base = GREEN_CENTER[i] * (1 - d) + GREEN_EDGE[i] * d
        out[..., i] = base + (255 - base) * glow + grain
    buf = io.BytesIO()
    Image.fromarray(np.clip(out, 0, 255).astype('uint8'), 'RGB').save(buf, 'JPEG', quality=86, optimize=True)
    return buf.getvalue()


def blur_fill(jpeg: bytes) -> bytes:
    """A small, heavily blurred copy of a photo: what fills the frame around
    a photo that is shown whole (the site's FramedPhoto does the same)."""
    with Image.open(io.BytesIO(jpeg)) as src:
        src.draft('RGB', (240, 240))
        img = src.convert('RGB')
        img.thumbnail((180, 180), Image.Resampling.BILINEAR)
        img = img.filter(ImageFilter.GaussianBlur(9))
        img = Image.blend(img, Image.new('RGB', img.size, (40, 44, 42)), 0.18)
        out = io.BytesIO()
        img.save(out, 'JPEG', quality=72)
        return out.getvalue()


def frame_mode(pw: float, ph: float, fw: float, fh: float) -> str:
    """'cover' when filling the frame hides at most a third of the photo,
    'contain' (whole photo over its blurred copy) when it would hide more."""
    pa, fa = pw / ph, fw / fh
    visible = min(pa / fa, fa / pa)
    return 'contain' if 1 - visible > MAX_CROPPED + 1e-6 else 'cover'


class _Doc(FPDF):
    def __init__(self, plan: dict):
        super().__init__(orientation='portrait', unit='pt', format='letter')
        self.plan = plan
        self.set_auto_page_break(False)
        self.set_margins(0, 0, 0)
        for face, path in FACES.items():
            self.add_font(face, fname=str(path))
            # fpdf2 subsets each face when the file is written; fontTools
            # would then walk every kept glyph to recompute the font's
            # bounding box. The full face's box is still a valid box for its
            # subset, so that pass is skipped.
            self.fonts[face].ttfont.recalcBBoxes = False
        self.set_title(f"{plan['cover']['name']} · Arch Bay")
        self.set_creator('Arch Bay')
        self._blurs: dict[int, bytes] = {}

    # ── text: (x, top of the line box) in, baseline handled here ──
    def put(self, x, top, text, size, color=INK, *, chain=BODY, lh=None, align='L', spacing=0.0,
            alpha=None, link=None) -> float:
        if not text:
            return 0.0
        w = text_width(text, size, chain) + spacing * (len(text) - 1)
        if align == 'R':
            x -= w
        elif align == 'C':
            x -= w / 2
        lh = lh or size * 1.4
        base = top + lh / 2 + size * 0.34
        with self._alpha(alpha):
            self.set_text_color(*color)
            cx = x
            if spacing:
                for ch in text:
                    self.set_font(_face(ch, chain) or chain[0], size=size)
                    self.text(cx, base, ch)
                    cx += text_width(ch, size, chain) + spacing
            else:
                for face, run in split_runs(text, chain):
                    self.set_font(face, size=size)
                    self.text(cx, base, run)
                    cx += text_width(run, size, (face,))
        if link:
            self.link(x, top, w, lh, link)
        return w

    def icon(self, x, top, name_or_char, size, color=INK, *, lh=None, alpha=None, align='L') -> float:
        ch = name_or_char if len(name_or_char) == 1 and ord(name_or_char) > 0x7F else icon_char(name_or_char)
        w = text_width(ch, size, ICON)
        if align == 'C':
            x -= w / 2
        lh = lh or size * 1.4
        with self._alpha(alpha):
            self.set_text_color(*color)
            self.set_font('icon', size=size)
            self.text(x, top + lh / 2 + size * 0.36, ch)
        return w

    @contextmanager
    def _alpha(self, alpha, stroke=False):
        if alpha is None:
            yield
        elif stroke:
            with self.local_context(stroke_opacity=alpha):
                yield
        else:
            with self.local_context(fill_opacity=alpha):
                yield

    # ── shapes ──
    def box(self, x, y, w, h, r, *, fill=None, stroke=None, line_w=1.0, alpha=None, stroke_alpha=None):
        r = min(r, w / 2 - 0.01, h / 2 - 0.01)      # fpdf2 draws a square corner at exactly half the side
        if fill is not None:
            with self._alpha(alpha):
                self.set_fill_color(*fill)
                self.rect(x, y, w, h, style='F', round_corners=bool(r), corner_radius=r)
        if stroke is not None:
            with self._alpha(stroke_alpha, stroke=True):
                self.set_draw_color(*stroke)
                self.set_line_width(line_w)
                self.rect(x, y, w, h, style='D', round_corners=bool(r), corner_radius=r)

    def vline(self, x, y0, y1, color=RULE, width=0.8, alpha=None):
        with self._alpha(alpha, stroke=True):
            self.set_draw_color(*color)
            self.set_line_width(width)
            self.line(x, y0, x, y1)

    def _pt(self, x, y) -> str:
        return f'{x * self.k:.2f} {(self.h - y) * self.k:.2f}'

    def _path(self, segs, x, y, scale) -> str:
        ops = []
        for seg in segs:
            pts = [self._pt(x + seg[i] * scale, y + seg[i + 1] * scale) for i in range(1, len(seg), 2)]
            ops.append(' '.join(pts + [seg[0]]))
        return ' '.join(ops)

    def arch(self, x, y, width, *, fill=None, stroke=None, line_w=0.9, alpha=None):
        """The site's arch, `width` wide, its viewBox corner at (x, y):
        filled (the mark) or just the outer curve stroked (a hairline)."""
        s = width / ARCH_W
        if fill is not None:
            with self._alpha(alpha):
                self.set_fill_color(*fill)
                self._out(self._path(_ARCH_BAND, x, y, s) + ' f')
                self._out(self._path(_ARCH_DOOR, x, y, s) + ' f')
        if stroke is not None:
            with self._alpha(alpha, stroke=True):
                self.set_draw_color(*stroke)
                self.set_line_width(line_w)
                self._out(self._path(_ARCH_LINE, x, y, s) + ' S')

    @contextmanager
    def round_clip_rect(self, x, y, w, h, r):
        """Clip to a rounded rectangle (fpdf2 has square and elliptic clips only)."""
        c = r * 0.5523
        segs = [('m', x + r, y), ('l', x + w - r, y), ('c', x + w - r + c, y, x + w, y + r - c, x + w, y + r),
                ('l', x + w, y + h - r), ('c', x + w, y + h - r + c, x + w - r + c, y + h, x + w - r, y + h),
                ('l', x + r, y + h), ('c', x + r - c, y + h, x, y + h - r + c, x, y + h - r),
                ('l', x, y + r), ('c', x, y + r - c, x + r - c, y, x + r, y), ('h',)]
        # local_context, not a bare q … Q: fpdf2 remembers the colours and line
        # width it last wrote and skips a repeat, so a restore it does not
        # know about leaves the next shape drawn in the wrong colour.
        with self.local_context():
            self._out(self._path(segs, 0, 0, 1) + ' W n')
            yield

    # ── photos ──
    def photo(self, photo, x, y, w, h, r, *, fill=False):
        """One photo in a rounded w × h frame: filling it, or whole over a
        blurred copy of itself when filling would hide more than a third.
        `fill=True` always fills (the cover's small thumbnails)."""
        data, pw, ph = photo
        with self.round_clip_rect(x, y, w, h, r):
            if not fill and frame_mode(pw, ph, w, h) == 'contain':
                blur = self._blurs.get(id(data))
                if blur is None:
                    blur = self._blurs[id(data)] = blur_fill(data)
                self._cover(blur, pw, ph, x, y, w, h, bleed=1.12)
                s = min(w / pw, h / ph)
            else:
                s = max(w / pw, h / ph)
            dw, dh = pw * s, ph * s
            self.image(io.BytesIO(data), x + (w - dw) / 2, y + (h - dh) / 2, dw, dh)

    def _cover(self, data, pw, ph, x, y, w, h, bleed=1.0):
        s = max(w / pw, h / ph) * bleed
        dw, dh = pw * s, ph * s
        self.image(io.BytesIO(data), x + (w - dw) / 2, y + (h - dh) / 2, dw, dh)

    def empty_frame(self, x, y, w, h, r, icon, text=None):
        """The frame of a listing with no photo: pale green, arch hairlines,
        the category's icon, and a line of text under it on an item page."""
        self.box(x, y, w, h, r, fill=SAGE)
        with self.round_clip_rect(x, y, w, h, r):
            foot = y + h * 0.92
            for k, width in enumerate((w * 0.42, w * 0.62, w * 0.84)):
                s = width / ARCH_W
                self.arch(x + (w - width) / 2, foot - ARCH_FOOT * s, width, stroke=SAGE_LINE, line_w=0.9 if text else 0.6)
        size = min(w, h) * (0.16 if text else 0.26)
        mid = y + h / 2 - (10 if text else 0)
        self.icon(x + w / 2, mid - size * 0.7, icon, size, SAGE_INK, align='C')
        if text:
            self.put(x + w / 2, mid + size * 0.75, text, 12, SAGE_INK, align='C', lh=18)


# ── Cover ─────────────────────────────────────────────────────────────────────
def _first_photo(item: dict, photos: dict):
    for u in item['photos']:
        if photos.get(u) is not None:
            return photos[u]
    return None


def _draw_cover(doc: _Doc, plan: dict, photos: dict, links: dict):
    c = plan['cover']
    doc.add_page()
    doc.image(io.BytesIO(_cover_background()), 0, 0, PAGE_W, PAGE_H)

    # Thumbnail panel, anchored to the bottom; everything above flexes around it.
    tiles = c['tiles']
    cols = tile_columns(plan['count'])
    rows = -(-len(tiles) // cols)
    panel_w = PAGE_W - 2 * PANEL_X
    tile_w = (panel_w - 2 * PANEL_PAD - (cols - 1) * TILE_GAP) / cols
    cat_lines = max([cat['line'] for cat in c['categories']] or [1])
    stats_h = 48
    name_lh = c['name_size'] * 1.14
    contacts_h = sum(len(r['lines']) for r in c['contacts']) * 17 + (14 if c['contacts'] else 0)
    hero_h = len(c['name_lines']) * name_lh + 8 + 40 + 22 + 36 + contacts_h
    top = 86
    # Thumbnails are a little wider than tall; they give up height when the
    # name block (a two-line name, three contact lines) needs the room.
    chrome = 2 * PANEL_PAD + rows * 20 + (rows - 1) * 6 - 4 + (20 if c['more'] else 0)
    room = PAGE_H - PANEL_BOTTOM - (top + hero_h + 14 + stats_h + 20) - chrome
    thumb_h = max(tile_w * 0.5, min(tile_w * 0.86, room / rows))
    row_h = thumb_h + 20
    panel_h = chrome + rows * thumb_h
    panel_y = PAGE_H - PANEL_BOTTOM - panel_h
    stats_y = panel_y - 20 - stats_h

    # The name block, centred in the green between the header and the stats.
    bottom = stats_y - 14
    y = top + max(0.0, bottom - top - hero_h) * 0.46

    # Faint arches behind the name, the logo's own curve.
    feet = y + hero_h - contacts_h + 26
    for width, alpha in ((250, 0.11), (340, 0.09), (440, 0.07), (550, 0.05)):
        s = width / ARCH_W
        doc.arch((PAGE_W - width) / 2, feet - ARCH_FOOT * s, width, stroke=WHITE, line_w=0.9, alpha=alpha)

    # Header: the mark, small; the date.
    doc.arch(MARGIN_X, 34, 30, fill=WHITE)
    doc.put(PAGE_W - MARGIN_X, 32, c['date_label'], 8.5, WHITE, align='R', lh=12, alpha=0.62)
    doc.put(PAGE_W - MARGIN_X, 44, c['date'], 12, WHITE, chain=TITLE, align='R', lh=16)

    for line in c['name_lines']:
        doc.put(PAGE_W / 2, y, line, c['name_size'], WHITE, chain=TITLE, align='C', lh=name_lh)
        y += name_lh
    y += 8
    spacing = 16 if plan['lang'] == 'zh' else 7
    doc.put(PAGE_W / 2, y, c['subtitle'], F_SUB, WHITE, chain=TITLE, align='C', lh=40, spacing=spacing, alpha=0.94)
    y += 40 + 22

    # The profile link: an outlined pill with an arrow, the one place the
    # seller's page is offered.
    tw = text_width(c['profile'], 12.5, BODY)
    iw = text_width(icon_char('arrow-right'), 10.5, ICON)
    pw = tw + 9 + iw + 2 * 22
    px = (PAGE_W - pw) / 2
    doc.box(px, y, pw, 36, 18, fill=WHITE, alpha=0.10, stroke=WHITE, line_w=1.1, stroke_alpha=0.85)
    doc.put(px + 22, y, c['profile'], 12.5, WHITE, lh=36)
    doc.icon(px + 22 + tw + 9, y, 'arrow-right', 10.5, WHITE, lh=36)
    doc.link(px, y, pw, 36, c['profile_url'])
    y += 36

    if c['contacts']:
        y += 14
        for row in c['contacts']:
            lw = text_width(row['label'], 11.5, BODY)
            for i, line in enumerate(row['lines']):
                w = text_width(line, 11.5, BODY)
                full = 15 + lw + 8 + w if i == 0 else w
                x = (PAGE_W - full) / 2
                if i == 0:
                    doc.icon(x, y, CONTACT_ICONS[row['key']], 9.5, WHITE, lh=17, alpha=0.7)
                    doc.put(x + 15, y, row['label'], 11.5, WHITE, lh=17, alpha=0.66)
                    x += 15 + lw + 8
                doc.put(x, y, line, 11.5, WHITE, lh=17)
                y += 17

    # Total, a rule, then the count per category.
    x = PANEL_X + 8
    x += doc.put(x, stats_y, c['total'], 44, WHITE, chain=TITLE, lh=stats_h) + 8
    x += doc.put(x, stats_y + 10, c['unit'], 14, WHITE, lh=stats_h - 10, alpha=0.86)
    doc.vline(x + 18, stats_y + 8, stats_y + stats_h - 6, WHITE, 0.8, alpha=0.34)
    cx = x + 37
    line_h = 23
    cy = stats_y + 2 + (stats_h - cat_lines * line_h) / 2
    last_x = 0.0
    for cat in c['categories']:
        ty = cy + (cat['line'] - 1) * line_h
        w = doc.put(cx + cat['x'], ty, cat['n'], 17, WHITE, chain=TITLE, lh=line_h)
        doc.put(cx + cat['x'] + w + 5, ty + 1, cat['label'], 12.5, WHITE, lh=line_h, alpha=0.84)
        if cat['line'] == cat_lines:
            last_x = cat['x'] + w + 5 + text_width(cat['label'], 12.5, BODY) + 20
    if c['more_cats']:
        doc.put(cx + last_x, cy + (cat_lines - 1) * line_h + 1, c['more_cats'], 12.5, WHITE, lh=line_h, alpha=0.66)

    # The panel: a thumbnail and a name per item, each a link to its page.
    doc.box(PANEL_X, panel_y, panel_w, panel_h, PANEL_RADIUS, fill=CREAM)
    items = {it['id']: it for it in plan['items']}
    for i, tile in enumerate(tiles):
        row, col = divmod(i, cols)
        in_row = min(cols, len(tiles) - row * cols)
        offset = (cols - in_row) * (tile_w + TILE_GAP) / 2 if rows == 1 else 0     # a short single row is centred
        tx = PANEL_X + PANEL_PAD + offset + col * (tile_w + TILE_GAP)
        ty = panel_y + PANEL_PAD + row * (row_h + 6)
        photo = _first_photo(items[tile['id']], photos)
        if photo is not None:
            doc.photo(photo, tx, ty, tile_w, thumb_h, 7, fill=True)
        else:
            doc.empty_frame(tx, ty, tile_w, thumb_h, 7, tile['icon'])
        doc.put(tx + 1, ty + thumb_h + 2, tile['title'], 9.5, INK, lh=16)
        doc.link(tx, ty, tile_w, row_h - 2, links[tile['id']])
    if c['more']:
        doc.put(PAGE_W / 2, panel_y + panel_h - PANEL_PAD - 12, c['more'], F_SMALL, MUTED, align='C', lh=14)


# ── Item pages ────────────────────────────────────────────────────────────────
def _box_h(lines: int) -> float:
    return DESC_HEAD + lines * LH_BODY + DESC_PAD


CONT_HEAD = 26                                   # "<title> (continued)" and the gap under it
CONT_LINES = int((BODY_H - CONT_HEAD - DESC_HEAD - DESC_PAD) // LH_BODY)


def item_layout(item: dict, shown: list) -> dict:
    """Where one listing's parts go. `shown` is its loaded photos (at most
    three). Returns {'photo_h', 'chunks'}: the photo row's height and the
    description lines per page (chunks[0] is the first page and may be
    empty). An item stays on one page when it can: the photo row gives up
    height, down to PHOTO_MIN_H, before the description is carried over. The
    description itself is never cut and never set smaller."""
    n = len(shown)
    if n == 0:
        natural = PLACEHOLDER_H
    elif n == 1:
        natural = max(180.0, min(SINGLE_MAX_H, CONTENT_W * shown[0][2] / shown[0][1]))
    else:
        natural = (CONTENT_W - (n - 1) * PHOTO_GAP) / n * 4 / 3
    fixed = 20 + len(item['title_lines']) * LH_TITLE + 6 + PRICE_H + 14 + item['meta_h']
    desc = item['desc_lines']
    whole = fixed + (16 + _box_h(len(desc)) if desc else 0)
    floor = min(natural, PHOTO_MIN_H)
    if natural + whole <= BODY_H:
        return {'photo_h': natural, 'chunks': [desc]}
    if floor + whole <= BODY_H:
        return {'photo_h': BODY_H - whole, 'chunks': [desc]}
    # Longer than a page. The photo keeps its size unless the title alone
    # needs the room; the description starts here if at least two lines fit.
    photo_h = max(120.0, min(natural, BODY_H - fixed))
    first = int((BODY_H - photo_h - fixed - 16 - DESC_HEAD - DESC_PAD) // LH_BODY)
    if first < SPLIT_MIN_LINES:
        first = 0
    first = min(first, len(desc))
    chunks = [desc[:first]]
    rest = desc[first:]
    while rest:
        chunks.append(rest[:CONT_LINES])
        rest = rest[CONT_LINES:]
    if len(chunks) > 1 and len(chunks[-1]) < SPLIT_MIN_LINES and len(chunks[-2]) > SPLIT_MIN_LINES:
        chunks[-1].insert(0, chunks[-2].pop())          # no single line stranded on the last page
    return {'photo_h': photo_h, 'chunks': chunks}


def _page_frame(doc: _Doc, plan: dict, page: int, total: int):
    doc.add_page()
    doc.set_fill_color(*CREAM)
    doc.rect(0, 0, PAGE_W, PAGE_H, style='F')
    doc.arch(MARGIN_X, HEAD_Y, 22, fill=GREEN)
    doc.put(PAGE_W - MARGIN_X, HEAD_Y + 1, plan['date'], F_SMALL, MUTED, chain=TITLE, align='R', lh=16)
    doc.put(PAGE_W - MARGIN_X, BUTTON_Y, f'{page} / {total}', F_SMALL, MUTED, chain=TITLE, align='R', lh=BUTTON_H)


def _draw_description(doc: _Doc, item: dict, lines: list[str], y: float) -> float:
    h = _box_h(len(lines))
    doc.box(MARGIN_X, y, CONTENT_W, h, 10, fill=BOX)
    doc.put(MARGIN_X + DESC_PAD, y + DESC_PAD, item['desc_label'], 11, SAGE_INK, chain=TITLE, lh=15)
    ly = y + DESC_HEAD
    for line in lines:
        doc.put(MARGIN_X + DESC_PAD, ly, line, F_BODY, INK, lh=LH_BODY)
        ly += LH_BODY
    return y + h


def _draw_button(doc: _Doc, item: dict):
    tw = text_width(item['button'], 13.5, TITLE)
    iw = text_width(icon_char('arrow-right'), 11, ICON)
    w = max(BUTTON_W, tw + 10 + iw + 2 * 28)
    doc.box(MARGIN_X, BUTTON_Y, w, BUTTON_H, BUTTON_H / 2, fill=GREEN)
    x = MARGIN_X + (w - tw - 10 - iw) / 2
    doc.put(x, BUTTON_Y, item['button'], 13.5, WHITE, chain=TITLE, lh=BUTTON_H)
    doc.icon(x + tw + 10, BUTTON_Y, 'arrow-right', 11, WHITE, lh=BUTTON_H)
    doc.link(MARGIN_X, BUTTON_Y, w, BUTTON_H, item['url'])


def _draw_item(doc: _Doc, plan: dict, item: dict, shown: list, layout: dict, first_page: int, total: int):
    chunks = layout['chunks']
    _page_frame(doc, plan, first_page, total)
    y = CONTENT_TOP
    h = layout['photo_h']
    n = len(shown)
    if n == 0:
        doc.empty_frame(MARGIN_X, y, CONTENT_W, h, PHOTO_RADIUS, item['icon'], item['empty_text'])
    else:
        fw = (CONTENT_W - (n - 1) * PHOTO_GAP) / n
        for i, photo in enumerate(shown):
            doc.photo(photo, MARGIN_X + i * (fw + PHOTO_GAP), y, fw, h, PHOTO_RADIUS)
    y += h + 20
    for line in item['title_lines']:
        doc.put(MARGIN_X, y, line, F_TITLE, INK, chain=TITLE, lh=LH_TITLE)
        y += LH_TITLE
    y += 6
    x = MARGIN_X + doc.put(MARGIN_X, y, item['price'], F_PRICE, PRICE, chain=TITLE, lh=PRICE_H) + 12
    if item['original']:
        w = doc.put(x, y + 9, item['original'], F_ORIG, MUTED, chain=TITLE, lh=PRICE_H - 9)
        mid = y + 9 + (PRICE_H - 9) / 2 + 1
        doc.set_draw_color(*MUTED)
        doc.set_line_width(0.9)
        doc.line(x - 1, mid, x + w + 1, mid)
        x += w + 14
    if item['negotiable']:
        w = text_width(item['negotiable'], F_LABEL, BODY) + 18
        doc.box(x, y + 11, w, 21, 5, stroke=SAGE_INK, line_w=0.9)
        doc.put(x + 9, y + 11, item['negotiable'], F_LABEL, GREEN, lh=21)
    y += PRICE_H + 14
    for i, cell in enumerate(item['meta']):
        cx = MARGIN_X + cell['x']
        if i:
            doc.vline(cx, y + 1, y + item['meta_h'] - 1)
            cx += 18
        doc.put(cx, y, cell['label'], F_LABEL, MUTED, lh=LH_LABEL)
        vy = y + LH_LABEL + 3
        for line in cell['lines']:
            doc.put(cx, vy, line, F_VALUE, INK, chain=TITLE, lh=LH_VALUE)
            vy += LH_VALUE
    y += item['meta_h'] + 16
    if chunks[0]:
        _draw_description(doc, item, chunks[0], y)
    for k, lines in enumerate(chunks[1:], start=1):
        _page_frame(doc, plan, first_page + k, total)
        doc.put(MARGIN_X, CONTENT_TOP, item['cont_line'], 11, MUTED, chain=TITLE, lh=16)
        _draw_description(doc, item, lines, CONTENT_TOP + CONT_HEAD)
    _draw_button(doc, item)                         # on the item's last page only


def _shown(item: dict, photos: dict) -> list:
    return [photos[u] for u in item['photos'] if photos.get(u) is not None][:MAX_PHOTOS]


def build_pdf(plan: dict, photos: dict) -> tuple[bytes, int]:
    """(PDF bytes, page count). `photos` maps URL → (JPEG bytes, w, h) or None.
    The page each listing starts on is worked out first, so the cover's
    thumbnails can link to it and every footer can say "3 / 16"."""
    items = plan['items']
    shown = [_shown(it, photos) for it in items]
    layouts = [item_layout(it, s) for it, s in zip(items, shown)]
    total = 1 + sum(len(l['chunks']) for l in layouts)
    doc = _Doc(plan)
    starts, page = [], 2
    for layout in layouts:
        starts.append(page)
        page += len(layout['chunks'])
    links = {it['id']: doc.add_link(page=p) for it, p in zip(items, starts)}
    _draw_cover(doc, plan, photos, links)
    for it, s, layout, p in zip(items, shown, layouts, starts):
        _draw_item(doc, plan, it, s, layout, p, total)
    return bytes(doc.output()), total


def _shrink(photos: dict, factor: float = 0.7, quality: int = 70) -> dict:
    """Recompress the already-small JPEGs when the file still came out too big."""
    out = {}
    for url, p in photos.items():
        if p is None:
            out[url] = None
            continue
        try:
            out[url] = compress_photo(p[0], max(MIN_SMALL_EDGE, int(max(p[1], p[2]) * factor)), quality)
        except Exception:
            out[url] = p
    return out


def render_pdf(listings: list[dict], username: str, lang: str = 'en', categories: dict | None = None, *,
               display_name: str = '', contacts: dict | None = None,
               fetch=None, date: str | None = None, deadline: float | None = None) -> dict:
    """Fetch the photos (one pass, one deadline) and build the file.
    `fetch(url, edge, quality) -> (jpeg, w, h) | None` is injectable so tests
    never touch the network; None means the module's fetch_photo. `complete`
    is False when a photo was still downloading at the deadline. `missing`
    counts the photos that are not in the file (failed or late); each one is
    logged with its listing. A listing shows whichever of its photos did
    load, the first of them in the cover thumbnail; the "could not be loaded"
    frame is only for a listing none of whose photos arrived."""
    limit = FETCH_DEADLINE if deadline is None else deadline
    started = time.monotonic()
    if fetch is None:                      # resolved now, so a test's patch is seen
        fetch = partial(fetch_photo, deadline_at=started + limit)
    plan = pdf_plan(listings, username, lang, categories, date or _date.today().isoformat(),
                    display_name=display_name, contacts=contacts)
    items = plan_items(plan)
    alone = [it['photos'][0] for it in items if len(it['photos']) == 1]
    firsts = [it['photos'][0] for it in items if len(it['photos']) > 1]
    rests = [u for it in items for u in it['photos'][1:]]
    edge, small_edge, quality = photo_spec(len(alone), len(firsts) + len(rests))
    # First photos go to the front of the queue. They used to sit behind every
    # second and third photo, so when the deadline cut a cold export short it
    # was the main photos that were lost (7 of 15 listings on 2026-12-24).
    edges = {u: edge for u in alone}
    edges.update({u: small_edge for u in firsts + rests if u not in edges})   # used both ways: the larger size
    front = set(alone) | set(firsts)
    order = sorted(edges, key=lambda u: 0 if u in front else 1)
    photos, pending = export_collection._fetch_all(order, lambda u: fetch(u, edges[u], quality), limit)
    missing = 0
    for it in items:
        for u in it['photos']:
            if photos.get(u) is None:
                missing += 1
                export_card.log_missing_photo('pdf', it['id'], u, pending_after=time.monotonic() - started)
    pdf, pages = _offload(build_pdf, plan, photos)
    for _ in range(2):
        if len(pdf) <= MAX_BYTES:
            break
        photos = _offload(_shrink, photos)
        pdf, pages = _offload(build_pdf, plan, photos)
    return {'pdf': pdf, 'pages': pages, 'count': plan['count'], 'complete': pending == 0, 'missing': missing}


# ── Finished-file cache ───────────────────────────────────────────────────────
_cache: 'OrderedDict[str, tuple[float, dict]]' = OrderedDict()
_cache_lock = threading.Lock()
_user_locks: dict[str, threading.Lock] = {}


def cache_key(username: str, lang: str, listings: list[dict], date: str = '', ids=None,
              display_name: str = '', contacts: dict | None = None) -> str:
    """User + language + day + the chosen ids + what the cover says about the
    seller (display name, the contact details ticked for this export, by
    value) + listing revision (ids, updated_at, photo URLs; see
    export_card.listing_revision). Two exports that differ in any of these
    never share a file."""
    picked = hashlib.sha1(','.join(sorted(str(i) for i in ids)).encode()).hexdigest()[:12] if ids else 'all'
    cover = json.dumps([display_name or '', sorted((contacts or {}).items())], ensure_ascii=False)
    who = hashlib.sha1(cover.encode()).hexdigest()[:12]
    return f"{username}|{'zh' if lang == 'zh' else 'en'}|{date}|{picked}|{who}|{listing_revision(listings)}"


def _cache_get(key: str, t: float):
    with _cache_lock:
        for k in [k for k, (exp, _) in _cache.items() if exp <= t]:
            del _cache[k]
        hit = _cache.get(key)
        return hit[1] if hit else None


def _cache_put(key: str, t: float, result: dict):
    if len(result['pdf']) > PDF_CACHE_BYTES:
        return
    with _cache_lock:
        _cache[key] = (t + PDF_TTL, result)
        _cache.move_to_end(key)
        while sum(len(r['pdf']) for _, r in _cache.values()) > PDF_CACHE_BYTES and len(_cache) > 1:
            _cache.popitem(last=False)


def export_pdf(listings: list[dict], username: str, lang: str, categories: dict | None = None, *,
               display_name: str = '', contacts: dict | None = None,
               date: str | None = None, ids=None, now=time.monotonic) -> dict:
    """render_pdf behind a 60-second memory cache with a total size cap, one
    render at a time per user: a second tap waits for the first and is then
    served from the cache. A file with any photo left out (late or failed)
    is returned but not cached, so "export again" really tries again; by then
    a slow photo is usually in the photo cache and the file shows it."""
    date = date or _date.today().isoformat()
    key = cache_key(username, lang, listings, date, ids, display_name, contacts)
    hit = _cache_get(key, now())
    if hit:
        return hit
    with _cache_lock:
        lock = _user_locks.setdefault(username, threading.Lock())
    with lock:
        hit = _cache_get(key, now())
        if hit:
            return hit
        result = render_pdf(listings, username, lang, categories, display_name=display_name,
                            contacts=contacts, date=date)
        if result['complete'] and not result.get('missing'):
            _cache_put(key, now(), result)
        return result
