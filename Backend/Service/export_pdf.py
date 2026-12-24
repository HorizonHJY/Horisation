"""Server-side PDF of a seller's active listings: a catalogue, not a picture.

GET /api/market/export-listings.pdf hands back a US Letter document with one
block per listing: every photo (the first large, the rest small, never
stretched, turned upright from EXIF), the whole title, price, struck-through
original price, "negotiable", category, condition, delivery and its fee, the
whole description with its line breaks, and a link to the listing. Text is
real text (the bundled Noto Serif CJK subset, embedded), so it can be
selected and searched.

A browser-side PDF (html2canvas + jspdf) was removed on 2026-12-07 because
it froze phones. Nothing here runs in the browser.

The file goes to strangers. It carries no contact text, phone, address, real
name, view count or "reserved for": only the fields listed above, and the
seller's public profile link.

Reused from the share card (export_card.py) and the boards
(export_collection.py), not copied: the photo downloader, the font and its
text cleaning / wrapping, the category / condition / delivery wording,
money(), listing_revision(), the placeholder tile, category grouping and the
deadline-bounded fetch pass.

The service runs on eventlet. Photo downloads are green I/O on the boards'
thread pool under one deadline; the CPU work (JPEG recompression, building
the file) goes through eventlet.tpool when the process is monkey-patched, so
one export cannot stall every other request.

Public API:
    pdf_plan(listings, username, lang, categories, date) -> every string the file shows
    plan_strings(plan) -> flat list of those strings
    render_pdf(listings, username, lang, categories, *, fetch=None, date=...) -> result dict
    export_pdf(listings, username, lang, categories, *, date=..., ids=None) -> result dict, cached 60 s
    cache_key(username, lang, listings, date, ids) -> str
The result dict is {'pdf': bytes, 'pages': int, 'count': int, 'complete': bool,
'missing': int}; `missing` is the number of photos that could not be loaded.
"""
from __future__ import annotations

import hashlib
import io
import logging
import threading
import time
from collections import OrderedDict
from datetime import date as _date
from functools import partial

from fpdf import FPDF
from PIL import Image, ImageOps

from Backend.Service import export_card, export_collection
from Backend.Service.export_card import (
    FONT_PATH, HEADER_RULE, INK, META, MUTED, PRICE, RULE,
    _font, _placeholder, category_label, clean_text, condition_label, delivery_text,
    listing_revision, money, wrap_text,
)
from Backend.Service.export_collection import group_by_category

# build_pdf runs in an OS thread under eventlet; keep fpdf2's missing-glyph
# chatter (one warning per emoji) out of the shared logging handlers.
logging.getLogger('fpdf').setLevel(logging.ERROR)

# Links always point at the production site, never at the request's Host
# header: the file is opened long after, somewhere else.
SITE = export_collection.SITE
ORIGIN = f'https://{SITE}'

# ── Page geometry, in points (US Letter, portrait) ────────────────────────────
PAGE_W, PAGE_H = 612, 792
MARGIN_X = 48
TOP = 46
BOTTOM = 52
CONTENT_W = PAGE_W - 2 * MARGIN_X          # 516
BODY_BOTTOM = PAGE_H - BOTTOM              # nothing but the footer below this

F_MARK = 22
F_HEAD = 10        # running header / footer
F_GROUP = 14
F_TITLE = 15
F_PRICE = 15
F_BODY = 11        # body text is never smaller than this
LH_TITLE = 20
LH_BODY = 16.5
LH_PRICE = 21

PHOTO_W = 198                              # the large photo's box (2.75 in)
PHOTO_GAP = 8
SMALL_W = (PHOTO_W - PHOTO_GAP) // 2       # 95: two small photos under it
COL_GAP = 18
TEXT_W_PHOTO = CONTENT_W - PHOTO_W - COL_GAP
ITEM_GAP = 15

LINK = (31, 92, 136)
SPLIT_MIN_LINES = 4  # a split description leaves at least this many lines on each side
DESC_MAX_LINES = 400   # and this many wrapped lines (about ten pages)
DESC_MAX = 6000    # characters of one description that go in the file
MAX_PIXELS = 40_000_000   # a photo larger than this is not decoded (decompression bombs)
GROUP_MIN = 8      # this many listings in more than one category: group them

# ── Photos ────────────────────────────────────────────────────────────────────
PHOTO_EDGE = 1200          # long edge of the first photo, px
SMALL_EDGE = 600           # the others are shown at half the width
PHOTO_QUALITY = 80
MIN_EDGE, MIN_SMALL_EDGE = 480, 300
EST_BYTES, EST_SMALL_BYTES = 220_000, 60_000   # a typical 1200 / 600 px JPEG at q80
PHOTO_BUDGET = 8_000_000   # what the photos may add up to, by estimate
MAX_BYTES = 10 * 1024 * 1024
FETCH_DEADLINE = 10.0      # seconds for the whole photo pass; late ones draw as placeholders
PHOTO_CACHE_BYTES = 48 * 1024 * 1024

PDF_TTL = 60
PDF_CACHE_BYTES = 64 * 1024 * 1024

LABELS = {
    'en': {
        'count_one': '{n} listing', 'count_other': '{n} listings',
        'negotiable': 'Price negotiable', 'category': 'Category', 'condition': 'Condition',
        'delivery': 'Delivery', 'continued': '{title} (continued)',
        'page': 'Page {n} of {total}', 'sep': ': ',
        'more': 'The description continues at the link above.',
    },
    'zh': {
        'count_one': '共 {n} 件在售', 'count_other': '共 {n} 件在售',
        'negotiable': '可议价', 'category': '分类', 'condition': '成色',
        'delivery': '配送', 'continued': '{title}（续）',
        'page': '第 {n} / {total} 页', 'sep': '：',
        'more': '描述较长，完整内容见上面的链接。',
    },
}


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
    photos. 1200 px / q80 until the estimate passes the budget, then both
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


# ── Text ──────────────────────────────────────────────────────────────────────
_MEASURE = 4       # Pillow measures at 4× the point size; widths scale linearly


_NO_LINE_START = '，。、；：！？）》」』】,.;:!?)'


_width_cache: dict[tuple[int, str], float] = {}


def _char_w(ch: str, px: int) -> float:
    key = (px, ch)
    w = _width_cache.get(key)
    if w is None:
        if len(_width_cache) > 60_000:
            _width_cache.clear()
        w = _width_cache[key] = _font(px).getlength(ch)
    return w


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


def _wrap(text, size: float, width: float) -> list[str]:
    """Wrap one paragraph at a PDF point size, no line limit. Linear in the
    length of the text: widths are summed per character from a cache, never
    re-measured per line, because this runs on the event loop and a member can
    paste a description of any length. A line may not open with closing
    punctuation: one mark hangs at the end of the line above instead; a run of
    them wraps like any other text. A word wider than the column is cut by
    character."""
    text = clean_text(text)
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

    for tok in _tokens(text):
        if tok == ' ' and not cur:
            continue                        # no line opens with a space
        tok_w = sum(_char_w(c, px) for c in tok)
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
            w = _char_w(c, px)
            if cur and cur_w + w > limit:
                flush()
            cur += c
            cur_w += w
    if cur.strip():
        flush()
    return [l for l in lines if l]


def wrap_paragraphs(text, size: float, width: float) -> list[str]:
    """The whole text, wrapped, with the author's line breaks kept. A run of
    blank lines becomes one; leading and trailing blanks go."""
    lines: list[str] = []
    for para in str(text or '').replace('\r\n', '\n').replace('\r', '\n').split('\n'):
        wrapped = _wrap(para, size, width)
        if wrapped:
            lines.extend(wrapped)
        elif lines and lines[-1] != '':
            lines.append('')
    while lines and lines[-1] == '':
        lines.pop()
    return lines


def _continued_line(title: str, lab: dict) -> str:
    """"<title> (continued)" on one line; a long title is cut, the suffix never."""
    short = title
    while True:
        line = lab['continued'].format(title=short if short == title else short.rstrip() + '…')
        if len(_wrap(line, F_BODY, CONTENT_W)) <= 1 or not short:
            return line
        short = short[:-1]


def listing_url(listing_id) -> str:
    return f'{ORIGIN}/market/l/{listing_id}'


def _photo_urls(l: dict) -> list[str]:
    images = sorted(l.get('images') or [], key=lambda i: i.get('order') or 0)
    return [i['url'] for i in images if i.get('url')]


def _description_lines(text, lab: dict) -> list[str]:
    """The description, wrapped. Past DESC_MAX characters it stops and says
    where the rest is: nobody reads forty pages of one listing, and the link
    is printed right above."""
    text = str(text or '')
    cut = len(text) > DESC_MAX
    lines = wrap_paragraphs(text[:DESC_MAX].rstrip() + '…' if cut else text, F_BODY, CONTENT_W)
    if len(lines) > DESC_MAX_LINES:             # thousands of one-character lines
        lines, cut = lines[:DESC_MAX_LINES], True
    return lines + ['', lab['more']] if cut else lines


def _yield_loop():
    """Let other requests run between listings when the worker is green."""
    try:
        from eventlet import patcher, sleep
        if patcher.is_monkey_patched('thread'):
            sleep(0)
    except Exception:
        pass


def _item_plan(l: dict, lang: str, categories: dict) -> dict:
    _yield_loop()
    lab = LABELS[lang]
    photos = _photo_urls(l)
    text_w = TEXT_W_PHOTO if photos else CONTENT_W
    price = float(l.get('price') or 0)
    orig = l.get('original_price')
    meta = [(lab['category'], clean_text(category_label(l.get('category'), categories, lang)))]
    cond = condition_label(l.get('condition'), lang)
    if cond:
        meta.append((lab['condition'], cond))
    meta.append((lab['delivery'], delivery_text(l, lang)))
    url = listing_url(l.get('id'))
    title = clean_text(l.get('title'))
    return {
        'id': l.get('id'),
        'title': title,
        'title_lines': _wrap(title, F_TITLE, text_w) or [''],
        'price': money(price),
        'original': money(orig) if orig and float(orig) > price else None,
        'negotiable': lab['negotiable'] if l.get('negotiable') else None,
        'meta_lines': [line for k, v in meta if v for line in _wrap(f"{k}{lab['sep']}{v}", F_BODY, text_w)],
        'desc_lines': _description_lines(l.get('description'), lab),
        # Shown at the top of a page the description runs over to. Wrapped here so
        # the builder measures nothing with Pillow (it runs off the event loop).
        'cont_line': _continued_line(title, lab),
        'url': url,
        'url_text': url.split('://', 1)[1],
        'photos': photos,
        'text_w': text_w,
    }


def pdf_plan(listings: list[dict], username: str, lang: str, categories: dict | None, date: str) -> dict:
    """Every string the file will show, wrapped, before anything is drawn.
    The builder draws exactly this, so a test can assert what is in the file
    (whole title, whole description) and what is not (contact, views) without
    parsing a PDF."""
    lang = 'zh' if lang == 'zh' else 'en'
    categories = categories or {}
    lab = LABELS[lang]
    n = len(listings)
    slugs = {l.get('category') or 'other' for l in listings}
    if n >= GROUP_MIN and len(slugs) > 1:
        grouped = group_by_category([{**l, 'status': 'active'} for l in listings], categories)
        groups = [{'label': clean_text(category_label(slug, categories, lang)) or str(slug),
                   'items': [_item_plan(l, lang, categories) for l in ls]} for slug, ls in grouped.items()]
    else:
        groups = [{'label': None, 'items': [_item_plan(l, lang, categories) for l in listings]}]
    profile = f'{ORIGIN}/u/{username}' if username else ORIGIN
    return {
        'lang': lang,
        'mark': 'Arch Bay',
        'site': SITE,
        'profile_url': profile,
        'profile_text': profile.split('://', 1)[1],
        'date': clean_text(date),
        'count': n,
        'count_text': lab['count_one' if n == 1 else 'count_other'].format(n=n),
        'groups': groups,
    }


def plan_items(plan: dict) -> list[dict]:
    """Every listing in the plan, in page order."""
    return [it for g in plan['groups'] for it in g['items']]


def plan_strings(plan: dict) -> list[str]:
    """Flat list of every text the plan draws (page numbers aside)."""
    out = [plan['mark'], plan['site'], plan['profile_text'], plan['date'], plan['count_text']]
    for g in plan['groups']:
        if g['label']:
            out.append(g['label'])
        for it in g['items']:
            out.extend(it['title_lines'])
            out.append(it['price'])
            out.extend(x for x in (it['original'], it['negotiable']) if x)
            out.extend(it['meta_lines'])
            out.extend(it['desc_lines'])
            out.append(it['url_text'])
    return out


# ── Drawing ───────────────────────────────────────────────────────────────────
def _fit(w: float, h: float, box_w: float, box_h: float) -> tuple[float, float]:
    """Largest size inside the box with the photo's own aspect."""
    s = min(box_w / w, box_h / h)
    return w * s, h * s


class _Doc(FPDF):
    def __init__(self, plan: dict, total_pages: int | None = None):
        super().__init__(orientation='portrait', unit='pt', format='letter')
        self.plan = plan
        # None = the measuring pass: same layout, no photos embedded, no footer.
        self.total_pages = total_pages
        self.set_auto_page_break(False)
        self.set_margins(MARGIN_X, TOP, MARGIN_X)
        self.add_font('noto', fname=str(FONT_PATH))
        self.set_title('Arch Bay')
        self.set_creator('Arch Bay')
        self.y_cur = 0.0
        self._placeholder_png = None

    # text helpers: (x, top of the line box) in, baseline handled here
    def put(self, x, top, text, size, color=INK, *, lh=None, bold=False, align='L', link=None):
        if not text:
            return 0.0
        self.set_font('noto', size=size)
        self.set_text_color(*color)
        w = self.get_string_width(text)
        if align == 'R':
            x -= w
        lh = lh or size * 1.5
        base = top + lh / 2 + size * 0.34
        if bold:   # the face has one weight; a hairline stroke stands in for bold
            self.set_draw_color(*color)
            with self.local_context(text_mode='FILL_STROKE', line_width=size * 0.028):
                self.text(x, base, text)
        else:
            self.text(x, base, text)
        if link:
            self.link(x, top, w, lh, link)
        return w

    def rule(self, y, color=RULE, width=0.75):
        self.set_draw_color(*color)
        self.set_line_width(width)
        self.line(MARGIN_X, y, PAGE_W - MARGIN_X, y)

    def new_page(self):
        p = self.plan
        self.add_page()
        y = TOP
        if self.page_no() == 1:
            self.put(MARGIN_X, y, p['mark'], F_MARK, bold=True, lh=28)
            self.put(PAGE_W - MARGIN_X, y + 2, p['date'], F_BODY, MUTED, lh=24, align='R')
            y += 30
            self.put(MARGIN_X, y, p['profile_text'], F_BODY, LINK, lh=LH_BODY, link=p['profile_url'])
            self.put(PAGE_W - MARGIN_X, y, p['count_text'], F_BODY, MUTED, lh=LH_BODY, align='R')
            y += LH_BODY + 8
            self.rule(y, HEADER_RULE, 1)
            y += 16
        else:
            w = self.put(MARGIN_X, y, p['mark'], F_HEAD, MUTED, lh=14, bold=True)
            self.put(MARGIN_X + w + 8, y, p['profile_text'], F_HEAD, MUTED, lh=14, link=p['profile_url'])
            self.put(PAGE_W - MARGIN_X, y, p['date'], F_HEAD, MUTED, lh=14, align='R')
            y += 20
            self.rule(y, HEADER_RULE)
            y += 14
        self.y_cur = y
        if self.total_pages:
            fy = PAGE_H - BOTTOM + 14
            self.rule(fy, RULE)
            self.put(MARGIN_X, fy + 6, p['site'], F_HEAD, MUTED, lh=14, link=ORIGIN)
            label = LABELS[p['lang']]['page'].format(n=self.page_no(), total=self.total_pages)
            self.put(PAGE_W - MARGIN_X, fy + 6, label, F_HEAD, MUTED, lh=14, align='R')

    def room(self) -> float:
        return BODY_BOTTOM - self.y_cur

    def page_room(self) -> float:
        """Room on a fresh continuation page."""
        return BODY_BOTTOM - (TOP + 34)

    def photo(self, photo, x, y, box_w, box_h) -> float:
        """Draw one photo top-left in its box, whole; returns the height used."""
        if self.total_pages is None:           # measuring pass: the size is all that matters
            return min(box_w, box_h) if photo is None else _fit(photo[1], photo[2], box_w, box_h)[1]
        if photo is None:
            if self._placeholder_png is None:
                buf = io.BytesIO()
                _placeholder(432).save(buf, format='PNG')
                self._placeholder_png = buf.getvalue()
            side = min(box_w, box_h)
            self.image(io.BytesIO(self._placeholder_png), x, y, side, side)
            return side
        data, w, h = photo
        dw, dh = _fit(w, h, box_w, box_h)
        self.image(io.BytesIO(data), x, y, dw, dh)
        return dh


def _photo_col_height(item: dict, photos: dict) -> float:
    urls = item['photos']
    if not urls:
        return 0.0
    first = photos.get(urls[0])
    h = _fit(first[1], first[2], PHOTO_W, PHOTO_W)[1] if first else PHOTO_W
    rest = urls[1:]
    if rest:
        rows = [rest[i:i + 2] for i in range(0, len(rest), 2)]
        for row in rows:
            rh = max((_fit(photos[u][1], photos[u][2], SMALL_W, SMALL_W)[1] if photos.get(u) else SMALL_W) for u in row)
            h += PHOTO_GAP + rh
    return h


def _text_col_height(item: dict) -> float:
    return (len(item['title_lines']) * LH_TITLE + 2 + LH_PRICE + 4
            + len(item['meta_lines']) * LH_BODY + 4 + LH_BODY)


def _head_height(item: dict, photos: dict) -> float:
    return max(_photo_col_height(item, photos), _text_col_height(item))


def _item_height(item: dict, photos: dict) -> float:
    desc = len(item['desc_lines'])
    return _head_height(item, photos) + (10 + desc * LH_BODY if desc else 0)


def _draw_item(doc: _Doc, item: dict, photos: dict):
    head_h = _head_height(item, photos)
    total = _item_height(item, photos)
    desc = item['desc_lines']
    if total > doc.room():
        # A listing stays on one page when it can. It is split, with its name
        # repeated on the next page, only when it is longer than a page, or
        # when it is description-heavy and moving it whole would leave half
        # a page empty.
        start_here = head_h + 10 + SPLIT_MIN_LINES * LH_BODY <= doc.room()
        long_desc = len(desc) >= 2 * SPLIT_MIN_LINES
        if total <= doc.page_room():
            if not (start_here and long_desc and doc.room() >= doc.page_room() * 0.3):
                doc.new_page()
        elif not start_here:
            doc.new_page()
    top = doc.y_cur
    x = MARGIN_X
    urls = item['photos']
    if urls:
        y = top
        y += doc.photo(photos.get(urls[0]), x, y, PHOTO_W, PHOTO_W)
        rest = urls[1:]
        for i in range(0, len(rest), 2):
            y += PHOTO_GAP
            row = rest[i:i + 2]
            rh = 0.0
            for j, u in enumerate(row):
                rh = max(rh, doc.photo(photos.get(u), x + j * (SMALL_W + PHOTO_GAP), y, SMALL_W, SMALL_W))
            y += rh
        x += PHOTO_W + COL_GAP

    y = top
    for line in item['title_lines']:
        doc.put(x, y, line, F_TITLE, INK, lh=LH_TITLE, bold=True)
        y += LH_TITLE
    y += 2
    px = x + doc.put(x, y, item['price'], F_PRICE, PRICE, lh=LH_PRICE, bold=True) + 8
    if item['original']:
        w = doc.put(px, y + 2, item['original'], F_BODY, MUTED, lh=LH_PRICE - 2)
        mid = y + 2 + (LH_PRICE - 2) / 2 + 0.5
        doc.set_draw_color(*MUTED)
        doc.set_line_width(0.7)
        doc.line(px, mid, px + w, mid)
        px += w + 10
    if item['negotiable']:
        doc.put(px, y + 2, item['negotiable'], F_BODY, META, lh=LH_PRICE - 2)
    y += LH_PRICE + 4
    for line in item['meta_lines']:
        doc.put(x, y, line, F_BODY, META, lh=LH_BODY)
        y += LH_BODY
    y += 4
    w = doc.put(x, y, item['url_text'], F_BODY, LINK, lh=LH_BODY, link=item['url'])
    doc.set_draw_color(*LINK)
    doc.set_line_width(0.5)
    doc.line(x, y + LH_BODY - 2.5, x + w, y + LH_BODY - 2.5)

    doc.y_cur = top + head_h
    if desc:
        doc.y_cur += 10
        for n, line in enumerate(desc):
            left = len(desc) - n
            # Break early rather than strand a few last lines on the next page.
            early = left == SPLIT_MIN_LINES and doc.y_cur + left * LH_BODY > BODY_BOTTOM and n >= SPLIT_MIN_LINES
            if early or doc.y_cur + LH_BODY > BODY_BOTTOM:
                doc.new_page()
                # A description that runs over names its listing again.
                if item['cont_line']:
                    doc.put(MARGIN_X, doc.y_cur, item['cont_line'], F_BODY, MUTED, lh=LH_BODY, bold=True)
                    doc.y_cur += LH_BODY + 4
            doc.put(MARGIN_X, doc.y_cur, line, F_BODY, INK, lh=LH_BODY)
            doc.y_cur += LH_BODY


def _layout(plan: dict, photos: dict, total_pages: int | None) -> _Doc:
    doc = _Doc(plan, total_pages)
    doc.new_page()
    for g in plan['groups']:
        items = g['items']
        if g['label'] and items:
            need = 30 + min(_item_height(items[0], photos), doc.page_room() - 30)
            if need > doc.room():
                doc.new_page()                  # a heading never sits alone at the foot of a page
            doc.put(MARGIN_X, doc.y_cur, g['label'], F_GROUP, INK, lh=20, bold=True)
            doc.y_cur += 30
        for i, item in enumerate(items):
            _draw_item(doc, item, photos)
            last = i == len(items) - 1
            if doc.room() > 2 * ITEM_GAP + 40:
                doc.y_cur += ITEM_GAP
                if not last:
                    doc.rule(doc.y_cur)
                doc.y_cur += ITEM_GAP
            else:
                doc.y_cur = BODY_BOTTOM         # no room for another block: next one opens a page
    return doc


def build_pdf(plan: dict, photos: dict) -> tuple[bytes, int]:
    """(PDF bytes, page count). `photos` maps URL → (JPEG bytes, w, h) or None.
    Laid out twice: once without photos to learn the page count the footer
    prints ("Page 2 of 7"), then for real."""
    total = _layout(plan, photos, None).page_no()
    return bytes(_layout(plan, photos, total).output()), total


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
               fetch=None, date: str | None = None, deadline: float | None = None) -> dict:
    """Fetch the photos (one pass, one deadline) and build the file.
    `fetch(url, edge, quality) -> (jpeg, w, h) | None` is injectable so tests
    never touch the network; None means the module's fetch_photo. `complete`
    is False when a photo was still downloading at the deadline. `missing`
    counts the photos that are not in the file (failed or late); each one is
    logged with its listing. A listing whose first photo is missing shows its
    next one in the large box; the grey tile is only for a listing none of
    whose photos could be loaded."""
    limit = FETCH_DEADLINE if deadline is None else deadline
    started = time.monotonic()
    if fetch is None:                      # resolved now, so a test's patch is seen
        fetch = partial(fetch_photo, deadline_at=started + limit)
    plan = pdf_plan(listings, username, lang, categories, date or _date.today().isoformat())
    items = plan_items(plan)
    firsts = [it['photos'][0] for it in items if it['photos']]
    rests = [u for it in items for u in it['photos'][1:]]
    edge, small_edge, quality = photo_spec(len(firsts), len(rests))
    # First photos go to the front of the queue. They used to sit behind every
    # second and third photo, so when the deadline cut a cold export short it
    # was the main photos that were lost (7 of 15 listings on 2026-12-24).
    edges = {u: edge for u in firsts}
    edges.update({u: small_edge for u in rests if u not in edges})   # used both ways: the larger size
    photos, pending = export_collection._fetch_all(
        list(edges), lambda u: fetch(u, edges[u], quality), limit)
    missing = 0
    for it in items:
        for u in it['photos']:
            if photos.get(u) is None:
                missing += 1
                export_card.log_missing_photo('pdf', it['id'], u, pending_after=time.monotonic() - started)
        loaded = [u for u in it['photos'] if photos.get(u) is not None]
        if loaded:
            it['photos'] = loaded          # the next photo that did load takes the large box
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


def cache_key(username: str, lang: str, listings: list[dict], date: str = '', ids=None) -> str:
    """User + language + day + the chosen ids + listing revision (ids,
    updated_at, photo URLs; see export_card.listing_revision)."""
    picked = hashlib.sha1(','.join(sorted(str(i) for i in ids)).encode()).hexdigest()[:12] if ids else 'all'
    return f"{username}|{'zh' if lang == 'zh' else 'en'}|{date}|{picked}|{listing_revision(listings)}"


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
               date: str | None = None, ids=None, now=time.monotonic) -> dict:
    """render_pdf behind a 60-second memory cache with a total size cap, one
    render at a time per user: a second tap waits for the first and is then
    served from the cache. A file in which a photo missed the deadline is
    returned but not cached; by the next request that photo is in the photo
    cache and the file should show it."""
    date = date or _date.today().isoformat()
    key = cache_key(username, lang, listings, date, ids)
    hit = _cache_get(key, now())
    if hit:
        return hit
    with _cache_lock:
        lock = _user_locks.setdefault(username, threading.Lock())
    with lock:
        hit = _cache_get(key, now())
        if hit:
            return hit
        result = render_pdf(listings, username, lang, categories, date=date)
        if result['complete'] and not result.get('missing'):
            _cache_put(key, now(), result)
        return result
