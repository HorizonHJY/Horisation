"""Run: python -m pytest tests/test_export_pdf.py -v

GET /api/market/export-listings.pdf, the server-built catalogue of a
seller's active listings (Backend/Service/export_pdf.py):

- 401 without a session; 400 NO_ACTIVE_LISTINGS when nothing is active;
- application/pdf, private no-store, Chicago-dated filename, page / count headers;
- only the caller's own status='active' rows reach the builder; `?ids=`
  narrows them (someone else's id, a sold id and an unknown id are ignored;
  part and all of the selection; more than 100 ids refused);
- the text is real text: the whole title and a long description with its
  line breaks come back out of the file (pypdfium2, Chrome's PDF engine), in
  Chinese and English;
- nothing private goes in: contact, phone, address, real name, views,
  reserved-for (checked on every string the plan draws and on the file);
- 1 / 20 / 100 listings; 0 and 3 photos, a broken photo, an EXIF-rotated one;
- a photo that outlives the deadline becomes a placeholder, on time, and that
  file is not cached; a complete one is cached per user / language / ids;
- photos shrink as the count grows so 100 listings stay under 10 MB.

Same harness as test_export_card: in-memory DB, route functions lifted out
of the controller source. No test touches the network.
"""
import ast
import io
import re
import threading
import time
from functools import wraps
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pytest
from flask import Blueprint, Flask, Response, jsonify, request, session
from PIL import Image
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from Backend.Controller import market_db as db, moderation_db
from Backend.Service.visibility import exclude_for
from Backend.Service import export_card, export_pdf
X = export_pdf

ROOT = Path(__file__).resolve().parents[1] / 'Backend' / 'Controller'
CATS = {'furniture': {'label': 'Furniture', 'label_zh': '家具', 'order': 1},
        'books': {'label': 'Books', 'label_zh': '书籍', 'order': 2}}
LONG = ('九成新的宜家书桌，桌面 120×60 厘米。\n\nMoving out, pickup preferred. '
        + 'There is one small scratch on the top; it does not affect use. ' * 30
        + '\n尺寸：120 x 60 x 74 cm\nLast line of the description.')
TITLE = '宜家书桌 IKEA LINNMON desk 120×60，带抽屉，九成新，自提优先 and a long English tail that must wrap to a second line'
PRIVATE = ['secret_wechat_id', '314-555-0100', '12 Secret Street', 'Real Name Mia', 'secret_buyer', '4321']


def _lift(filename, names, scope):
    tree = ast.parse((ROOT / filename).read_text(encoding='utf-8'))
    for name in names:
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
        exec(compile(ast.Module(body=[node], type_ignores=[]), filename, 'exec'), scope)


def _jpeg(w=1600, h=1200, orientation=None):
    img = Image.new('RGB', (w, h), (120, 140, 160))
    out = io.BytesIO()
    if orientation:
        exif = img.getexif()
        exif[0x0112] = orientation
        img.save(out, 'JPEG', exif=exif)
    else:
        img.save(out, 'JPEG')
    return out.getvalue()


RAW = _jpeg()


def _photo(url, edge, quality):
    """Stand-in for fetch_photo: a real small JPEG, or None for a 'broken' URL."""
    if 'broken' in url:
        return None
    return export_pdf.compress_photo(RAW, edge, quality)


def _listing(i, status='active', photos=1, **over):
    d = dict(id=f'l{i}', title=f'Lamp {i} 台灯', description='Warm light 暖光', price=12.0, original_price=30.0,
             negotiable=True, category='furniture', condition='used_6m', status=status, seller_username='seller',
             pickup_available=True, delivery_available=True, delivery_fee=5.0,
             contact='WeChat secret_wechat_id 314-555-0100, 12 Secret Street', seller_display='Real Name Mia',
             reserved_for='secret_buyer', view_count=4321, click_count=4321,
             images=[{'id': n, 'url': f'https://r2.test/{i}-{n}.jpg', 'order': n} for n in range(photos)],
             updated_at='2026-12-24T00:00:00')
    d.update(over)
    return d


def _text(pdf: bytes) -> str:
    """The file's text as Chrome's PDF engine reads it (what a reader can
    select, copy and search)."""
    pdfium = pytest.importorskip('pypdfium2')
    doc = pdfium.PdfDocument(pdf)
    try:
        return '\n'.join(doc[i].get_textpage().get_text_range() for i in range(len(doc)))
    finally:
        doc.close()


def _squash(s: str) -> str:
    return ''.join(str(s).split())


class RouteCase(unittest.TestCase):
    def setUp(self):
        self.engine = create_engine('sqlite:///:memory:')
        db.Base.metadata.create_all(self.engine)
        moderation_db.Base.metadata.create_all(self.engine)
        self.sessions = sessionmaker(bind=self.engine)
        for mod in (moderation_db, db):
            p = patch.object(mod, 'Session', self.sessions)
            p.start()
            self.addCleanup(p.stop)
        self.addCleanup(self.engine.dispose)
        db.db_create_user('seller', 'secret-password', 'user', email='s@example.test', display_name='Seller')
        db.upsert_category('furniture', 'Furniture', 0, True, 'fa-couch', '家具')
        self.users = {'seller': {**db.db_get_user('seller'), 'lang': 'zh'}}
        manager = SimpleNamespace(validate_session=lambda token: self.users.get(token))
        scope = dict(__name__='Backend.Controller.export_pdf_test_routes', __package__='Backend.Controller',
                     wraps=wraps, session=session, request=request, jsonify=jsonify, Response=Response,
                     user_manager=manager, market_db=db, export_card=export_card, export_pdf=export_pdf,
                     exclude_for=exclude_for, BULK_MAX_IDS=100, _chicago_today=lambda: '2026-12-24',
                     market_bp=Blueprint('test_market_pdf', __name__, url_prefix='/api/market'))
        _lift('auth_controller.py', ['login_required'], scope)
        _lift('market_controller.py', ['_exclusion', '_visible', '_err', '_export_selection', '_export_lang',
                                       'export_listings_pdf'], scope)
        app = Flask(__name__)
        app.secret_key = 'test-only'
        app.register_blueprint(scope['market_bp'])
        self.client = app.test_client()
        fetch = patch.object(export_pdf, 'fetch_photo', _photo)
        fetch.start()
        self.addCleanup(fetch.stop)
        export_pdf._cache.clear()
        self.addCleanup(export_pdf._cache.clear)

    def login(self):
        with self.client.session_transaction() as s:
            s['session_token'] = 'seller'

    def test_requires_login(self):
        r = self.client.get('/api/market/export-listings.pdf')
        self.assertEqual(r.status_code, 401)

    def test_no_active_listings(self):
        self.login()
        with patch.object(db, 'get_my_listings', return_value=[_listing(1, 'sold'), _listing(2, 'paused')]):
            r = self.client.get('/api/market/export-listings.pdf')
        self.assertEqual((r.status_code, r.get_json()['code']), (400, 'NO_ACTIVE_LISTINGS'))

    def test_pdf_response_from_real_rows(self):
        for i in range(3):
            db.create_listing('seller', f'Lamp {i}', 'Warm light 暖光', 12.0, 'furniture', 'dm',
                              original_price=30.0, condition='used_6m')
        self.login()
        r = self.client.get('/api/market/export-listings.pdf?lang=en')
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.mimetype, 'application/pdf')
        self.assertEqual(r.headers['Cache-Control'], 'private, no-store')
        self.assertIn('filename="arch-bay-listings-2026-12-24.pdf"', r.headers['Content-Disposition'])
        self.assertEqual(r.headers['X-Export-Count'], '3')
        self.assertGreaterEqual(int(r.headers['X-Export-Pages']), 1)
        self.assertTrue(r.data.startswith(b'%PDF-'))
        text = _text(r.data)
        for needle in ('Lamp 0', 'Lamp 2', '$12.00', '$30.00', 'Furniture', '3 listings', 'horizonyhj.com/u/seller'):
            self.assertIn(needle, text)

    def test_only_own_active_listings_and_ids(self):
        rows = [_listing(1), _listing(2, 'sold'), _listing(3, 'paused'), _listing(4, 'reserved'),
                _listing(5, 'removed'), _listing(6), _listing(7)]
        seen = []

        def fake(listings, username, lang, categories=None, *, date=None, ids=None):
            seen.append(([l['id'] for l in listings], username, lang, date, ids))
            return {'pdf': b'%PDF-1.4', 'pages': 1, 'count': len(listings), 'complete': True}
        self.login()
        with patch.object(db, 'get_my_listings', return_value=rows), \
             patch.object(export_pdf, 'export_pdf', side_effect=fake):
            self.client.get('/api/market/export-listings.pdf')                                  # everything active
            self.client.get('/api/market/export-listings.pdf?lang=en&ids=l6,l2,stranger-9,l1')  # part: sold + foreign dropped
            self.client.get('/api/market/export-listings.pdf?ids=l1,l6,l7')                     # all, by id
            none = self.client.get('/api/market/export-listings.pdf?ids=l2,stranger-9')
            empty = self.client.get('/api/market/export-listings.pdf?ids=')
            many = self.client.get('/api/market/export-listings.pdf?ids=' + ','.join(f'x{i}' for i in range(101)))
        self.assertEqual([s[0] for s in seen], [['l1', 'l6', 'l7'], ['l1', 'l6'], ['l1', 'l6', 'l7']])
        self.assertEqual(seen[0][1:], ('seller', 'zh', '2026-12-24', None))
        self.assertEqual(seen[1][2], 'en')
        self.assertEqual(seen[1][4], ['l6', 'l2', 'stranger-9', 'l1'])
        self.assertEqual((none.status_code, none.get_json()['code']), (400, 'NO_ACTIVE_LISTINGS'))
        self.assertEqual((empty.status_code, empty.get_json()['code']), (400, 'NO_ACTIVE_LISTINGS'))
        self.assertEqual((many.status_code, many.get_json()['code']), (400, 'BULK_TOO_MANY'))

    def test_another_sellers_listing_is_never_exported(self):
        db.db_create_user('other', 'pw-pw-pw-pw', 'user', email='o@example.test', display_name='Other')
        mine = db.create_listing('seller', 'My lamp', 'Mine', 12.0, 'furniture', 'dm')
        theirs = db.create_listing('other', 'Their sofa', 'Not mine', 99.0, 'furniture', 'dm')
        self.login()
        r = self.client.get(f"/api/market/export-listings.pdf?lang=en&ids={theirs},{mine}")
        self.assertEqual(r.headers['X-Export-Count'], '1')
        text = _text(r.data)
        self.assertIn('My lamp', text)
        self.assertNotIn('Their sofa', text)
        only = self.client.get(f"/api/market/export-listings.pdf?ids={theirs}")
        self.assertEqual(only.status_code, 400)


class RenderCase(unittest.TestCase):
    def render(self, listings, lang='en', **kw):
        return export_pdf.render_pdf(listings, 'seller', lang, CATS, fetch=kw.pop('fetch', _photo),
                                     date='2026-12-24', **kw)

    def test_whole_title_and_long_description_are_real_text(self):
        for lang in ('zh', 'en'):
            r = self.render([_listing(1, title=TITLE, description=LONG, photos=3), _listing(2, photos=0)], lang)
            text = _squash(_text(r['pdf']))
            self.assertIn(_squash(TITLE), text)
            # Every sentence, across the page break (the running header, the
            # footer and the "continued" line sit between two of them). Where
            # the break falls depends on the platform's font rasteriser, so
            # count whole words, which a line or page break never cuts.
            for word in ('small', 'scratch', 'top;', 'affect'):
                self.assertEqual(text.count(word), 30, word)
            self.assertIn(_squash('九成新的宜家书桌，桌面 120×60 厘米。'), text)
            self.assertIn(_squash('Moving out, pickup preferred.'), text)
            self.assertIn(_squash('尺寸：120 x 60 x 74 cm'), text)
            self.assertIn(_squash('Last line of the description.'), text)
            self.assertGreater(r['pages'], 1)
            self.assertIn('horizonyhj.com/market/l/l1', text)
            self.assertIn(_squash('可议价' if lang == 'zh' else 'Price negotiable'), text)
            self.assertIn(_squash('配送费 $5.00' if lang == 'zh' else 'Delivery $5.00'), text)
            self.assertIn(_squash('（续）' if lang == 'zh' else '(continued)'), text)
            self.assertIn(_squash(f'第 1 / {r["pages"]} 页' if lang == 'zh' else f'Page 1 of {r["pages"]}'), text)

    def test_a_huge_description_is_cut_and_wraps_in_linear_time(self):
        import time
        huge = 'x' * 200_000                       # no spaces: the old wrap was quadratic here
        t = time.time()
        plan = X.pdf_plan([_listing(1, description=huge)], 'mia', 'en', CATS, '2026-12-24')
        self.assertLess(time.time() - t, 3.0)
        lines = plan['groups'][0]['items'][0]['desc_lines']
        self.assertEqual(lines[-1], X.LABELS['en']['more'])
        self.assertLessEqual(sum(len(l) for l in lines[:-2]), X.DESC_MAX + 1)
        many = X.pdf_plan([_listing(1, description='a\n' * 3000)], 'mia', 'en', CATS, '2026-12-24')
        lines = many['groups'][0]['items'][0]['desc_lines']
        self.assertEqual(len(lines), X.DESC_MAX_LINES + 2)
        self.assertEqual(lines[-1], X.LABELS['en']['more'])
        for line in X.wrap_paragraphs('It is good. ' * 40 + 'Pick up only.', X.F_BODY, 322):
            self.assertFalse(line.startswith(' '), repr(line))
        t = time.time()
        X.wrap_paragraphs('好' * 20_000 + ' word' * 5_000, X.F_BODY, X.CONTENT_W)
        self.assertLess(time.time() - t, 3.0)

    def test_no_line_runs_past_the_column(self):
        font = X._font(int(X.F_BODY * X._MEASURE))
        limit = X.CONTENT_W * X._MEASURE
        for text in ('。' * 300, '价格' + '！' * 200, 'good' + '.' * 60, 'https://example.test/' + 'a' * 500,
                     '九成新，自提优先。' * 40, 'Moving out, pickup preferred. ' * 30):
            lines = X.wrap_paragraphs(text, X.F_BODY, X.CONTENT_W)
            self.assertEqual(''.join(lines).replace(' ', ''), X.clean_text(text).replace(' ', ''))
            for line in lines:
                self.assertFalse(line.startswith(' '), repr(line[:20]))
                # one hanging mark at most past the measured width
                self.assertLessEqual(font.getlength(line), limit + font.getlength('。') + 1, line[:30])

    def test_oversized_photo_is_refused_and_comments_are_dropped(self):
        big = io.BytesIO()
        Image.new('L', (7000, 6000)).save(big, 'PNG')          # 42 MP, tiny file
        with self.assertRaises(ValueError):
            X.compress_photo(big.getvalue(), 1200)
        phone = io.BytesIO()
        Image.new('RGB', (8700, 5800), (120, 140, 160)).save(phone, 'JPEG', quality=60)   # 50 MP JPEG
        _, w, h = X.compress_photo(phone.getvalue(), 1200)
        self.assertEqual(max(w, h), 1200)
        src = io.BytesIO()
        Image.new('RGB', (800, 600), (10, 120, 90)).save(src, 'JPEG', comment=b'secret-note 314-555-0100')
        self.assertIn(b'secret-note', src.getvalue())
        out, _, _ = X.compress_photo(src.getvalue(), 600)
        self.assertNotIn(b'secret-note', out)

    def test_line_breaks_survive(self):
        lines = export_pdf.wrap_paragraphs('one\n\n\ntwo\r\nthree\n', 11, 500)
        self.assertEqual(lines, ['one', '', 'two', 'three'])

    def test_links_use_the_production_domain(self):
        pdf = self.render([_listing(1)])['pdf']
        uris = set(re.findall(rb'/URI \((.*?)\)', pdf))
        self.assertIn(b'https://horizonyhj.com/market/l/l1', uris)
        self.assertIn(b'https://horizonyhj.com/u/seller', uris)
        self.assertTrue(all(u.startswith(b'https://horizonyhj.com') for u in uris), uris)

    def test_nothing_private_in_plan_or_file(self):
        listings = [_listing(i, photos=i % 3) for i in range(5)]
        for lang in ('zh', 'en'):
            plan = export_pdf.pdf_plan(listings, 'seller', lang, CATS, '2026-12-24')
            drawn = '\n'.join(export_pdf.plan_strings(plan))
            text = _text(self.render(listings, lang)['pdf'])
            for secret in PRIVATE:
                self.assertNotIn(secret, drawn)
                self.assertNotIn(secret, text)

    def test_one_twenty_and_a_hundred_listings(self):
        for n in (1, 20, 100):
            rows = [_listing(i, photos=i % 4, category='books' if i % 2 else 'furniture') for i in range(n)]
            r = self.render(rows, 'zh')
            self.assertTrue(r['pdf'].startswith(b'%PDF-'))
            self.assertEqual(r['count'], n)
            self.assertTrue(r['complete'])
            self.assertLess(len(r['pdf']), export_pdf.MAX_BYTES)
            text = _squash(_text(r['pdf']))
            self.assertIn(_squash(f'共 {n} 件在售'), text)
            self.assertIn(_squash(f'Lamp {n - 1} 台灯'), text)
            if n >= export_pdf.GROUP_MIN:                  # grouped by category once there are many
                self.assertIn('家具', text)
                self.assertIn('书籍', text)

    def test_grouping_only_when_many(self):
        few = export_pdf.pdf_plan([_listing(1), _listing(2, category='books')], 'seller', 'en', CATS, 'd')
        self.assertEqual([g['label'] for g in few['groups']], [None])
        many = export_pdf.pdf_plan([_listing(i, category='books' if i % 2 else 'furniture') for i in range(10)],
                                   'seller', 'en', CATS, 'd')
        self.assertEqual([g['label'] for g in many['groups']], ['Furniture', 'Books'])
        self.assertEqual(sum(len(g['items']) for g in many['groups']), 10)

    def test_no_photo_three_photos_and_a_broken_one(self):
        rows = [_listing(1, photos=0), _listing(2, photos=3),
                _listing(3, images=[{'id': 0, 'url': 'https://r2.test/broken.jpg', 'order': 0}])]
        asked = []

        def fetch(url, edge, quality):
            asked.append((url, edge))
            return _photo(url, edge, quality)
        r = self.render(rows, fetch=fetch)
        self.assertTrue(r['complete'])                    # a failed photo is a placeholder, not a late one
        self.assertEqual(len(asked), 4)
        edges = dict(asked)
        self.assertEqual(edges['https://r2.test/2-0.jpg'], export_pdf.PHOTO_EDGE)
        self.assertEqual(edges['https://r2.test/2-1.jpg'], export_pdf.SMALL_EDGE)
        self.assertIn('Lamp 3', _text(r['pdf']))

    def test_compress_keeps_aspect_turns_upright_and_survives_png(self):
        data, w, h = export_pdf.compress_photo(_jpeg(2400, 1600), 1200)
        self.assertEqual((w, h), (1200, 800))
        self.assertEqual(Image.open(io.BytesIO(data)).format, 'JPEG')
        _, w, h = export_pdf.compress_photo(_jpeg(2400, 1600, orientation=6), 1200)   # shot sideways
        self.assertEqual((w, h), (800, 1200))
        _, w, h = export_pdf.compress_photo(_jpeg(300, 200), 1200)                    # never enlarged
        self.assertEqual((w, h), (300, 200))
        png = io.BytesIO()
        Image.new('RGBA', (400, 800), (10, 20, 30, 0)).save(png, 'PNG')
        data, w, h = export_pdf.compress_photo(png.getvalue(), 600)
        self.assertEqual((w, h), (300, 600))
        self.assertEqual(Image.open(io.BytesIO(data)).getpixel((5, 5))[:3], (255, 255, 255))
        with self.assertRaises(Exception):
            export_pdf.compress_photo(b'not an image', 600)

    def test_fetch_photo_returns_none_for_a_bad_download(self):
        export_pdf._photo_cache.clear()
        with patch.object(export_card, '_fetch_bytes', return_value=b'not an image'):
            self.assertIsNone(export_pdf.fetch_photo('https://r2.test/bad.jpg'))
        with patch.object(export_card, '_fetch_bytes', side_effect=OSError('down')):
            self.assertIsNone(export_pdf.fetch_photo('https://r2.test/down.jpg'))
        calls = []
        with patch.object(export_card, '_fetch_bytes', side_effect=lambda u, *a: calls.append(u) or RAW):
            a = export_pdf.fetch_photo('https://r2.test/ok.jpg', 600)
            b = export_pdf.fetch_photo('https://r2.test/ok.jpg', 600)
        self.assertEqual((a[1], a[2]), (600, 450))
        self.assertIs(a, b)
        self.assertEqual(len(calls), 1)                   # second read came from the photo cache
        export_pdf._photo_cache.clear()

    def test_photo_spec_shrinks_with_the_count(self):
        self.assertEqual(export_pdf.photo_spec(10, 20), (1200, 600, 80))
        edge, small, _ = export_pdf.photo_spec(100, 200)
        self.assertLess(edge, 1200)
        self.assertGreaterEqual(edge, export_pdf.MIN_EDGE)
        self.assertGreaterEqual(small, export_pdf.MIN_SMALL_EDGE)
        est = 100 * export_pdf.EST_BYTES * (edge / 1200) ** 2 + 200 * export_pdf.EST_SMALL_BYTES * (small / 600) ** 2
        self.assertLess(est, export_pdf.MAX_BYTES)

    def test_oversized_file_is_rebuilt_with_smaller_photos(self):
        with patch.object(export_pdf, 'MAX_BYTES', 60_000):
            noisy = Image.effect_noise((1600, 1200), 80).convert('RGB')
            buf = io.BytesIO()
            noisy.save(buf, 'JPEG', quality=92)
            big = self.render([_listing(1)], fetch=lambda u, e, q: export_pdf.compress_photo(buf.getvalue(), 500, q))
        self.assertIn('Lamp 1', _text(big['pdf']))
        plain = self.render([_listing(1)], fetch=lambda u, e, q: export_pdf.compress_photo(buf.getvalue(), 500, q))
        self.assertLess(len(big['pdf']), len(plain['pdf']))

    def test_slow_photo_becomes_a_placeholder_on_time(self):
        release = threading.Event()
        self.addCleanup(release.set)

        def slow(url, edge, quality):
            if url.endswith('2-0.jpg'):
                release.wait(20)
            return _photo(url, edge, quality)
        t = time.monotonic()
        r = self.render([_listing(1), _listing(2), _listing(3)], fetch=slow, deadline=0.4)
        self.assertLess(time.monotonic() - t, 5)
        self.assertFalse(r['complete'])
        self.assertIn('Lamp 2', _text(r['pdf']))           # the listing is still there, photo or not


class CacheCase(unittest.TestCase):
    def setUp(self):
        export_pdf._cache.clear()
        self.addCleanup(export_pdf._cache.clear)

    def test_key_changes_with_user_lang_day_ids_and_revision(self):
        rows = [_listing(1), _listing(2)]
        key = export_pdf.cache_key
        base = key('a', 'zh', rows, '2026-12-24', None)
        self.assertEqual(base, key('a', 'zh', rows, '2026-12-24', None))
        self.assertNotEqual(base, key('b', 'zh', rows, '2026-12-24', None))
        self.assertNotEqual(base, key('a', 'en', rows, '2026-12-24', None))
        self.assertNotEqual(base, key('a', 'zh', rows, '2026-12-25', None))
        self.assertNotEqual(base, key('a', 'zh', rows, '2026-12-24', ['l1', 'l2']))
        self.assertEqual(key('a', 'zh', rows, 'd', ['l2', 'l1']), key('a', 'zh', rows, 'd', ['l1', 'l2']))
        self.assertNotEqual(base, key('a', 'zh', [_listing(1), _listing(2, updated_at='later')], '2026-12-24', None))

    def test_complete_files_are_cached_incomplete_ones_are_not(self):
        calls = []

        def fake(listings, username, lang, categories=None, *, date=None):
            calls.append(username)
            return {'pdf': b'%PDF-x', 'pages': 1, 'count': 1, 'complete': username != 'slow'}
        clock = [0.0]
        with patch.object(export_pdf, 'render_pdf', side_effect=fake):
            for _ in range(2):
                export_pdf.export_pdf([_listing(1)], 'fast', 'zh', date='d', now=lambda: clock[0])
            for _ in range(2):
                export_pdf.export_pdf([_listing(1)], 'slow', 'zh', date='d', now=lambda: clock[0])
            clock[0] = export_pdf.PDF_TTL + 1
            export_pdf.export_pdf([_listing(1)], 'fast', 'zh', date='d', now=lambda: clock[0])
        self.assertEqual(calls, ['fast', 'slow', 'slow', 'fast'])

    def test_cache_is_capped_by_total_size(self):
        with patch.object(export_pdf, 'PDF_CACHE_BYTES', 250):
            for i in range(4):
                export_pdf._cache_put(f'k{i}', 0.0, {'pdf': b'x' * 100, 'pages': 1, 'count': 1, 'complete': True})
            self.assertEqual(list(export_pdf._cache), ['k2', 'k3'])
            export_pdf._cache_put('huge', 0.0, {'pdf': b'x' * 300, 'pages': 1, 'count': 1, 'complete': True})
            self.assertNotIn('huge', export_pdf._cache)

    def test_one_render_at_a_time_per_user(self):
        running, peak, started = [0], [0], threading.Event()

        def fake(listings, username, lang, categories=None, *, date=None):
            running[0] += 1
            peak[0] = max(peak[0], running[0])
            started.set()
            time.sleep(0.15)
            running[0] -= 1
            return {'pdf': b'%PDF-x', 'pages': 1, 'count': 1, 'complete': True}
        with patch.object(export_pdf, 'render_pdf', side_effect=fake) as render:
            threads = [threading.Thread(target=export_pdf.export_pdf, args=([_listing(1)], 'tapper', 'zh'),
                                        kwargs={'date': 'd'}) for _ in range(3)]
            for th in threads:
                th.start()
            for th in threads:
                th.join()
            self.assertEqual(peak[0], 1)
            self.assertEqual(render.call_count, 1)        # the two that waited were served from the cache


if __name__ == '__main__':
    unittest.main()
