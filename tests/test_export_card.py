"""Run: /opt/homebrew/bin/python3.11 -m pytest tests/test_export_card.py -v

GET /api/market/export-card.png — the server-drawn share card:

- 401 without a session;
- image/png, 840 px wide, taller than the header alone, for a seller with
  active listings; `?lang=` picks the wording, bad values fall back;
- only status='active' rows reach the renderer (sold / paused / reserved /
  removed are filtered in the controller, checked against a mocked db);
- 400 with NO_ACTIVE_LISTINGS when nothing is active;
- the cache key changes with user, language and listing revision (id,
  updated_at, photo URLs) and a hit inside 60 s skips the renderer;
- the renderer itself: wraps CJK and Latin, ellipsises, draws a placeholder
  when a photo fetch fails, never touches the network under test.

Same harness as test_market_i18n: in-memory DB, route functions lifted out
of the controller source so importing never bootstraps the on-disk store.
"""
import ast
import io
import time
from functools import wraps
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from flask import Blueprint, Flask, Response, jsonify, request, session
from PIL import Image
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from Backend.Controller import market_db as db, moderation_db
from Backend.Service.visibility import exclude_for
from Backend.Service import export_card


ROOT = Path(__file__).resolve().parents[1] / 'Backend' / 'Controller'


def _lift(filename, names, scope):
    tree = ast.parse((ROOT / filename).read_text())
    for name in names:
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
        exec(compile(ast.Module(body=[node], type_ignores=[]), filename, 'exec'), scope)


def _tile(url):
    """Stand-in for fetch_thumbnail: a flat tile, or None for a 'broken' URL."""
    if 'broken' in url:
        return None
    return Image.new('RGB', (export_card.THUMB, export_card.THUMB), (120, 140, 160))


def _listing(i, status='active', **over):
    d = dict(id=f'l{i}', title=f'Lamp {i} 台灯', description='Warm light 暖光', price=12.0, original_price=30.0,
             category='furniture', condition='used_6m', status=status, seller_username='seller',
             pickup_available=True, delivery_available=True, delivery_fee=5.0,
             images=[{'id': i, 'url': f'https://r2.test/{i}.jpg', 'order': 0}], updated_at='2026-12-07T00:00:00')
    d.update(over)
    return d


class RouteCase(unittest.TestCase):
    def setUp(self):
        self.engine = create_engine('sqlite:///:memory:')
        db.Base.metadata.create_all(self.engine)
        moderation_db.Base.metadata.create_all(self.engine)
        self.sessions = sessionmaker(bind=self.engine)
        moderation_patcher = patch.object(moderation_db, 'Session', self.sessions)
        moderation_patcher.start()
        self.addCleanup(moderation_patcher.stop)
        self.patcher = patch.object(db, 'Session', self.sessions)
        self.patcher.start()
        self.addCleanup(self.patcher.stop)
        self.addCleanup(self.engine.dispose)
        db.db_create_user('seller', 'secret-password', 'user', email='s@example.test', display_name='Seller')
        db.upsert_category('furniture', 'Furniture', 0, True, 'fa-couch', '家具')
        self.users = {'seller': {**db.db_get_user('seller'), 'lang': 'zh'}}
        manager = SimpleNamespace(validate_session=lambda token: self.users.get(token))
        scope = dict(__name__='Backend.Controller.export_test_routes', __package__='Backend.Controller',
                     wraps=wraps, session=session, request=request, jsonify=jsonify, Response=Response,
                     user_manager=manager, market_db=db, export_card=export_card, exclude_for=exclude_for,
                     BULK_MAX_IDS=100, _chicago_today=lambda: '2026-12-24',
                     market_bp=Blueprint('test_market', __name__, url_prefix='/api/market'))
        _lift('auth_controller.py', ['login_required'], scope)
        _lift('market_controller.py', ['_exclusion', '_visible', '_err', '_export_selection', '_export_lang', 'export_card_png'], scope)
        app = Flask(__name__)
        app.secret_key = 'test-only'
        app.register_blueprint(scope['market_bp'])
        self.client = app.test_client()
        # Never fetch, never serve a card drawn by another test.
        self.fetch_patch = patch.object(export_card, 'fetch_thumbnail', _tile)
        self.fetch_patch.start()
        self.addCleanup(self.fetch_patch.stop)
        export_card._png_cache.clear()
        self.addCleanup(export_card._png_cache.clear)

    def login(self):
        with self.client.session_transaction() as s:
            s['session_token'] = 'seller'

    def test_requires_login(self):
        r = self.client.get('/api/market/export-card.png')
        self.assertEqual(r.status_code, 401)
        self.assertEqual(r.get_json()['code'], 'LOGIN_REQUIRED')

    def test_png_dimensions_and_type(self):
        for i in range(3):
            db.create_listing('seller', f'Lamp {i}', 'Warm light 暖光', 12.0, 'furniture', 'dm',
                              original_price=30.0, condition='used_6m')
        self.login()
        r = self.client.get('/api/market/export-card.png?lang=en')
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.mimetype, 'image/png')
        self.assertEqual(r.headers['Cache-Control'], 'private, no-store')
        img = Image.open(io.BytesIO(r.data))
        self.assertEqual(img.format, 'PNG')
        self.assertEqual(img.width, 840)
        # Header + three rows: well over one row's worth of height.
        self.assertGreater(img.height, 3 * export_card.THUMB)

    def test_only_active_listings_reach_the_renderer(self):
        rows = [_listing(1), _listing(2, 'sold'), _listing(3, 'paused'), _listing(4, 'reserved'),
                _listing(5, 'removed'), _listing(6)]
        seen = {}

        def fake_render(listings, username, lang, categories=None):
            seen.update(ids=[l['id'] for l in listings], username=username, lang=lang, cats=categories)
            return b'\x89PNG\r\n\x1a\n'
        self.login()
        with patch.object(db, 'get_my_listings', return_value=rows), \
             patch.object(export_card, 'export_card_png', side_effect=fake_render):
            r = self.client.get('/api/market/export-card.png?lang=zh')
        self.assertEqual(r.status_code, 200)
        self.assertEqual(seen['ids'], ['l1', 'l6'])
        self.assertEqual((seen['username'], seen['lang']), ('seller', 'zh'))
        self.assertEqual(seen['cats']['furniture']['label_zh'], '家具')

    def test_ids_narrow_the_card_to_own_active_listings(self):
        rows = [_listing(1), _listing(2, 'sold'), _listing(3), _listing(4)]
        seen = []

        def fake_render(listings, username, lang, categories=None):
            seen.append([l['id'] for l in listings])
            return b'\x89PNG\r\n\x1a\n'
        self.login()
        with patch.object(db, 'get_my_listings', return_value=rows), \
             patch.object(export_card, 'export_card_png', side_effect=fake_render):
            # l2 is sold, l99 is not this seller's (or does not exist): both ignored.
            r = self.client.get('/api/market/export-card.png?ids=l3,l2,l99,l1')
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.headers['X-Export-Count'], '2')
            self.assertIn('arch-bay-listings-2026-12-24.png', r.headers['Content-Disposition'])
            none = self.client.get('/api/market/export-card.png?ids=l2,l99')
            many = self.client.get('/api/market/export-card.png?ids=' + ','.join(f'x{i}' for i in range(101)))
            self.client.get('/api/market/export-card.png')
        self.assertEqual(seen, [['l1', 'l3'], ['l1', 'l3', 'l4']])
        self.assertEqual((none.status_code, none.get_json()['code']), (400, 'NO_ACTIVE_LISTINGS'))
        self.assertEqual((many.status_code, many.get_json()['code']), (400, 'BULK_TOO_MANY'))

    def test_lang_defaults_to_user_setting_and_rejects_junk(self):
        seen = []

        def fake_render(listings, username, lang, categories=None):
            seen.append(lang)
            return b'\x89PNG\r\n\x1a\n'
        self.login()
        with patch.object(db, 'get_my_listings', return_value=[_listing(1)]), \
             patch.object(export_card, 'export_card_png', side_effect=fake_render):
            self.client.get('/api/market/export-card.png')            # user.lang = zh
            self.client.get('/api/market/export-card.png?lang=fr')    # junk → en
            self.client.get('/api/market/export-card.png?lang=en')
        self.assertEqual(seen, ['zh', 'en', 'en'])

    def test_400_when_nothing_is_active(self):
        self.login()
        with patch.object(db, 'get_my_listings', return_value=[_listing(1, 'sold'), _listing(2, 'paused')]):
            r = self.client.get('/api/market/export-card.png')
        self.assertEqual(r.status_code, 400)
        self.assertEqual(r.get_json()['code'], 'NO_ACTIVE_LISTINGS')


class CacheKeyTest(unittest.TestCase):
    def setUp(self):
        export_card._png_cache.clear()
        self.addCleanup(export_card._png_cache.clear)

    def test_key_covers_user_lang_and_revision(self):
        base = [_listing(1), _listing(2)]
        k = export_card.cache_key('seller', 'zh', base)
        self.assertEqual(k, export_card.cache_key('seller', 'zh', [_listing(1), _listing(2)]), 'deterministic')
        self.assertNotEqual(k, export_card.cache_key('other', 'zh', base), 'user')
        self.assertNotEqual(k, export_card.cache_key('seller', 'en', base), 'language')
        self.assertNotEqual(k, export_card.cache_key('seller', 'zh', [_listing(1)]), 'listing removed')
        self.assertNotEqual(k, export_card.cache_key('seller', 'zh', [_listing(2), _listing(1)]), 'order')
        self.assertNotEqual(k, export_card.cache_key('seller', 'zh', [_listing(1, updated_at='2026-12-08T00:00:00'), _listing(2)]),
                            'edited (updated_at)')
        self.assertNotEqual(k, export_card.cache_key('seller', 'zh', [_listing(1, images=[{'url': 'https://r2.test/new.jpg'}]), _listing(2)]),
                            'photos changed')
        self.assertEqual(export_card.cache_key('seller', 'fr', base), export_card.cache_key('seller', 'en', base),
                         'unknown language normalises to en')

    def test_hit_within_60s_skips_render_and_expires_after(self):
        clock = [1000.0]
        calls = []

        def fake_render(listings, username, lang, categories):
            calls.append(lang)
            return b'png-' + lang.encode()
        with patch.object(export_card, 'render_card', side_effect=fake_render):
            a = export_card.export_card_png([_listing(1)], 'seller', 'zh', {}, now=lambda: clock[0])
            b = export_card.export_card_png([_listing(1)], 'seller', 'zh', {}, now=lambda: clock[0])
            c = export_card.export_card_png([_listing(1)], 'seller', 'en', {}, now=lambda: clock[0])
            clock[0] += 59
            export_card.export_card_png([_listing(1)], 'seller', 'zh', {}, now=lambda: clock[0])
            clock[0] += 2
            d = export_card.export_card_png([_listing(1)], 'seller', 'zh', {}, now=lambda: clock[0])
        self.assertEqual(a, b, 'same bytes served from cache')
        self.assertEqual(c, b'png-en')
        self.assertEqual(d, b'png-zh')
        self.assertEqual(calls, ['zh', 'en', 'zh'], 'one render per key until the 60 s TTL lapses')


class RendererTest(unittest.TestCase):
    def test_wraps_cjk_and_latin_with_ellipsis(self):
        f = export_card._font(export_card.F_TITLE)
        w = export_card.TEXT_W
        cjk = export_card.wrap_text('这是一段很长的中文标题' * 6, f, w, 2)
        self.assertEqual(len(cjk), 2)
        self.assertTrue(cjk[1].endswith('…'))
        self.assertTrue(all(f.getlength(line) <= w for line in cjk))
        latin = export_card.wrap_text('Desk lamp with a very long title that should wrap to a second line and then '
                                      'still keep going past the end of it until the renderer cuts it', f, w, 2)
        self.assertEqual(len(latin), 2)
        self.assertFalse(latin[0].endswith(' '))
        self.assertNotIn('  ', ' '.join(latin))
        self.assertTrue(latin[1].endswith('…'))
        self.assertTrue(all(f.getlength(line) <= w for line in latin))
        self.assertEqual(export_card.wrap_text('short', f, w, 2), ['short'])
        self.assertEqual(export_card.wrap_text('', f, w, 2), [])
        # A single word wider than the column is split by character, not dropped.
        word = export_card.wrap_text('x' * 120, f, w, 2)
        self.assertEqual(len(word), 2)
        self.assertTrue(word[1].endswith('…'))

    def test_long_unbroken_description_is_wrapped_in_bounded_work(self):
        """A 4,000-character description with no space used to hold the
        worker for ~35 s: the ellipsis trim measured the whole remaining text
        once per character. The work must follow the two lines drawn, not
        the length typed. Counted in characters handed to the font, so the
        check does not depend on how fast the machine is."""
        real = export_card._font(export_card.F_DESC)
        w = export_card.TEXT_W

        class Counting:
            size = real.size
            measured = 0

            def getlength(self, text):
                Counting.measured += len(text)
                return real.getlength(text)

        cases = {
            'cjk': ('这是一段很长的描述没有任何空格' * 267)[:4000],
            'latin': 'abcdefghij' * 400,
            'digits': '1234567890' * 400,
            'mixed': ('超长abc123，。' * 500)[:4000],
        }
        for name, text in cases.items():
            with self.subTest(name):
                self.assertEqual(len(text), 4000)
                Counting.measured = 0
                started = time.perf_counter()
                lines = export_card.wrap_text(text, Counting(), w, export_card.DESC_LINES)
                elapsed = time.perf_counter() - started
                self.assertEqual(len(lines), 2)
                self.assertTrue(lines[1].endswith('…'))
                self.assertTrue(all(real.getlength(line) <= w for line in lines))
                self.assertTrue(text.startswith(lines[0]), 'first line is the start of the text, nothing dropped')
                # Before the fix: ~8,000,000 characters measured per case.
                self.assertLess(Counting.measured, 40_000, f'{name}: measured {Counting.measured} characters')
                self.assertLess(elapsed, 2.0, f'{name}: {elapsed:.2f} s')

    def test_zero_width_marks_cannot_grow_a_line_without_bound(self):
        """Six combining marks in the font are zero wide (U+302A-302D, U+3099,
        U+309A) and each is its own wrap unit, so a line of them never fills
        the column: 4,000 of them took 17 s. A line is capped at one
        character per pixel of the column."""
        real = export_card._font(export_card.F_DESC)
        w = export_card.TEXT_W
        measured = [0]

        class Counting:
            size = real.size

            def getlength(self, text):
                measured[0] += len(text)
                return real.getlength(text)

        for ch in ('\u3099', '\u302a'):
            with self.subTest(ch=hex(ord(ch))):
                measured[0] = 0
                lines = export_card.wrap_text(ch * 4000, Counting(), w, export_card.DESC_LINES)
                self.assertEqual(len(lines), 2)
                self.assertTrue(lines[1].endswith('…'))
                self.assertTrue(all(len(line) <= w + 1 for line in lines))
                # Without the cap: ~8,000,000 characters measured.
                self.assertLess(measured[0], 800_000, f'measured {measured[0]} characters')

    def test_bounded_wrap_gives_the_same_lines_as_the_old_trim(self):
        """The faster search must not move a single line break: compare with
        the one-character-at-a-time rule the card shipped with."""
        f = export_card._font(export_card.F_DESC)
        w = export_card.TEXT_W

        def old_ellipsize(line):
            line = line.rstrip()
            while line and f.getlength(line + '…') > w:
                line = line[:-1].rstrip()
            return line + '…'

        def old_wrap(text, max_lines):
            text = export_card.clean_text(text)
            if not text:
                return []
            lines, cur = [], ''
            units = export_card._units(text)
            i = 0
            while i < len(units):
                u = units[i]
                if f.getlength(cur + u.rstrip()) <= w:
                    cur += u
                    i += 1
                    continue
                if not cur:
                    head = ''
                    for ch in u:
                        if f.getlength(head + ch) > w:
                            break
                        head += ch
                    head = head or u[0]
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
                        lines[-1] = old_ellipsize(lines[-1] + ' ' + rest if lines[-1] else rest)
                    return lines
            if cur.strip():
                lines.append(cur.rstrip())
            return lines[:max_lines]

        samples = [
            '好' * 300, 'x' * 300, 'iiii' * 100, 'WWWW' * 80, '超长abc123，。' * 40,
            'Solid oak desk, barely used. ' * 12, 'word ' * 90, 'a' * 37 + ' ' + 'b' * 200,
            '短', 'one line only', '两行刚好' * 9, 'https://example.com/' + 'path/' * 60,
            '空 格 很 多 ' * 40, 'trailing spaces then long' + ' ' * 3 + 'z' * 150,
        ]
        for text in samples:
            for max_lines in (1, 2, 3):
                with self.subTest(text=text[:16], max_lines=max_lines):
                    self.assertEqual(export_card.wrap_text(text, f, w, max_lines), old_wrap(text, max_lines))

    def test_card_with_a_4000_character_description_renders_quickly(self):
        long_one = _listing(1)
        long_one['description'] = ('没有空格的超长描述' * 445)[:4000]
        started = time.perf_counter()
        png = export_card.render_card([long_one, _listing(2)], 'seller', 'zh', {}, fetch=lambda url: None)
        elapsed = time.perf_counter() - started
        self.assertEqual(Image.open(io.BytesIO(png)).width, export_card.WIDTH)
        self.assertLess(elapsed, 3.0, f'card took {elapsed:.2f} s')

    def test_clean_text_drops_emoji_and_newlines(self):
        self.assertEqual(export_card.clean_text('a\nb\t c 📚 d‍'), 'a b c d')
        self.assertEqual(export_card.clean_text(None), '')

    def test_delivery_wording(self):
        both = dict(pickup_available=True, delivery_available=True, delivery_fee=5)
        free = dict(pickup_available=False, delivery_available=True, delivery_fee=None)
        pick = dict(pickup_available=True, delivery_available=False)
        self.assertEqual(export_card.delivery_text(both, 'zh'), '可自提 · 配送费 $5.00')
        self.assertEqual(export_card.delivery_text(free, 'zh'), '可免费配送')
        self.assertEqual(export_card.delivery_text(pick, 'zh'), '可自提')
        self.assertEqual(export_card.delivery_text(both, 'en'), 'Pickup · Delivery $5.00')
        self.assertEqual(export_card.delivery_text(free, 'en'), 'Free delivery')
        self.assertEqual(export_card.delivery_text(pick, 'en'), 'Pickup')
        legacy = dict(delivery_type='both', delivery_fee=0)
        self.assertEqual(export_card.delivery_text(legacy, 'en'), 'Pickup · Free delivery')

    def test_render_uses_placeholder_when_fetch_fails_and_badge_for_extra_photos(self):
        # Both photos fail: only then is the grey tile drawn (a second photo that loads
        # stands in for the cover, see tests/test_export_photos.py).
        rows = [_listing(1, images=[{'url': 'https://r2.test/broken.jpg'}, {'url': 'https://r2.test/broken-2.jpg'}]),
                _listing(2, images=[])]
        png = export_card.render_card(rows, 'seller', 'zh', {'furniture': {'label': 'Furniture', 'label_zh': '家具'}}, fetch=_tile)
        img = Image.open(io.BytesIO(png)).convert('RGB')
        self.assertEqual(img.width, 840)
        # First thumbnail: the placeholder tile, not the blue-grey fetched tile.
        x, y = export_card.PAD_X + 10, export_card.PAD_Y + 10
        header = export_card.PAD_Y + int(export_card.F_WORDMARK * 1.2) + 4 * export_card.SCALE \
            + int(export_card.F_URL * 1.3) + 12 * export_card.SCALE + 2 + 16 * export_card.SCALE
        top = header + export_card.ROW_PAD
        self.assertEqual(img.getpixel((export_card.PAD_X + 10, top + 10)), export_card.THUMB_BG)
        # Badge "+1" sits in the thumbnail's bottom-right corner: dark pixels there.
        bx = export_card.PAD_X + export_card.THUMB - 4 * export_card.SCALE - 6
        by = top + export_card.THUMB - 4 * export_card.SCALE - 6
        r, g, b = img.getpixel((bx, by))
        self.assertLess(r + g + b, 3 * 120, 'badge pixel is dark')

    def test_render_with_real_fetch_never_hits_network_in_tests(self):
        with patch.object(export_card, '_fetch_bytes', side_effect=OSError('no network')):
            png = export_card.render_card([_listing(1)], 'seller', 'en', {})
        self.assertTrue(png.startswith(b'\x89PNG'))


if __name__ == '__main__':
    unittest.main()
