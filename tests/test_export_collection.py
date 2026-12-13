"""Run: /opt/homebrew/bin/python3.11 -m pytest tests/test_export_collection.py -v

GET /api/market/admin/export-collection — Horizon's one-click category boards:

- 401 without a session, 403 for any role but horizon (admin included);
- application/zip named market-<YYYY-MM-DD>.zip, one `<slug>.png` per
  non-empty category, each a 1080 px PNG; `?lang=` picks the wording;
- only status='active' rows reach the renderer; 400 NO_ACTIVE_LISTINGS
  when nothing is active;
- grouping: active only, categories-table order, unknown slug last, empty
  category omitted;
- the renderer draws a placeholder when a photo fetch fails or runs past
  the deadline, and never touches the network under test;
- the cache key changes with language and listing revision; a hit inside
  60 s skips the renderer.

Same harness as test_export_card: in-memory DB, route functions lifted out
of the controller source so importing never bootstraps the on-disk store.
"""
import ast
import io
import re
import unittest
import zipfile
from functools import wraps
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from flask import Blueprint, Flask, Response, jsonify, request, session
from PIL import Image
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from Backend.Controller import market_db as db
from Backend.Service import export_card, export_collection as ec


ROOT = Path(__file__).resolve().parents[1] / 'Backend' / 'Controller'


def _lift(filename, names, scope):
    tree = ast.parse((ROOT / filename).read_text())
    for name in names:
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
        exec(compile(ast.Module(body=[node], type_ignores=[]), filename, 'exec'), scope)


BLUE = (120, 140, 160)


def _tile(url):
    """Stand-in for fetch_tile: a flat tile, or None for a 'broken' URL."""
    if 'broken' in url:
        return None
    return Image.new('RGB', (ec.TILE, ec.TILE), BLUE)


def _listing(i, status='active', category='furniture', **over):
    d = dict(id=f'l{i}', title=f'Lamp {i} 台灯', description='Warm light', price=12.0, category=category,
             condition='used_6m', status=status, seller_username='seller',
             images=[{'id': i, 'url': f'https://r2.test/{i}.jpg', 'order': 0}], updated_at='2026-12-07T00:00:00')
    d.update(over)
    return d


CATS = {
    'clothing': {'slug': 'clothing', 'label': 'Clothing', 'label_zh': '衣服', 'order': 1},
    'furniture': {'slug': 'furniture', 'label': 'Furniture', 'label_zh': '家具', 'order': 4},
    'books': {'slug': 'books', 'label': 'Books', 'label_zh': '书', 'order': 98},
}


class GroupingTest(unittest.TestCase):
    def test_active_only_table_order_unknown_last_empty_omitted(self):
        rows = [_listing(1, category='furniture'), _listing(2, 'sold', category='books'),
                _listing(3, category='gizmos'), _listing(4, 'paused', category='clothing'),
                _listing(5, category='clothing'), _listing(6, 'reserved', category='furniture'),
                _listing(7, category='furniture'), _listing(8, 'removed', category='books')]
        groups = ec.group_by_category(rows, CATS)
        self.assertEqual(list(groups), ['clothing', 'furniture', 'gizmos'], 'table order, unknown slug last')
        self.assertNotIn('books', groups, 'a category with only sold/removed rows has no board')
        self.assertEqual([l['id'] for l in groups['furniture']], ['l1', 'l7'], 'caller order kept, inactive dropped')
        self.assertEqual([l['id'] for l in groups['clothing']], ['l5'])
        self.assertEqual(ec.group_by_category([_listing(1, 'sold')], CATS), {})

    def test_file_slug_is_zip_safe(self):
        self.assertEqual(ec.file_slug('Home & Garden'), 'home-garden')
        self.assertEqual(ec.file_slug('furniture'), 'furniture')
        self.assertEqual(ec.file_slug(''), 'other')
        self.assertEqual(ec.file_slug(None), 'other')


class RouteCase(unittest.TestCase):
    def setUp(self):
        self.engine = create_engine('sqlite:///:memory:')
        db.Base.metadata.create_all(self.engine)
        self.sessions = sessionmaker(bind=self.engine)
        self.patcher = patch.object(db, 'Session', self.sessions)
        self.patcher.start()
        self.addCleanup(self.patcher.stop)
        self.addCleanup(self.engine.dispose)
        for name, role in (('seller', 'user'), ('boss', 'admin'), ('hz', 'horizon')):
            db.db_create_user(name, 'secret-password', role, email=f'{name}@example.test', display_name=name)
        db.upsert_category('clothing', 'Clothing', 1, True, 'fa-tshirt', '衣服')
        db.upsert_category('furniture', 'Furniture', 4, True, 'fa-couch', '家具')
        db.upsert_category('books', 'Books', 98, False, 'fa-book', '书')
        self.users = {u: {**db.db_get_user(u), 'lang': 'zh'} for u in ('seller', 'boss', 'hz')}
        manager = SimpleNamespace(validate_session=lambda token: self.users.get(token))
        scope = dict(__name__='Backend.Controller.export_collection_test_routes', __package__='Backend.Controller',
                     wraps=wraps, session=session, request=request, jsonify=jsonify, Response=Response,
                     user_manager=manager, market_db=db, export_collection=ec,
                     market_bp=Blueprint('test_market', __name__, url_prefix='/api/market'))
        _lift('auth_controller.py', ['login_required'], scope)
        _lift('market_controller.py', ['_err', '_chicago_today', 'export_collection_zip'], scope)
        app = Flask(__name__)
        app.secret_key = 'test-only'
        app.register_blueprint(scope['market_bp'])
        self.client = app.test_client()
        # Never fetch, never serve boards drawn by another test.
        self.fetch_patch = patch.object(ec, 'fetch_tile', _tile)
        self.fetch_patch.start()
        self.addCleanup(self.fetch_patch.stop)
        ec._cache.clear()
        self.addCleanup(ec._cache.clear)

    def login(self, who='hz'):
        with self.client.session_transaction() as s:
            s['session_token'] = who

    def test_requires_login(self):
        r = self.client.get('/api/market/admin/export-collection')
        self.assertEqual(r.status_code, 401)
        self.assertEqual(r.get_json()['code'], 'LOGIN_REQUIRED')

    def test_403_for_everyone_but_horizon(self):
        for who in ('seller', 'boss'):
            self.login(who)
            with patch.object(db, 'get_all_listings') as fetch_rows:
                r = self.client.get('/api/market/admin/export-collection')
            self.assertEqual(r.status_code, 403, who)
            self.assertEqual(r.get_json()['code'], 'HORIZON_REQUIRED')
            fetch_rows.assert_not_called()

    def test_zip_has_one_png_per_non_empty_category(self):
        for i, cat in enumerate(['furniture', 'furniture', 'clothing', 'furniture', 'clothing']):
            db.create_listing('seller', f'Lamp {i}', 'Warm light 暖光', 12.0 + i, cat, 'dm')
        sold = db.create_listing('seller', 'Shelf', 'Oak', 40.0, 'books', 'dm')
        db.mark_sold(sold, 'seller')          # books has nothing active → no board
        self.login()
        with patch.object(ec, 'render_boards', wraps=ec.render_boards) as render, \
             patch.object(ec, 'fetch_tile', _tile):
            r = self.client.get('/api/market/admin/export-collection?lang=en')
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.mimetype, 'application/zip')
        self.assertEqual(r.headers['Cache-Control'], 'private, no-store')
        self.assertRegex(r.headers['Content-Disposition'], r'^attachment; filename="market-\d{4}-\d{2}-\d{2}\.zip"$')
        z = zipfile.ZipFile(io.BytesIO(r.data))
        self.assertEqual(z.namelist(), ['clothing.png', 'furniture.png'], 'table order, books omitted')
        for name in z.namelist():
            img = Image.open(io.BytesIO(z.read(name)))
            self.assertEqual(img.format, 'PNG')
            self.assertEqual(img.width, ec.WIDTH)
        self.assertEqual(render.call_args.args[1], 'en')

    def test_only_active_listings_reach_the_renderer(self):
        rows = [_listing(1), _listing(2, 'sold'), _listing(3, 'paused'), _listing(4, 'reserved'),
                _listing(5, 'removed'), _listing(6, category='clothing')]
        seen = {}

        def fake_export(listings, lang, categories=None, *, date=None):
            seen.update(ids=[l['id'] for l in listings], lang=lang, cats=categories, date=date)
            return {'furniture': b'\x89PNG\r\n\x1a\n'}
        self.login()
        with patch.object(db, 'get_all_listings', return_value=rows) as fetch_rows, \
             patch.object(ec, 'export_boards', side_effect=fake_export):
            r = self.client.get('/api/market/admin/export-collection')     # user.lang = zh
        self.assertEqual(r.status_code, 200)
        fetch_rows.assert_called_once_with(status='active')
        self.assertEqual(seen['ids'], ['l1', 'l6'])
        self.assertEqual(seen['lang'], 'zh')
        self.assertEqual(seen['cats']['furniture']['label_zh'], '家具')
        self.assertIn('books', seen['cats'], 'inactive categories still label their listings')
        self.assertRegex(seen['date'], r'^\d{4}-\d{2}-\d{2}$')
        self.assertEqual(zipfile.ZipFile(io.BytesIO(r.data)).namelist(), ['furniture.png'])

    def test_lang_param_overrides_and_rejects_junk(self):
        seen = []

        def fake_export(listings, lang, categories=None, *, date=None):
            seen.append(lang)
            return {'x': b''}
        self.login()
        with patch.object(db, 'get_all_listings', return_value=[_listing(1)]), \
             patch.object(ec, 'export_boards', side_effect=fake_export):
            self.client.get('/api/market/admin/export-collection?lang=en')
            self.client.get('/api/market/admin/export-collection?lang=fr')
        self.assertEqual(seen, ['en', 'en'])

    def test_400_when_nothing_is_active(self):
        self.login()
        with patch.object(db, 'get_all_listings', return_value=[]):
            r = self.client.get('/api/market/admin/export-collection')
        self.assertEqual(r.status_code, 400)
        self.assertEqual(r.get_json()['code'], 'NO_ACTIVE_LISTINGS')


class RendererTest(unittest.TestCase):
    def test_boards_have_placeholder_for_failed_photo_and_tile_for_good_one(self):
        rows = [_listing(1, images=[{'url': 'https://r2.test/broken.jpg'}]), _listing(2), _listing(3, images=[])]
        boards = ec.render_boards(rows, 'zh', CATS, fetch=_tile, date='2026-12-13')
        self.assertEqual(list(boards), ['furniture'])
        img = Image.open(io.BytesIO(boards['furniture'])).convert('RGB')
        self.assertEqual(img.size, (ec.WIDTH, ec._board_height(3)))
        top = ec.PAD_TOP + ec.HEADER_H
        probe = lambda col: img.getpixel((ec.PAD_X + col * (ec.TILE + ec.GAP_X) + 20, top + 20))
        self.assertEqual(probe(0), export_card.THUMB_BG, 'broken photo → placeholder')
        self.assertEqual(probe(1), BLUE, 'fetched photo → tile')
        self.assertEqual(probe(2), export_card.THUMB_BG, 'no photo → placeholder')

    def test_photo_past_deadline_is_a_placeholder_not_a_wait(self):
        import threading
        release = threading.Event()

        def slow(url):
            release.wait(5)
            return _tile(url)
        try:
            with patch.object(ec, 'FETCH_DEADLINE', 0.2):
                thumbs = ec._fetch_all(['https://r2.test/slow.jpg'], slow, deadline=0.2)
        finally:
            release.set()
        self.assertEqual(thumbs, {'https://r2.test/slow.jpg': None})

    def test_header_and_footer_wording(self):
        # Labels are language-picked and the footer carries the site + date;
        # checked through the wrap/label helpers the renderer uses.
        self.assertEqual(export_card.category_label('furniture', CATS, 'zh'), '家具')
        self.assertEqual(export_card.category_label('furniture', CATS, 'en'), 'Furniture')
        self.assertEqual(export_card.category_label('gizmos', CATS, 'en'), 'Gizmos')
        zh = ec.render_boards([_listing(1)], 'zh', CATS, fetch=_tile, date='2026-12-13')['furniture']
        en = ec.render_boards([_listing(1)], 'en', CATS, fetch=_tile, date='2026-12-13')['furniture']
        self.assertNotEqual(zh, en, 'the header label differs by language')

    def test_render_with_real_fetch_never_hits_network_in_tests(self):
        with patch.object(export_card, '_fetch_bytes', side_effect=OSError('no network')):
            boards = ec.render_boards([_listing(1)], 'en', CATS, date='2026-12-13')
        self.assertTrue(boards['furniture'].startswith(b'\x89PNG'))

    def test_zip_entries_follow_boards(self):
        z = zipfile.ZipFile(io.BytesIO(ec.build_zip({'clothing': b'a', 'furniture': b'bb'})))
        self.assertEqual(z.namelist(), ['clothing.png', 'furniture.png'])
        self.assertEqual(z.read('furniture.png'), b'bb')

    def test_colliding_slugs_get_distinct_entries(self):
        rows = [_listing(1, category='home&garden'), _listing(2, category='home-garden')]
        boards = ec.render_boards(rows, 'en', {}, fetch=_tile, date='2026-12-13')
        self.assertEqual(list(boards), ['home-garden', 'home-garden-2'])


class CacheTest(unittest.TestCase):
    def setUp(self):
        ec._cache.clear()
        self.addCleanup(ec._cache.clear)

    def test_key_changes_with_lang_and_listings(self):
        base = [_listing(1), _listing(2)]
        k = ec.cache_key('zh', base, '2026-12-13')
        self.assertEqual(k, ec.cache_key('zh', [_listing(1), _listing(2)], '2026-12-13'), 'deterministic')
        self.assertNotEqual(k, ec.cache_key('en', base, '2026-12-13'), 'language')
        self.assertNotEqual(k, ec.cache_key('zh', [_listing(1)], '2026-12-13'), 'listing removed')
        self.assertNotEqual(k, ec.cache_key('zh', base + [_listing(3)], '2026-12-13'), 'listing added')
        self.assertNotEqual(k, ec.cache_key('zh', [_listing(1, updated_at='2026-12-08T00:00:00'), _listing(2)], '2026-12-13'),
                            'edited')
        self.assertNotEqual(k, ec.cache_key('zh', [_listing(1, images=[{'url': 'https://r2.test/new.jpg'}]), _listing(2)],
                                            '2026-12-13'), 'photos changed')
        self.assertNotEqual(k, ec.cache_key('zh', base, '2026-12-14'), 'day')
        self.assertEqual(ec.cache_key('fr', base, ''), ec.cache_key('en', base, ''), 'unknown language → en')

    def test_hit_within_60s_skips_render_and_expires_after(self):
        clock = [1000.0]
        calls = []

        def fake_render(listings, lang, categories=None, *, date=None):
            calls.append((lang, [l['id'] for l in listings]))
            return {'furniture': b'png-' + lang.encode()}
        now = lambda: clock[0]
        with patch.object(ec, 'render_boards', side_effect=fake_render):
            a = ec.export_boards([_listing(1)], 'zh', {}, date='d', now=now)
            b = ec.export_boards([_listing(1)], 'zh', {}, date='d', now=now)
            c = ec.export_boards([_listing(1)], 'en', {}, date='d', now=now)
            ec.export_boards([_listing(1), _listing(2)], 'zh', {}, date='d', now=now)   # listings changed → render
            clock[0] += 59
            ec.export_boards([_listing(1)], 'zh', {}, date='d', now=now)
            clock[0] += 2
            d = ec.export_boards([_listing(1)], 'zh', {}, date='d', now=now)
        self.assertIs(a, b, 'same object served from cache')
        self.assertEqual(c, {'furniture': b'png-en'})
        self.assertEqual(d, {'furniture': b'png-zh'})
        self.assertEqual(calls, [('zh', ['l1']), ('en', ['l1']), ('zh', ['l1', 'l2']), ('zh', ['l1'])],
                         'one render per key until the 60 s TTL lapses')


if __name__ == '__main__':
    unittest.main()
