"""Run: python -m pytest tests/test_export_pdf.py -v

GET /api/market/export-listings.pdf and /export-options: the server-built
PDF of a seller's active listings (Backend/Service/export_pdf.py), a cover
and one page per listing.

- 401 without a session; 400 NO_ACTIVE_LISTINGS when nothing is active;
- application/pdf, private no-store, the download name in RFC 5987 form
  (`filename*=UTF-8''...`): `<display name>_<Chicago date>_二手listing.pdf` by
  default, the name the seller typed otherwise, minus / \ : * ? " < > |;
- only the caller's own status='active' rows reach the builder; `?ids=`
  narrows them (someone else's id, a sold id and an unknown id are ignored);
- the cover names the seller by display name (username when empty), never
  draws a glyph the fonts lack, and prints address / phone / WeChat only when
  ticked for this export AND saved on the profile;
- nothing else private goes in: the listing's contact text, views,
  reserved-for (checked on every string the plan draws and on the file);
- no URL is printed; the profile link is on the cover only, each listing has
  one link to its own page, all on the production domain;
- the whole title and the whole description are real text, the description
  continues on the next page at the same size;
- delivery wording is the PDF's own; "no photo" is only for a listing without
  one; 1 / 20 / 100 listings stay under 10 MB; the cover shows at most 15;
- the finished file is cached per user / language / day / ids / display name
  / ticked contacts / listing revision.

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


PROFILE = {'phone': '314-555-0199', 'wechat': 'anya_wx_77', 'address': '1 Brookings Dr',
           'address2': 'Apt 5', 'postal_code': '63130'}


def _uris(pdf: bytes) -> list[bytes]:
    return re.findall(rb'/URI \((.*?)\)', pdf)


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
                     EXPORT_CONTACT_KEYS=('address', 'phone', 'wechat'),
                     market_bp=Blueprint('test_market_pdf', __name__, url_prefix='/api/market'))
        _lift('auth_controller.py', ['login_required'], scope)
        _lift('market_controller.py', ['_exclusion', '_visible', '_err', '_export_selection', '_export_lang',
                                       '_export_contact_values', '_export_contacts', '_export_display_name',
                                       '_content_disposition', 'export_options', 'export_listings_pdf'], scope)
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

    def spy(self):
        """Patch export_pdf.export_pdf; returns the list its calls land in."""
        seen = []

        def fake(listings, username, lang, categories=None, **kw):
            seen.append({'rows': [l['id'] for l in listings], 'username': username, 'lang': lang, **kw})
            return {'pdf': b'%PDF-1.4', 'pages': 1, 'count': len(listings), 'complete': True, 'missing': 2}
        p = patch.object(export_pdf, 'export_pdf', side_effect=fake)
        p.start()
        self.addCleanup(p.stop)
        return seen

    def test_requires_login(self):
        self.assertEqual(self.client.get('/api/market/export-listings.pdf').status_code, 401)
        self.assertEqual(self.client.get('/api/market/export-options').status_code, 401)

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
        cd = r.headers['Content-Disposition']
        self.assertIn('filename="arch-bay-listings-2026-12-24.pdf"', cd)
        self.assertIn("filename*=UTF-8''Seller_2026-12-24_listings.pdf", cd)
        self.assertEqual(r.headers['X-Export-Count'], '3')
        self.assertEqual(r.headers['X-Export-Photos-Missing'], '0')
        self.assertEqual(int(r.headers['X-Export-Pages']), 4)          # the cover and a page each
        self.assertTrue(r.data.startswith(b'%PDF-'))
        text = _text(r.data)
        for needle in ('Lamp 0', 'Lamp 2', '$12.00', '$30.00', 'Furniture', 'Seller', 'View details'):
            self.assertIn(needle, text)
        self.assertIn('FORSALE', _squash(text))
        self.assertIn(b'https://horizonyhj.com/u/seller', _uris(r.data))

    def test_download_name(self):
        from urllib.parse import quote, unquote
        seen = self.spy()
        self.login()

        def name(query):
            with patch.object(db, 'get_my_listings', return_value=[_listing(1)]):
                cd = self.client.get('/api/market/export-listings.pdf' + query).headers['Content-Disposition']
            self.assertIn('filename="arch-bay-listings-2026-12-24.pdf"', cd)     # for readers without RFC 5987
            return unquote(re.search(r"filename\*=UTF-8''(\S+)$", cd).group(1))
        default = 'Seller_2026-12-24_二手listing.pdf'
        self.assertEqual(name(''), default)
        self.assertEqual(name('?filename='), default)                    # cleared: back to the default
        self.assertEqual(name('?filename=' + quote('  ')), default)
        self.assertEqual(name('?filename=' + quote('/\\:*?"<>|')), default)   # nothing left after cleaning
        self.assertEqual(name('?filename=' + quote('我的/闲置:清单?.pdf')), '我的闲置清单.pdf')
        self.assertEqual(name('?filename=' + quote('spring "sale" <2026>')), 'spring sale 2026.pdf')
        self.assertEqual(name('?filename=' + quote('a\r\nb')), 'a b.pdf')     # no header injection
        self.users['seller']['display_name'] = ''                        # no display name: the username
        self.assertEqual(name(''), 'seller_2026-12-24_二手listing.pdf')
        self.assertEqual(seen[-1]['display_name'], '')

    def test_contacts_need_a_tick_and_a_saved_value(self):
        seen = self.spy()
        self.login()
        self.users['seller'].update(PROFILE, address='', address2='', postal_code='')

        def ask(query):
            with patch.object(db, 'get_my_listings', return_value=[_listing(1)]):
                self.client.get('/api/market/export-listings.pdf' + query)
            return seen[-1]['contacts']
        self.assertEqual(ask(''), {})                                    # nothing ticked: nothing printed
        self.assertEqual(ask('?contacts='), {})
        self.assertEqual(ask('?contacts=phone'), {'phone': '314-555-0199'})
        self.assertEqual(ask('?contacts=wechat,phone,password,address'),     # address ticked but not saved
                         {'phone': '314-555-0199', 'wechat': 'anya_wx_77'})
        self.assertEqual(seen[-1]['display_name'], 'Seller')
        self.users['seller'].update(PROFILE)
        self.assertEqual(ask('?contacts=address'), {'address': '1 Brookings Dr, Apt 5, 63130'})

    def test_export_options(self):
        self.login()
        r = self.client.get('/api/market/export-options').get_json()
        self.assertEqual(r['filename'], 'Seller_2026-12-24_二手listing.pdf')
        self.assertEqual(r['contacts'], {k: {'available': False, 'value': ''} for k in ('address', 'phone', 'wechat')})
        self.users['seller'].update(PROFILE)
        r = self.client.get('/api/market/export-options?lang=en').get_json()
        self.assertEqual(r['filename'], 'Seller_2026-12-24_listings.pdf')
        self.assertEqual(r['contacts']['phone'], {'available': True, 'value': '314-555-0199'})
        self.assertEqual(r['contacts']['address']['value'], '1 Brookings Dr, Apt 5, 63130')

    def test_ticked_contacts_reach_the_cover_and_unticked_do_not(self):
        db.create_listing('seller', 'Lamp', 'Warm light', 12.0, 'furniture', 'dm')
        self.users['seller'].update(PROFILE)
        self.login()
        plain = _text(self.client.get('/api/market/export-listings.pdf?lang=en').data)
        for secret in PROFILE.values():
            self.assertNotIn(secret, plain)
        some = _text(self.client.get('/api/market/export-listings.pdf?lang=en&contacts=wechat').data)
        self.assertIn('anya_wx_77', some)
        self.assertNotIn('314-555-0199', some)
        self.assertNotIn('Brookings', some)
        both = _text(self.client.get('/api/market/export-listings.pdf?lang=en&contacts=wechat,phone,address').data)
        for shown in ('anya_wx_77', '314-555-0199', '1 Brookings Dr, Apt 5, 63130', 'Seller'):
            self.assertIn(shown, both)
        again = _text(self.client.get('/api/market/export-listings.pdf?lang=en').data)   # the cache did not mix them up
        self.assertNotIn('anya_wx_77', again)

    def test_only_own_active_listings_and_ids(self):
        rows = [_listing(1), _listing(2, 'sold'), _listing(3, 'paused'), _listing(4, 'reserved'),
                _listing(5, 'removed'), _listing(6), _listing(7)]
        seen = self.spy()
        self.login()
        with patch.object(db, 'get_my_listings', return_value=rows):
            self.client.get('/api/market/export-listings.pdf')                                  # everything active
            self.client.get('/api/market/export-listings.pdf?lang=en&ids=l6,l2,stranger-9,l1')  # part: sold + foreign dropped
            self.client.get('/api/market/export-listings.pdf?ids=l1,l6,l7')                     # all, by id
            none = self.client.get('/api/market/export-listings.pdf?ids=l2,stranger-9')
            empty = self.client.get('/api/market/export-listings.pdf?ids=')
            many = self.client.get('/api/market/export-listings.pdf?ids=' + ','.join(f'x{i}' for i in range(101)))
        self.assertEqual([s['rows'] for s in seen], [['l1', 'l6', 'l7'], ['l1', 'l6'], ['l1', 'l6', 'l7']])
        self.assertEqual((seen[0]['username'], seen[0]['lang'], seen[0]['date'], seen[0]['ids']),
                         ('seller', 'zh', '2026-12-24', None))
        self.assertEqual(seen[1]['lang'], 'en')
        self.assertEqual(seen[1]['ids'], ['l6', 'l2', 'stranger-9', 'l1'])    # the cache key; the rows are what is drawn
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


class PlanCase(unittest.TestCase):
    def plan(self, listings, lang='zh', **kw):
        return X.pdf_plan(listings, kw.pop('username', 'seller'), lang, CATS, '2026-12-24', **kw)

    def test_cover_names_the_seller_by_display_name(self):
        c = self.plan([_listing(1)], display_name='Anya 安雅')['cover']
        self.assertEqual((c['name'], c['name_size']), ('Anya 安雅', X.F_NAME_MAX))
        self.assertEqual(c['profile_url'], 'https://horizonyhj.com/u/seller')     # the link still uses the username
        self.assertNotIn('seller', '\n'.join(X.plan_strings(self.plan([_listing(1)], display_name='Anya'))))
        self.assertEqual(self.plan([_listing(1)], display_name='')['cover']['name'], 'seller')
        self.assertEqual(self.plan([_listing(1)], display_name='   ')['cover']['name'], 'seller')
        self.assertEqual(self.plan([_listing(1)], display_name='🎉🎉')['cover']['name'], 'seller')   # nothing drawable

    def test_a_name_that_would_lose_a_letter_falls_back_to_the_username(self):
        rare = '\U00020000'                                            # a hanzi no bundled face has
        self.assertIsNone(X._face(rare, X.TITLE))
        self.assertEqual(X.seller_name('朱' + rare + '基', 'zhu'), 'zhu')     # not "朱基": that is someone else
        self.assertEqual(X.seller_name('Anya🎉', 'horizon'), 'Anya')          # an emoji may go
        self.assertEqual(X.seller_name('김민수', 'minsu'), 'minsu')
        self.assertEqual(X.seller_name('朱' + rare + '基', ''), '朱基')        # nothing else to call them

    def test_profile_link_is_encoded_and_long_contacts_end_in_an_ellipsis(self):
        c = self.plan([_listing(1)], username='a b?c#d/e', display_name='A')['cover']
        self.assertEqual(c['profile_url'], 'https://horizonyhj.com/u/a%20b%3Fc%23d%2Fe')
        row = self.plan([_listing(1)], display_name='A', contacts={'address': '1 Brookings Dr ' * 20})['cover']['contacts'][0]
        self.assertEqual(len(row['lines']), 2)
        self.assertTrue(row['lines'][1].endswith('…'))
        short = self.plan([_listing(1)], display_name='A', contacts={'address': '1 Brookings Dr'})['cover']['contacts'][0]
        self.assertEqual(short['lines'], ['1 Brookings Dr'])

    def test_no_glyph_is_drawn_as_a_box(self):
        self.assertEqual(X.printable('Anya🎉\u0e01', X.TITLE), 'Anya')
        name = 'Anya 安雅 點這裡 ' + '\u00e9'                             # Latin, simplified, traditional, accent
        self.assertEqual(X.printable(name, X.TITLE), name)
        for ch in name.replace(' ', ''):
            self.assertIsNotNone(X._face(ch, X.TITLE), ch)
        for text in X.plan_strings(self.plan([_listing(1, title='灯 lamp 🎉 燈', description='好 🙂 ok')],
                                             display_name='安雅🎉')):
            for ch in text:
                self.assertTrue(ch.isspace() or X._face(ch, X.TITLE + X.BODY), repr(ch))

    def test_a_long_name_shrinks_then_wraps(self):
        width = X.PAGE_W - 2 * 56
        sizes = []
        for name in ('Anya', 'Anastasia Konstantinova', '安' * 14, 'Anastasia Konstantinova-Featherstonehaugh III of St. Louis'):
            size, lines = X._fit_name(name)
            sizes.append(size)
            self.assertLessEqual(len(lines), 2)
            for line in lines:
                self.assertLessEqual(X.text_width(line, size, X.TITLE), width + 0.5, name)
        self.assertEqual(sizes[0], X.F_NAME_MAX)
        self.assertLess(sizes[1], X.F_NAME_MAX)
        self.assertEqual(sizes[-1], X.F_NAME_MIN)

    def test_contacts_print_only_when_handed_in(self):
        none = self.plan([_listing(1)], display_name='Anya')
        self.assertEqual(none['cover']['contacts'], [])
        some = self.plan([_listing(1)], display_name='Anya',
                         contacts={'wechat': 'anya_wx_77', 'phone': '', 'address': '1 Brookings Dr', 'email': 'x@y.z'})
        self.assertEqual([r['key'] for r in some['cover']['contacts']], ['address', 'wechat'])
        self.assertEqual(some['cover']['name_lines'], ['Anya'])              # the name stays the name
        self.assertEqual(some['cover']['name_lines'], none['cover']['name_lines'])
        cover = pytest.importorskip('pypdfium2').PdfDocument(X.build_pdf(some, {})[0])
        try:
            first = cover[0].get_textpage().get_text_range()
        finally:
            cover.close()
        for shown in ('Anya', 'anya_wx_77', '1 Brookings Dr'):
            self.assertIn(shown, first)
        drawn = '\n'.join(X.plan_strings(some))
        self.assertIn('anya_wx_77', drawn)
        self.assertNotIn('x@y.z', drawn)

    def test_nothing_private_in_plan_or_file(self):
        listings = [_listing(i, photos=i % 3) for i in range(5)]
        for lang in ('zh', 'en'):
            plan = self.plan(listings, lang, display_name='Anya', contacts={'wechat': 'anya_wx_77'})
            drawn = '\n'.join(X.plan_strings(plan))
            text = _text(X.build_pdf(plan, {})[0])
            for secret in PRIVATE:
                self.assertNotIn(secret, drawn)
                self.assertNotIn(secret, text)

    def test_delivery_wording(self):
        table = [
            (dict(pickup_available=True, delivery_available=False, delivery_fee=None), '仅自提', 'Pickup only'),
            (dict(pickup_available=True, delivery_available=True, delivery_fee=3), '自提 / 配送费 $3.00', 'Pickup / Delivery fee $3.00'),
            (dict(pickup_available=True, delivery_available=True, delivery_fee=0), '自提 / 免费配送', 'Pickup / Free delivery'),
            (dict(pickup_available=False, delivery_available=True, delivery_fee=3), '仅配送 / 配送费 $3.00', 'Delivery only / Delivery fee $3.00'),
            (dict(pickup_available=False, delivery_available=True, delivery_fee=None), '仅配送 / 免费配送', 'Delivery only / Free delivery'),
        ]
        for fields, zh, en in table:
            l = _listing(1, **fields)
            self.assertEqual(X.pdf_delivery_text(l, 'zh'), zh)
            self.assertEqual(X.pdf_delivery_text(l, 'en'), en)
            self.assertIn(zh, ''.join(X.plan_strings(self.plan([l]))).replace('\n', ''))
        old = dict(pickup_available=None, delivery_available=None)             # rows from before the two flags
        self.assertEqual(X.pdf_delivery_text(_listing(1, delivery_type='pickup', **old), 'zh'), '仅自提')
        self.assertEqual(X.pdf_delivery_text(_listing(1, delivery_type='both', delivery_fee=3, **old), 'zh'),
                         '自提 / 配送费 $3.00')
        # the share card keeps its own wording
        self.assertNotEqual(export_card.delivery_text(_listing(1, **table[0][0]), 'zh'), '仅自提')

    def test_cover_counts_and_thumbnails(self):
        self.assertEqual([X.tile_columns(n) for n in (1, 8, 9, 40)], [4, 4, 5, 5])
        few = self.plan([_listing(i, category='books' if i % 3 else 'furniture') for i in range(6)])['cover']
        self.assertEqual((few['total'], few['unit'], len(few['tiles']), few['more']), ('6', '件闲置', 6, None))
        self.assertEqual([(c['n'], c['label']) for c in few['categories']], [('4', '书籍'), ('2', '家具')])
        edge = self.plan([_listing(i) for i in range(15)])['cover']
        self.assertEqual((len(edge['tiles']), edge['more']), (15, None))
        many = self.plan([_listing(i) for i in range(20)])['cover']
        self.assertEqual((len(many['tiles']), many['more']), (15, '还有 5 件，见后页'))
        self.assertEqual(self.plan([_listing(i) for i in range(20)], 'en')['cover']['more'],
                         'and 5 more on the following pages')
        self.assertEqual(self.plan([_listing(1)], 'en')['cover']['unit'], 'item for sale')

    def test_description_is_whole_and_never_set_smaller(self):
        item = self.plan([_listing(1, title=TITLE, description=LONG)])['items'][0]
        self.assertEqual(_squash(''.join(item['desc_lines'])), _squash(X.clean_text(LONG)))
        self.assertEqual(_squash(''.join(item['title_lines'])), _squash(TITLE))
        layout = X.item_layout(item, [])
        self.assertGreater(len(layout['chunks']), 1)                          # it runs on to the next page
        self.assertEqual([l for chunk in layout['chunks'] for l in chunk], item['desc_lines'])
        room = X.CONTENT_W - 2 * X.DESC_PAD
        for line in item['desc_lines']:
            self.assertLessEqual(X.text_width(line, X.F_BODY), room + X.text_width('。', X.F_BODY) + 1, line[:30])
        self.assertEqual(X.F_BODY, 13)

    def test_a_pasted_book_is_cut_with_a_notice_in_linear_time(self):
        t = time.time()
        item = self.plan([_listing(1, description='x' * 200_000)], 'en')['items'][0]
        self.assertLess(time.time() - t, 3.0)
        self.assertIn(X.LABELS['en']['cut'], ' '.join(item['desc_lines'][-3:]))
        self.assertLessEqual(sum(len(l) for l in item['desc_lines']), X.DESC_MAX + 200)
        many = self.plan([_listing(1, description='a\n' * 3000)], 'en')['items'][0]['desc_lines']
        self.assertLessEqual(len(many), X.DESC_MAX_LINES + 4)
        normal = self.plan([_listing(1, description='好' * (X.DESC_MAX - 10))])['items'][0]['desc_lines']
        self.assertNotIn(X.LABELS['zh']['cut'], ''.join(normal))             # an ordinary long one is untouched
        t = time.time()
        X.wrap_paragraphs('好' * 20_000 + ' word' * 5_000, X.F_BODY, X.CONTENT_W)
        self.assertLess(time.time() - t, 3.0)

    def test_line_breaks_survive(self):
        self.assertEqual(X.wrap_paragraphs('one\n\n\ntwo\r\nthree\n', 11, 500), ['one', '', 'two', 'three'])

    def test_photo_frames(self):
        item = self.plan([_listing(1)])['items'][0]
        wide, tall = (b'', 1200, 900), (b'', 900, 1200)
        three = X.item_layout(item, [tall] * 3)['photo_h']
        self.assertAlmostEqual(three, (X.CONTENT_W - 2 * X.PHOTO_GAP) / 3 * 4 / 3, places=3)    # 3:4 frames
        two = X.item_layout(item, [tall] * 2)['photo_h']
        self.assertAlmostEqual(two, (X.CONTENT_W - X.PHOTO_GAP) / 2 * 4 / 3, places=3)
        for one in (tall, wide):                          # one photo: the full row, about 390 pt at most
            h = X.item_layout(item, [one])['photo_h']
            self.assertLessEqual(h, X.SINGLE_MAX_H)
            self.assertGreater(h, X.SINGLE_MAX_H - 12)
        self.assertEqual(X.SINGLE_MAX_H, 390)
        self.assertEqual(X.item_layout(item, [(b'', 1600, 600)])['photo_h'], X.CONTENT_W * 600 / 1600)
        self.assertEqual((X.PHOTO_GAP, X.PHOTO_RADIUS, X.MARGIN_X), (11, 9, 40))
        self.assertEqual(X.frame_mode(900, 1200, 3, 4), 'cover')
        self.assertEqual(X.frame_mode(1000, 1200, 3, 4), 'cover')             # a tenth cut: still fills
        self.assertEqual(X.frame_mode(1200, 900, 3, 4), 'contain')            # more than a third would go
        self.assertEqual(X.frame_mode(600, 1800, 3, 4), 'contain')

    def test_fonts_ship_with_the_backend(self):
        for face, path in X.FACES.items():
            self.assertTrue(Path(path).is_file(), path)
            self.assertGreater(len(X._coverage(face)), 300, face)
        self.assertTrue(X.icon_char('arrow-right'))
        self.assertTrue(X.icon_char('fa-couch'))
        self.assertTrue(X.icon_char('no-such-icon'))                          # falls back, never empty


class RenderCase(unittest.TestCase):
    def render(self, listings, lang='en', **kw):
        return export_pdf.render_pdf(listings, 'seller', lang, CATS, fetch=kw.pop('fetch', _photo),
                                     date='2026-12-24', **kw)

    def test_whole_title_and_long_description_are_real_text(self):
        for lang in ('zh', 'en'):
            r = self.render([_listing(1, title=TITLE, description=LONG, photos=3), _listing(2, photos=0)], lang)
            text = _squash(_text(r['pdf']))
            self.assertIn(_squash(TITLE), text)
            # Every sentence, across the page break. Count whole words, which
            # a line or page break never cuts.
            for word in ('small', 'scratch', 'top;', 'affect'):
                self.assertEqual(text.count(word), 30, word)
            self.assertIn(_squash('九成新的宜家书桌，桌面 120×60 厘米。'), text)
            self.assertIn(_squash('Moving out, pickup preferred.'), text)
            self.assertIn(_squash('尺寸：120 x 60 x 74 cm'), text)
            self.assertIn(_squash('Last line of the description.'), text)
            self.assertIn(_squash('可议价' if lang == 'zh' else 'Negotiable'), text)
            self.assertIn(_squash('自提 / 配送费 $5.00' if lang == 'zh' else 'Pickup / Delivery fee $5.00'), text)
            self.assertIn(_squash('（续）' if lang == 'zh' else '(continued)'), text)
            self.assertIn(_squash(f'2 / {r["pages"]}'), text)
            self.assertGreater(r['pages'], 3)                                 # cover, two pages for l1, one for l2

    def test_one_page_per_listing(self):
        r = self.render([_listing(i, photos=i % 4) for i in range(6)], 'zh')
        self.assertEqual(r['pages'], 7)
        pdfium = pytest.importorskip('pypdfium2')
        doc = pdfium.PdfDocument(r['pdf'])
        try:
            self.assertEqual([round(v) for v in doc[0].get_size()], [612, 792])     # US Letter
            for i in range(6):
                page = doc[i + 1].get_textpage().get_text_range()
                self.assertIn(f'Lamp {i}', page)
                self.assertIn('详情查询', _squash(page))
                self.assertEqual(sum(f'Lamp {n} ' in page for n in range(6)), 1)
        finally:
            doc.close()

    def test_links_and_no_printed_urls(self):
        r = self.render([_listing(1), _listing(2, description='see https://example.test/x')], display_name='Anya')
        uris = _uris(r['pdf'])
        self.assertEqual(sorted(uris), [b'https://horizonyhj.com/market/l/l1', b'https://horizonyhj.com/market/l/l2',
                                        b'https://horizonyhj.com/u/seller'])    # the profile once, each listing once
        text = _text(r['pdf'])
        self.assertNotIn('horizonyhj', text)                                  # no address is printed anywhere
        self.assertNotIn('/u/seller', text)
        self.assertNotIn('/market/l/', text)
        self.assertIn('See my profile', text)
        self.assertIn('Anya', text)
        self.assertNotIn('seller', text.lower().replace('for sale', ''))
        self.assertGreaterEqual(r['pdf'].count(b'/Subtype /Link'), 5)         # + two cover thumbnails

    def test_no_photo_is_only_for_a_listing_without_one(self):
        rows = [_listing(1, photos=0),
                _listing(2, images=[{'id': 0, 'url': 'https://r2.test/broken.jpg', 'order': 0}]),
                _listing(3, images=[{'id': 0, 'url': 'https://r2.test/broken-a.jpg', 'order': 0},
                                    {'id': 1, 'url': 'https://r2.test/3-1.jpg', 'order': 1}])]
        for lang, none, failed in (('zh', '暂无照片', '照片未能加载'), ('en', 'No photo', 'Photo could not be loaded')):
            r = self.render(rows, lang)
            self.assertTrue(r['complete'])                # a failed photo is not a late one
            self.assertEqual(r['missing'], 2)
            pdfium = pytest.importorskip('pypdfium2')
            doc = pdfium.PdfDocument(r['pdf'])
            try:
                pages = [_squash(doc[i].get_textpage().get_text_range()) for i in range(1, 4)]
            finally:
                doc.close()
            self.assertIn(_squash(none), pages[0])
            self.assertNotIn(_squash(failed), pages[0])
            self.assertIn(_squash(failed), pages[1])
            self.assertNotIn(_squash(none), pages[1])
            self.assertNotIn(_squash(none), pages[2])     # its second photo loaded: it is simply shown
            self.assertNotIn(_squash(failed), pages[2])

    def test_photo_sizes_follow_how_they_are_shown(self):
        asked = []

        def fetch(url, edge, quality):
            asked.append((url, edge))
            return _photo(url, edge, quality)
        self.render([_listing(1, photos=1), _listing(2, photos=3), _listing(3, photos=5)], fetch=fetch)
        edges = dict(asked)
        self.assertEqual(len(asked), 7)                   # never more than three of one listing
        self.assertEqual(edges['https://r2.test/1-0.jpg'], export_pdf.PHOTO_EDGE)
        self.assertEqual({edges[f'https://r2.test/2-{n}.jpg'] for n in range(3)}, {export_pdf.SMALL_EDGE})
        self.assertNotIn('https://r2.test/3-3.jpg', edges)

    def test_one_twenty_and_a_hundred_listings(self):
        for n in (1, 20, 100):
            rows = [_listing(i, photos=i % 4, category='books' if i % 2 else 'furniture') for i in range(n)]
            r = self.render(rows, 'zh')
            self.assertTrue(r['pdf'].startswith(b'%PDF-'))
            self.assertEqual((r['count'], r['pages']), (n, n + 1))
            self.assertTrue(r['complete'])
            self.assertLess(len(r['pdf']), export_pdf.MAX_BYTES)
            text = _squash(_text(r['pdf']))
            self.assertIn(_squash(f'{n}件闲置'), text)
            self.assertIn(_squash(f'Lamp {n - 1} 台灯'), text)
            self.assertIn('家具' if n == 1 else '书籍', text)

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
        self.assertEqual(export_pdf.photo_spec(10, 20), (export_pdf.PHOTO_EDGE, export_pdf.SMALL_EDGE, 80))
        edge, small, _ = export_pdf.photo_spec(100, 200)
        self.assertLess(edge, export_pdf.PHOTO_EDGE)
        self.assertGreaterEqual(edge, export_pdf.MIN_EDGE)
        self.assertGreaterEqual(small, export_pdf.MIN_SMALL_EDGE)
        est = (100 * export_pdf.EST_BYTES * (edge / export_pdf.PHOTO_EDGE) ** 2
               + 200 * export_pdf.EST_SMALL_BYTES * (small / export_pdf.SMALL_EDGE) ** 2)
        self.assertLess(est, export_pdf.MAX_BYTES)

    def test_oversized_file_is_rebuilt_with_smaller_photos(self):
        noisy = Image.effect_noise((1600, 1200), 80).convert('RGB')
        buf = io.BytesIO()
        noisy.save(buf, 'JPEG', quality=92)
        fetch = lambda u, e, q: export_pdf.compress_photo(buf.getvalue(), 900, q)   # noqa: E731
        plain = self.render([_listing(1)], fetch=fetch)
        with patch.object(export_pdf, 'MAX_BYTES', len(plain['pdf']) - 50_000):
            big = self.render([_listing(1)], fetch=fetch)
        self.assertIn('Lamp 1', _text(big['pdf']))
        self.assertLess(len(big['pdf']), len(plain['pdf']))

    def test_slow_photo_is_left_out_on_time(self):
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
        self.assertEqual(r['missing'], 1)
        self.assertIn('Lamp 2', _text(r['pdf']))           # the listing is still there, photo or not


class FileNameCase(unittest.TestCase):
    def test_default_and_cleaned_names(self):
        self.assertEqual(X.default_filename('Anya', 'horizon', '2026-12-24', 'zh'), 'Anya_2026-12-24_二手listing.pdf')
        self.assertEqual(X.default_filename('', 'horizon', '2026-12-24', 'zh'), 'horizon_2026-12-24_二手listing.pdf')
        self.assertEqual(X.default_filename('a/b:c', 'horizon', '2026-12-24', 'zh'), 'abc_2026-12-24_二手listing.pdf')
        self.assertEqual(X.default_filename('///', 'horizon', '2026-12-24', 'en'), 'horizon_2026-12-24_listings.pdf')
        d = 'D.pdf'
        self.assertEqual(X.safe_filename('我的闲置', d), '我的闲置.pdf')
        self.assertEqual(X.safe_filename('list.PDF', d), 'list.pdf')
        self.assertEqual(X.safe_filename('a/b\\c:d*e?f"g<h>i|j', d), 'abcdefghij.pdf')
        for empty in (None, '', '   ', '.pdf', '/\\:*?"<>|', '\x00\x1f', '...'):
            self.assertEqual(X.safe_filename(empty, d), d, repr(empty))
        self.assertLessEqual(len(X.safe_filename('长' * 500, d)), X.FILENAME_MAX + 4)
        self.assertLessEqual(len(X.safe_filename('长' * 500, d).encode()), 255)          # bytes, as file systems count
        long = X.default_filename('长' * 119, 'horizon', '2026-12-24', 'zh')
        self.assertTrue(long.endswith('_2026-12-24_二手listing.pdf'), long[-30:])        # the date and suffix survive
        self.assertEqual(X.safe_filename(long, d), long)


class CacheCase(unittest.TestCase):
    def setUp(self):
        export_pdf._cache.clear()
        self.addCleanup(export_pdf._cache.clear)

    def test_key_changes_with_user_lang_day_ids_revision_name_and_contacts(self):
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
        named = key('a', 'zh', rows, '2026-12-24', None, 'Anya')
        self.assertNotEqual(base, named)
        self.assertNotEqual(named, key('a', 'zh', rows, '2026-12-24', None, 'Anya 2'))
        phone = key('a', 'zh', rows, '2026-12-24', None, 'Anya', {'phone': '1'})
        self.assertNotEqual(named, phone)
        self.assertNotEqual(phone, key('a', 'zh', rows, '2026-12-24', None, 'Anya', {'phone': '2'}))     # edited on the profile
        self.assertNotEqual(phone, key('a', 'zh', rows, '2026-12-24', None, 'Anya', {'wechat': '1'}))
        self.assertNotEqual(phone, key('a', 'zh', rows, '2026-12-24', None, 'Anya', {'phone': '1', 'wechat': '1'}))
        self.assertEqual(key('a', 'zh', rows, 'd', None, 'A', {'phone': '1', 'wechat': '2'}),
                         key('a', 'zh', rows, 'd', None, 'A', {'wechat': '2', 'phone': '1'}))
        for k in (base, named, phone):                                       # the values themselves are not in the key
            self.assertNotIn('Anya', k)

    def test_contacts_never_leak_between_two_exports(self):
        calls = []

        def fake(listings, username, lang, categories=None, *, display_name='', contacts=None, date=None):
            calls.append(dict(contacts or {}))
            return {'pdf': b'%PDF-' + repr(sorted((contacts or {}).items())).encode(), 'pages': 1, 'count': 1,
                    'complete': True}
        with patch.object(export_pdf, 'render_pdf', side_effect=fake):
            a = export_pdf.export_pdf([_listing(1)], 'u', 'zh', display_name='A', contacts={'phone': '1'}, date='d')
            b = export_pdf.export_pdf([_listing(1)], 'u', 'zh', display_name='A', contacts={}, date='d')
            c = export_pdf.export_pdf([_listing(1)], 'u', 'zh', display_name='A', contacts={'phone': '1'}, date='d')
        self.assertEqual(calls, [{'phone': '1'}, {}])
        self.assertNotIn(b'phone', b['pdf'])
        self.assertIs(a, c)

    def test_complete_files_are_cached_incomplete_ones_are_not(self):
        calls = []

        def fake(listings, username, lang, categories=None, **kw):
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

        def fake(listings, username, lang, categories=None, **kw):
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
