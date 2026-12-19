"""Run: python3 -m pytest tests/test_horizon_listing_edit.py -v

The horizon role can edit any Market listing (1.0.50): users mis-categorise
listings and horizon fixes them in place instead of only taking them down.

  PUT    /api/market/listings/<id>                    owner or horizon
  POST   /api/market/listings/<id>/images             owner or horizon
  DELETE /api/market/listings/<id>/images/<image_id>  owner or horizon

Rules under test: horizon can change another person's title, category and
price and add / remove their photos; the listing keeps its seller, id and
view count; admin, vip and plain users still get 404 LISTING_NOT_FOUND on
someone else's listing and nothing is written or uploaded.
"""
import ast
from functools import wraps
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from flask import Blueprint, Flask, jsonify, request, session
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from Backend.Controller import moderation_db
from Backend.Service.visibility import exclude_for
from Backend.Service.content_filter import check as content_blocked
from Backend.Controller import market_db as db, r2_manager


ROOT = Path(__file__).resolve().parents[1] / 'Backend' / 'Controller'
MAX_IMAGES = 3


def _lift(filename, names, scope):
    tree = ast.parse((ROOT / filename).read_text())
    for name in names:
        node = next(n for n in tree.body
                    if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == name)
        exec(compile(ast.Module(body=[node], type_ignores=[]), filename, 'exec'), scope)


class FakeR2:
    def __init__(self):
        self.uploads, self.deletes = [], []
        self.check_image = r2_manager.check_image

    def upload_image(self, stream, filename, prefix='listings'):
        key = f'{prefix}/fake/{len(self.uploads) + 1}-{filename}'
        self.uploads.append(key)
        return key, f'https://cdn.test/{key}'

    def delete_image(self, key):
        self.deletes.append(key)
        return True


class HorizonListingEditTest(unittest.TestCase):
    def setUp(self):
        self.engine = create_engine('sqlite:///:memory:')
        db.Base.metadata.create_all(self.engine)
        self.sessions = sessionmaker(bind=self.engine)
        moderation_db.Base.metadata.create_all(self.engine)
        moderation_patcher = patch.object(moderation_db, 'Session', self.sessions)
        moderation_patcher.start()
        self.addCleanup(moderation_patcher.stop)
        patcher = patch.object(db, 'Session', self.sessions)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.engine.dispose)
        for name, role in (('seller', 'user'), ('boss', 'horizon'), ('mod', 'admin'),
                           ('vipper', 'vip'), ('other', 'user')):
            db.db_create_user(name, 'secret-password', role, email='x@example.test', display_name=name.title())
        with self.sessions() as s:
            s.add_all([db.Category(slug='furniture', label='Furniture', label_zh='家具'),
                       db.Category(slug='electronics', label='Electronics', label_zh='电子')])
            s.commit()
        self.r2 = FakeR2()
        manager = SimpleNamespace(validate_session=lambda token: db.db_get_user(token))
        self.scope = dict(__name__='Backend.Controller.horizon_edit_test_routes', __package__='Backend.Controller',
                          wraps=wraps, session=session, request=request, jsonify=jsonify,
                     exclude_for=exclude_for, content_blocked=content_blocked,
                          user_manager=manager, market_db=db, r2_manager=self.r2,
                          _check_image=self.r2.check_image, MAX_IMAGES=MAX_IMAGES,
                          market_bp=Blueprint('test_market', __name__, url_prefix='/api/market'))
        _lift('auth_controller.py', ['login_required'], self.scope)
        _lift('market_controller.py', ['_err', '_FieldError', '_field_err', '_validate_listing_fields',
                                       '_close_listing_offers', 'update_listing', 'add_listing_images', 'delete_listing_image'],
              self.scope)
        app = Flask(__name__)
        app.secret_key = 'test-only'
        app.register_blueprint(self.scope['market_bp'])
        self.client = app.test_client()
        # A lamp filed under electronics by mistake: the case horizon fixes.
        self.lid = db.create_listing('seller', 'Desk lamp', 'warm light', 12.0, 'electronics', 'dm')
        with self.sessions() as s:
            s.query(db.Listing).filter_by(id=self.lid).update({'view_count': 7})
            s.commit()

    def as_user(self, username):
        with self.client.session_transaction() as s:
            s['session_token'] = username

    def put(self, **fields):
        return self.client.put(f'/api/market/listings/{self.lid}', json=fields)

    def row(self):
        return db.get_listing(self.lid)

    # ── text fields ─────────────────────────────────────────────────────────
    def test_horizon_fixes_someone_elses_category_title_and_price(self):
        self.as_user('boss')
        r = self.put(category='furniture', title='Desk lamp (brass)', price=10)
        self.assertEqual(r.status_code, 200, r.get_json())
        row = self.row()
        self.assertEqual(row['category'], 'furniture')
        self.assertEqual(row['title'], 'Desk lamp (brass)')
        self.assertEqual(row['price'], 10.0)
        self.assertEqual(row['seller_username'], 'seller')   # still the seller's listing
        self.assertEqual(row['view_count'], 7)

    def test_owner_can_still_edit(self):
        self.as_user('seller')
        self.assertEqual(self.put(category='furniture').status_code, 200)
        self.assertEqual(self.row()['category'], 'furniture')

    def test_owner_and_horizon_can_round_trip_negotiable(self):
        self.assertIs(self.row()['negotiable'], False)
        for who in ('seller', 'boss'):
            with self.subTest(who=who):
                self.as_user(who)
                for negotiable in (True, False):
                    resp = self.put(negotiable=negotiable)
                    self.assertEqual(resp.status_code, 200, resp.get_json())
                    self.assertIs(resp.get_json()['listing']['negotiable'], negotiable)
                    self.assertIs(self.row()['negotiable'], negotiable)
                    self.assertEqual(self.row()['seller_username'], 'seller')
                    self.assertEqual(self.row()['view_count'], 7)

    def test_everyone_else_is_refused_and_nothing_changes(self):
        for who in ('mod', 'vipper', 'other'):
            with self.subTest(who=who):
                self.as_user(who)
                r = self.put(category='furniture', title='hijacked')
                self.assertEqual(r.status_code, 404)
                self.assertEqual(r.get_json()['code'], 'LISTING_NOT_FOUND')
                self.assertEqual(self.row()['category'], 'electronics')
                self.assertEqual(self.row()['title'], 'Desk lamp')

    def test_horizon_still_goes_through_validation(self):
        self.as_user('boss')
        r = self.put(category='no-such-category')
        self.assertEqual(r.status_code, 400)
        self.assertEqual(r.get_json()['code'], 'INVALID_CATEGORY')
        r = self.put(status='sold')
        self.assertEqual(r.status_code, 400)
        self.assertEqual(r.get_json()['code'], 'STATUS_VIA_ACTION')

    # ── photos ──────────────────────────────────────────────────────────────
    def test_horizon_adds_and_removes_photos_on_someone_elses_listing(self):
        self.as_user('boss')
        r = self.client.post(f'/api/market/listings/{self.lid}/images',
                             data={'images': [(BytesIO(b'x' * 10), 'a.jpg')]},
                             content_type='multipart/form-data')
        self.assertEqual(r.status_code, 200, r.get_json())
        images = r.get_json()['listing']['images']
        self.assertEqual(len(images), 1)
        r = self.client.delete(f'/api/market/listings/{self.lid}/images/{images[0]["id"]}')
        self.assertEqual(r.status_code, 200, r.get_json())
        self.assertEqual(self.row()['images'], [])
        self.assertEqual(self.r2.deletes, self.r2.uploads)

    def test_non_horizon_photo_edit_is_refused_before_upload(self):
        for who in ('mod', 'other'):
            with self.subTest(who=who):
                self.as_user(who)
                r = self.client.post(f'/api/market/listings/{self.lid}/images',
                                     data={'images': [(BytesIO(b'x' * 10), 'a.jpg')]},
                                     content_type='multipart/form-data')
                self.assertEqual(r.status_code, 404)
                self.assertEqual(self.r2.uploads, [])


if __name__ == '__main__':
    unittest.main()
