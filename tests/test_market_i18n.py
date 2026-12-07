"""Run: /opt/homebrew/bin/python3.11 -m pytest tests/test_market_i18n.py -v

Market i18n (PR-A) backend contract:

- review tags are stored and returned as codes (onTime / asDescribed /
  friendly / wellPacked); a client that still sends the Chinese text gets
  the same codes back, and rows written before the migration are read as
  codes without any backfill;
- category create / update require `label_zh` and answer a clear 400 when
  it is missing; rows that already lack it are still returned with
  `label_zh: ''` so the client can fall back to `label`.

Same harness as test_profile_settings: in-memory DB, route functions lifted
out of the controller source so importing never bootstraps the on-disk user
store.
"""
import ast
from functools import wraps
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from flask import Blueprint, Flask, jsonify, request, session
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from Backend.Controller import market_db as db


ROOT = Path(__file__).resolve().parents[1] / 'Backend' / 'Controller'
CODES = ['onTime', 'asDescribed', 'friendly', 'wellPacked']
LEGACY = ['准时', '描述相符', '态度好', '包装仔细']


def _lift(filename, names, scope):
    tree = ast.parse((ROOT / filename).read_text())
    for name in names:
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
        exec(compile(ast.Module(body=[node], type_ignores=[]), filename, 'exec'), scope)


class _DbCase(unittest.TestCase):
    def setUp(self):
        self.engine = create_engine('sqlite:///:memory:')
        db.Base.metadata.create_all(self.engine)
        self.sessions = sessionmaker(bind=self.engine)
        self.patcher = patch.object(db, 'Session', self.sessions)
        self.patcher.start()
        self.addCleanup(self.patcher.stop)
        self.addCleanup(self.engine.dispose)


class ReviewTagCodesTest(_DbCase):
    def setUp(self):
        super().setUp()
        for name in ('seller', 'buyer'):
            db.db_create_user(name, 'secret-password', 'user', email='x@example.test', display_name=name.title())
        self.listing_id = db.create_listing('seller', 'Desk lamp', 'warm light', 12.0, 'furniture', 'dm')

    def open_deal(self):
        with self.sessions() as s:
            d = db.Deal(listing_id=self.listing_id, seller='seller', buyer='buyer', status='open')
            s.add(d); s.commit()
            return d.id

    def test_codes_are_accepted_and_returned_unchanged(self):
        deal = self.open_deal()
        review, err = db.post_review(deal, 'buyer', 5, ['onTime', 'wellPacked'], 'great')
        self.assertIsNone(err)
        self.assertEqual(review['tags'], ['onTime', 'wellPacked'])

    def test_legacy_chinese_tags_are_written_as_codes(self):
        deal = self.open_deal()
        review, err = db.post_review(deal, 'buyer', 4, LEGACY, '')
        self.assertIsNone(err)
        self.assertEqual(review['tags'], CODES)
        with self.sessions() as s:
            stored = s.query(db.Review).filter_by(deal_id=deal, from_user='buyer').one()
            self.assertEqual(json.loads(stored.tags), CODES, 'the row itself holds codes, not Chinese')

    def test_mixed_legacy_and_code_tags_normalise(self):
        deal = self.open_deal()
        review, err = db.post_review(deal, 'seller', 5, ['准时', 'friendly'], '')
        self.assertIsNone(err)
        self.assertEqual(review['tags'], ['onTime', 'friendly'])

    def test_unknown_tag_is_rejected(self):
        deal = self.open_deal()
        review, err = db.post_review(deal, 'buyer', 5, ['onTime', 'rude'], '')
        self.assertIsNone(review)
        self.assertEqual(err, 'bad_tag')

    def test_rows_written_before_the_migration_read_back_as_codes(self):
        deal = self.open_deal()
        with self.sessions() as s:
            # Both sides reviewed so the blind window does not hide them.
            s.add(db.Review(deal_id=deal, from_user='buyer', to_user='seller', rating=5,
                            tags=json.dumps(['准时', '包装仔细'], ensure_ascii=False)))
            s.add(db.Review(deal_id=deal, from_user='seller', to_user='buyer', rating=4,
                            tags=json.dumps(['态度好'], ensure_ascii=False)))
            s.commit()
        seller_side = db.get_reviews_for_user('seller')
        self.assertEqual(seller_side['count'], 1)
        self.assertEqual(seller_side['reviews'][0]['tags'], ['onTime', 'wellPacked'])
        buyer_side = db.get_reviews_for_user('buyer')
        self.assertEqual(buyer_side['reviews'][0]['tags'], ['friendly'])

    def test_normalize_handles_bad_input(self):
        self.assertEqual(db.normalize_review_tags('not json'), [])
        self.assertEqual(db.normalize_review_tags('{"a": 1}'), [])
        self.assertEqual(db.normalize_review_tags(None), [])
        self.assertEqual(db.normalize_review_tags(['准时', 'x']), ['onTime', 'x'])


class CategoryLabelZhTest(_DbCase):
    def setUp(self):
        super().setUp()
        db.db_create_user('admin', 'secret-password', 'admin', email='a@example.test', display_name='Admin')
        manager = SimpleNamespace(
            validate_session=lambda token: db.db_get_user(token),
            check_permission=lambda username, perm: username == 'admin',
        )
        scope = dict(__name__='Backend.Controller.category_test_routes', __package__='Backend.Controller',
                     wraps=wraps, session=session, request=request, jsonify=jsonify,
                     user_manager=manager, market_db=db,
                     market_bp=Blueprint('test_market', __name__, url_prefix='/api/market'))
        _lift('auth_controller.py', ['login_required', 'admin_required'], scope)
        _lift('market_controller.py', ['_err', 'create_category', 'update_category', 'list_all_categories'], scope)
        app = Flask(__name__)
        app.secret_key = 'test-only'
        app.register_blueprint(scope['market_bp'])
        self.client = app.test_client()
        with self.client.session_transaction() as s:
            s['session_token'] = 'admin'

    def test_create_without_label_zh_is_a_clear_400(self):
        r = self.client.post('/api/market/categories', json={'slug': 'decor', 'label': 'Decor'})
        self.assertEqual(r.status_code, 400)
        body = r.get_json()
        self.assertFalse(body['ok'])
        self.assertEqual(body['code'], 'LABEL_ZH_REQUIRED')
        self.assertIn('label_zh', body['error'])
        self.assertNotIn('decor', [c['slug'] for c in db.get_categories(active_only=False)])

    def test_create_with_blank_label_zh_is_rejected(self):
        r = self.client.post('/api/market/categories', json={'slug': 'decor', 'label': 'Decor', 'label_zh': '   '})
        self.assertEqual(r.status_code, 400)
        self.assertEqual(r.get_json()['code'], 'LABEL_ZH_REQUIRED')

    def test_create_with_both_labels_succeeds(self):
        r = self.client.post('/api/market/categories',
                             json={'slug': 'decor', 'label': 'Decor', 'label_zh': '家居装饰', 'icon': 'fa-home'})
        self.assertEqual(r.status_code, 201)
        cat = r.get_json()['category']
        self.assertEqual((cat['slug'], cat['label'], cat['label_zh']), ('decor', 'Decor', '家居装饰'))

    def test_update_requires_label_zh_too(self):
        db.upsert_category('decor', 'Decor', 0, True, 'fa-home', '家居装饰')
        r = self.client.put('/api/market/categories/decor', json={'label': 'Home decor'})
        self.assertEqual(r.status_code, 400)
        self.assertEqual(r.get_json()['code'], 'LABEL_ZH_REQUIRED')
        r = self.client.put('/api/market/categories/decor', json={'label': 'Home decor', 'label_zh': '家饰'})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.get_json()['category']['label_zh'], '家饰')

    def test_existing_row_without_label_zh_still_lists(self):
        # A row from before the rule: the API keeps serving it with an empty
        # label_zh so the client can fall back to the English label.
        db.upsert_category('legacy', 'Legacy', 0, True, 'fa-tag', '')
        r = self.client.get('/api/market/categories/all')
        self.assertEqual(r.status_code, 200)
        row = next(c for c in r.get_json()['categories'] if c['slug'] == 'legacy')
        self.assertEqual(row['label_zh'], '')


if __name__ == '__main__':
    unittest.main()
