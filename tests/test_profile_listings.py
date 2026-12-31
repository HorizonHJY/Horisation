"""Run: /opt/homebrew/bin/python3.11 -m pytest tests/test_profile_listings.py -v

GET /api/market/user/<username> — the listings on a public profile page:

- returns active, reserved and sold rows; paused and removed never appear;
- active/reserved come first (newest first), sold last (newest first);
- sold rows lose their contact text for anyone but the seller; who a
  reserved item is held for is only shown to the seller and that buyer.

GET /api/market/listings/<id> (the detail a profile card opens) applies the
same sold-contact policy, so a guest cannot read from the detail what the
list withheld.
"""
import ast
from datetime import datetime, timedelta, timezone
from functools import wraps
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
from Backend.Controller import market_db as db


ROOT = Path(__file__).resolve().parents[1] / 'Backend' / 'Controller'


def _lift(filename, names, scope):
    tree = ast.parse((ROOT / filename).read_text())
    for name in names:
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
        exec(compile(ast.Module(body=[node], type_ignores=[]), filename, 'exec'), scope)


class ProfileListingsTest(unittest.TestCase):
    def setUp(self):
        self.engine = create_engine('sqlite:///:memory:')
        db.Base.metadata.create_all(self.engine)
        self.sessions = sessionmaker(bind=self.engine)
        moderation_db.Base.metadata.create_all(self.engine)
        moderation_patcher = patch.object(moderation_db, 'Session', self.sessions)
        moderation_patcher.start()
        self.addCleanup(moderation_patcher.stop)
        self.patcher = patch.object(db, 'Session', self.sessions)
        self.patcher.start()
        self.addCleanup(self.patcher.stop)
        self.addCleanup(self.engine.dispose)
        for name in ('seller', 'buyer', 'other'):
            db.db_create_user(name, 'secret-password', 'user', email='x@example.test', display_name=name.title())
        # Oldest first so "newest first" is observable: ids carry the status.
        t0 = datetime(2026, 12, 1, tzinfo=timezone.utc)
        plan = [('sold_old', 'sold'), ('active_old', 'active'), ('paused', 'paused'), ('reserved', 'reserved'),
                ('removed', 'removed'), ('sold_new', 'sold'), ('active_new', 'active')]
        with self.sessions() as s:
            for i, (title, status) in enumerate(plan):
                s.add(db.Listing(id=title, seller_username='seller', title=title, description='d', price=1.0,
                                 category='other', contact='wechat: seller', status=status,
                                 reserved_for='buyer' if status == 'reserved' else None,
                                 created_at=t0 + timedelta(hours=i), updated_at=t0 + timedelta(hours=i)))
            s.commit()
        manager = SimpleNamespace(validate_session=lambda token: db.db_get_user(token))
        scope = dict(__name__='Backend.Controller.profile_test_routes', __package__='Backend.Controller',
                     wraps=wraps, session=session, request=request, jsonify=jsonify,
                     exclude_for=exclude_for, content_blocked=content_blocked,
                     user_manager=manager, market_db=db,
                     market_bp=Blueprint('test_market', __name__, url_prefix='/api/market'))
        _lift('auth_controller.py', ['login_optional'], scope)
        scope['_err'] = lambda code, msg, status=400: (jsonify({'ok': False, 'code': code, 'error': msg}), status)
        _lift('market_controller.py', ['_exclusion', '_visible'], scope)
        _lift('market_controller.py', ['_redact_reserved_for', '_for_viewer', 'user_listings', 'get_listing'], scope)
        app = Flask(__name__)
        app.secret_key = 'test-only'
        app.register_blueprint(scope['market_bp'])
        self.client = app.test_client()

    def login(self, who):
        with self.client.session_transaction() as s:
            s['session_token'] = who

    def rows(self):
        r = self.client.get('/api/market/user/seller')
        self.assertEqual(r.status_code, 200)
        return r.get_json()['listings']

    def test_status_set_and_order(self):
        ids = [l['id'] for l in self.rows()]
        self.assertEqual(ids, ['active_new', 'reserved', 'active_old', 'sold_new', 'sold_old'])
        self.assertNotIn('paused', ids)
        self.assertNotIn('removed', ids)

    def test_db_helper_matches_route(self):
        self.assertEqual([l['id'] for l in db.get_profile_listings_by_user('seller')],
                         ['active_new', 'reserved', 'active_old', 'sold_new', 'sold_old'])
        self.assertEqual(db.get_profile_listings_by_user('nobody'), [])

    def test_sold_rows_hide_contact_from_everyone_but_the_seller(self):
        by_id = {l['id']: l for l in self.rows()}                      # guest
        self.assertEqual(by_id['sold_new']['contact'], '')
        self.assertEqual(by_id['active_new']['contact'], 'wechat: seller')
        self.login('other')
        by_id = {l['id']: l for l in self.rows()}
        self.assertEqual(by_id['sold_old']['contact'], '')
        self.login('seller')
        by_id = {l['id']: l for l in self.rows()}
        self.assertEqual(by_id['sold_old']['contact'], 'wechat: seller')

    def detail(self, listing_id):
        r = self.client.get(f'/api/market/listings/{listing_id}?track=0')
        self.assertEqual(r.status_code, 200)
        return r.get_json()['listing']

    def test_detail_hides_sold_contact_from_everyone_but_the_seller(self):
        # Guest: sold contact withheld, active contact still shown.
        self.assertEqual(self.detail('sold_new')['contact'], '')
        self.assertEqual(self.detail('active_new')['contact'], 'wechat: seller')
        self.login('other')
        self.assertEqual(self.detail('sold_old')['contact'], '')
        self.login('buyer')
        self.assertEqual(self.detail('sold_old')['contact'], '')
        self.login('seller')
        self.assertEqual(self.detail('sold_old')['contact'], 'wechat: seller')
        self.assertEqual(self.detail('sold_old')['status'], 'sold')

    def test_detail_track_zero_does_not_count_a_view(self):
        before = self.detail('active_new')['view_count']
        self.assertEqual(self.detail('active_new')['view_count'], before)

    def test_reserved_for_is_redacted_except_for_seller_and_buyer(self):
        self.assertIsNone(next(l for l in self.rows() if l['id'] == 'reserved')['reserved_for'])   # guest
        self.login('other')
        self.assertIsNone(next(l for l in self.rows() if l['id'] == 'reserved')['reserved_for'])
        self.login('buyer')
        self.assertEqual(next(l for l in self.rows() if l['id'] == 'reserved')['reserved_for'], 'buyer')
        self.login('seller')
        self.assertEqual(next(l for l in self.rows() if l['id'] == 'reserved')['reserved_for'], 'buyer')


if __name__ == '__main__':
    unittest.main()
