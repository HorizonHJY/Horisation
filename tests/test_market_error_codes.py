"""Run: /opt/homebrew/bin/python3.11 -m pytest tests/test_market_error_codes.py -v

Market i18n (PR-D) backend contract: every failed response from the
listing, wanted, meetup, review and category routes carries a
machine-readable `code` next to the English `error` sentence, so a
bilingual client can translate it (frontend errors.<code>) while older
clients keep printing `error`.

Two layers:

- a static scan of market_controller.py: every `{'ok': False, ...}` literal
  returned from a route must either be built by `_err(...)` or include a
  `'code'` key. Routes listed in EXCEPTIONS are the documented budget;
- live requests through the same lifted-route harness as the other market
  tests, proving the code reaches the wire with the status and text
  unchanged.
"""
import ast
from functools import wraps
from pathlib import Path
import sys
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
CONTROLLER = ROOT / 'market_controller.py'

# Documented exceptions: route function -> why its error body has no code.
EXCEPTIONS = {
    # The AI service's own failure is passed through with `error_kind` and
    # `retryable`; the plan gives it `AI_FAILED` in the AI phase (phase 7).
    'autofill_listing_route': 'AI result passthrough carries error_kind/retryable instead',
    # Sublets are a separate module with Chinese messages; phase 2 of the
    # plan migrates them together with Sublets.jsx, not in the Market PRs.
    'get_sublet_route': 'sublets module, separate migration',
    'create_sublet_route': 'sublets module, separate migration',
    'update_sublet_route': 'sublets module, separate migration',
    'delete_sublet_route': 'sublets module, separate migration',
    'mark_sublet_taken_route': 'sublets module, separate migration',
    'reopen_sublet_route': 'sublets module, separate migration',
}
# 14 sublet bodies + the AI passthrough today; shrink this as they migrate.
# The housing/listing_type validation adds two more sublet bodies.
MAX_UNCODED_BODIES = 17


def _dict_has_key(node, key):
    return any(isinstance(k, ast.Constant) and k.value == key for k in node.keys)


def _uncoded_error_bodies():
    """(function, line) for every returned `{'ok': False, ...}` literal that
    lacks a 'code' key. `_err(...)` calls never appear here because they are
    not dict literals; the helper itself is excluded by name."""
    tree = ast.parse(CONTROLLER.read_text())
    found = []
    for fn in [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name != '_err']:
        for node in ast.walk(fn):
            if not isinstance(node, ast.Dict):
                continue
            ok_false = any(isinstance(k, ast.Constant) and k.value == 'ok'
                           and isinstance(v, ast.Constant) and v.value is False
                           for k, v in zip(node.keys, node.values))
            if ok_false and not _dict_has_key(node, 'code'):
                found.append((fn.name, node.lineno))
    return found


class ErrorCodeScanTest(unittest.TestCase):
    def test_every_market_error_body_carries_a_code_or_is_a_documented_exception(self):
        uncoded = _uncoded_error_bodies()
        stray = [(fn, line) for fn, line in uncoded if fn not in EXCEPTIONS]
        self.assertEqual(stray, [], 'error bodies without a code outside the documented exceptions')
        self.assertLessEqual(len(uncoded), MAX_UNCODED_BODIES,
                             'exception budget exceeded; add a code or document the route')

    def test_exceptions_are_real_routes(self):
        tree = ast.parse(CONTROLLER.read_text())
        names = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
        self.assertTrue(set(EXCEPTIONS) <= names, set(EXCEPTIONS) - names)

    def test_err_helper_bodies_match_the_wire_shape(self):
        src = CONTROLLER.read_text()
        self.assertIn("body = {'ok': False, 'code': code, 'error': message}", src)


def _lift(filename, names, scope):
    tree = ast.parse((ROOT / filename).read_text())
    for name in names:
        node = next(n for n in tree.body
                    if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == name)
        exec(compile(ast.Module(body=[node], type_ignores=[]), filename, 'exec'), scope)


class _RouteCase(unittest.TestCase):
    ROUTES = []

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
        for name in ('seller', 'buyer', 'other'):
            db.db_create_user(name, 'secret-password', 'user', email='x@example.test', display_name=name.title())
        # With no categories seeded every slug is valid; seed one so the
        # category rule has something to reject.
        db.upsert_category('furniture', 'Furniture', 0, True, 'fa-couch', '家具')
        # Socket fan-out and web push are stubbed the same way as in
        # test_meetup_lifecycle: the codes are what is under test here.
        quiet = SimpleNamespace(emit=lambda *a, **k: None)
        modules = patch.dict(sys.modules, {
            'Backend.Controller.socketio_instance': SimpleNamespace(socketio=quiet, connected_users={}),
            'Backend.Controller.friends_socket': SimpleNamespace(_schedule_push=lambda *a, **k: None),
            'Backend.Controller.online_registry': SimpleNamespace(is_online=lambda u: True),
        })
        modules.start()
        self.addCleanup(modules.stop)
        manager = SimpleNamespace(validate_session=lambda token: db.db_get_user(token),
                                  check_permission=lambda username, perm: False)
        self.scope = dict(__name__='Backend.Controller.error_code_test_routes', __package__='Backend.Controller',
                          wraps=wraps, session=session, request=request, jsonify=jsonify,
                     exclude_for=exclude_for, content_blocked=content_blocked,
                          user_manager=manager, market_db=db, MAX_IMAGES=3,
                          BULK_MAX_IDS=100, _BULK_ACTIONS=('pause', 'unpause', 'delete'),
                          market_bp=Blueprint('test_market', __name__, url_prefix='/api/market'))
        _lift('auth_controller.py', ['login_required', 'login_optional'], self.scope)
        _lift('market_controller.py', ['_exclusion', '_visible'], self.scope)
        _lift('market_controller.py', ['_err', '_FieldError', '_field_err', '_validate_listing_fields',
                                       '_parse_price', '_parse_wanted_body', '_delete_one',
                                       '_pause_one', '_unpause_one', '_close_listing_offers'] + self.ROUTES, self.scope)
        app = Flask(__name__)
        app.secret_key = 'test-only'
        app.register_blueprint(self.scope['market_bp'])
        self.client = app.test_client()

    def as_user(self, username):
        with self.client.session_transaction() as s:
            s['session_token'] = username

    def assertCoded(self, resp, status, code, error_contains=None):
        body = resp.get_json()
        self.assertEqual(resp.status_code, status, body)
        self.assertFalse(body['ok'])
        self.assertEqual(body['code'], code)
        self.assertIsInstance(body['error'], str)
        if error_contains:
            self.assertIn(error_contains, body['error'])
        return body


class OfferRouteCodesTest(_RouteCase):
    ROUTES = ['_send_meetup_card', '_send_market_card', '_offer_payload', '_notify_offer_update',
              '_push_other_party', 'propose_offer', 'respond_offer']

    def setUp(self):
        super().setUp()
        self.lid = db.create_listing('seller', 'Desk lamp', '', 12, 'furniture', 'dm')
        self.as_user('buyer')

    def test_offer_codes_and_interpolation_params_reach_wire(self):
        url = f'/api/market/listings/{self.lid}/offers'
        self.assertCoded(self.client.post(url, json={'amount': 10}), 403, 'NOT_NEGOTIABLE')
        db.update_listing(self.lid, 'seller', negotiable=True)
        body = self.assertCoded(self.client.post(url, json={'amount': 24.01}), 400, 'OFFER_TOO_HIGH')
        self.assertEqual(body['params'], {'max': 24})
        created = self.client.post(url, json={'amount': 10})
        self.assertEqual(created.status_code, 201, created.get_json())
        oid = created.get_json()['offer']['id']
        self.as_user('seller')
        response = f'/api/market/offers/{oid}/respond'
        self.assertEqual(self.client.post(response, json={'action': 'decline'}).status_code, 200)
        body = self.assertCoded(self.client.post(response, json={'action': 'accept'}), 409, 'OFFER_NOT_PENDING')
        self.assertEqual(body['params'], {'status': 'declined'})


class ListingRouteCodesTest(_RouteCase):
    ROUTES = ['update_listing', 'delete_listing', 'restore_listing', 'pause_listing_route',
              'unpause_listing_route', 'reserve_listing_route', 'unreserve_listing_route',
              'send_interest_route', 'bulk_listings_route']

    def setUp(self):
        super().setUp()
        self.lid = db.create_listing('seller', 'Desk lamp', 'warm light', 12.0, 'furniture', 'dm')

    def test_edit_validation_codes_keep_the_english_sentence(self):
        self.as_user('seller')
        r = self.client.put(f'/api/market/listings/{self.lid}', json={'title': '   '})
        self.assertCoded(r, 400, 'TITLE_REQUIRED', 'Title is required.')
        r = self.client.put(f'/api/market/listings/{self.lid}', json={'title': 'x' * 101})
        body = self.assertCoded(r, 400, 'TITLE_TOO_LONG', 'at most 100')
        self.assertEqual(body['params'], {'max': 100})
        r = self.client.put(f'/api/market/listings/{self.lid}', json={'price': 'abc'})
        self.assertCoded(r, 400, 'PRICE_INVALID', 'Price must be a number.')
        r = self.client.put(f'/api/market/listings/{self.lid}', json={'delivery_fee': -1})
        self.assertCoded(r, 400, 'DELIVERY_FEE_INVALID', 'cannot be negative')
        r = self.client.put(f'/api/market/listings/{self.lid}', json={'category': 'nope'})
        self.assertCoded(r, 400, 'INVALID_CATEGORY')
        r = self.client.put(f'/api/market/listings/{self.lid}', json={'status': 'sold'})
        self.assertCoded(r, 400, 'STATUS_VIA_ACTION')
        r = self.client.put(f'/api/market/listings/{self.lid}', json={'condition': 'mint'})
        self.assertCoded(r, 400, 'INVALID_CONDITION')

    def test_ownership_and_state_codes(self):
        self.as_user('other')
        self.assertCoded(self.client.put(f'/api/market/listings/{self.lid}', json={'title': 'Hi'}),
                         404, 'LISTING_NOT_FOUND', 'permission denied')
        self.assertCoded(self.client.delete(f'/api/market/listings/{self.lid}'), 404, 'LISTING_NOT_FOUND')
        self.assertCoded(self.client.put(f'/api/market/listings/{self.lid}/reserve'), 403, 'SELLER_ONLY')
        self.assertCoded(self.client.put(f'/api/market/listings/{self.lid}/unreserve'), 403, 'SELLER_ONLY')
        self.assertCoded(self.client.put('/api/market/listings/nope/reserve'), 404, 'LISTING_NOT_FOUND')
        self.as_user('seller')
        self.assertCoded(self.client.post(f'/api/market/listings/{self.lid}/restore'), 404, 'RESTORE_NOT_ALLOWED')
        self.assertCoded(self.client.put(f'/api/market/listings/{self.lid}/unreserve'), 400, 'NOT_RESERVED')
        self.assertCoded(self.client.post(f'/api/market/listings/{self.lid}/unpause'), 400, 'NOT_PAUSED')
        self.assertCoded(self.client.put(f'/api/market/listings/{self.lid}/reserve', json={'buyer': 'seller'}),
                         400, 'RESERVE_SELF')
        self.assertCoded(self.client.put(f'/api/market/listings/{self.lid}/reserve', json={'buyer': 'ghost'}),
                         400, 'USER_NOT_FOUND')
        self.assertCoded(self.client.post(f'/api/market/listings/{self.lid}/interest'), 400, 'OWN_LISTING')
        self.assertEqual(self.client.post(f'/api/market/listings/{self.lid}/pause').status_code, 200)
        self.assertCoded(self.client.post(f'/api/market/listings/{self.lid}/pause'), 400, 'PAUSE_NOT_ALLOWED')
        self.as_user('buyer')
        self.assertCoded(self.client.post(f'/api/market/listings/{self.lid}/interest'), 400, 'LISTING_UNAVAILABLE')

    def test_bulk_body_codes_and_skipped_rows(self):
        self.as_user('seller')
        self.assertCoded(self.client.post('/api/market/listings/bulk', json={'action': 'burn', 'ids': ['x']}),
                         400, 'BULK_ACTION_INVALID')
        self.assertCoded(self.client.post('/api/market/listings/bulk', json={'action': 'pause', 'ids': []}),
                         400, 'BULK_IDS_REQUIRED')
        body = self.assertCoded(self.client.post('/api/market/listings/bulk',
                                                 json={'action': 'pause', 'ids': ['x'] * 101}),
                                400, 'BULK_TOO_MANY')
        self.assertEqual(body['params'], {'max': 100})
        self.assertCoded(self.client.post('/api/market/listings/bulk', json={'action': 'pause', 'ids': [1]}),
                         400, 'BULK_IDS_TYPE')
        r = self.client.post('/api/market/listings/bulk', json={'action': 'unpause', 'ids': [self.lid, 'ghost']})
        self.assertEqual(r.status_code, 200)
        skipped = {row['id']: row for row in r.get_json()['skipped']}
        self.assertEqual(skipped[self.lid]['code'], 'NOT_PAUSED')
        self.assertEqual(skipped[self.lid]['reason'], 'Listing is not paused.')
        self.assertEqual(skipped['ghost']['code'], 'LISTING_NOT_FOUND')


class ReviewAndWantedCodesTest(_RouteCase):
    ROUTES = ['post_deal_review', 'create_wanted', 'update_wanted', 'mark_wanted_fulfilled',
              'reopen_wanted_route', 'delete_wanted', 'get_wanted']

    def setUp(self):
        super().setUp()
        self.scope['xp_db'] = SimpleNamespace(award=lambda *a, **k: None, award_review_xp=lambda *a, **k: None)
        self.lid = db.create_listing('seller', 'Desk lamp', 'warm light', 12.0, 'furniture', 'dm')
        with self.sessions() as s:
            d = db.Deal(listing_id=self.lid, seller='seller', buyer='buyer', status='open')
            s.add(d); s.commit()
            self.deal = d.id

    def test_review_codes(self):
        self.as_user('other')
        self.assertCoded(self.client.post(f'/api/market/deals/{self.deal}/review', json={'rating': 'x'}),
                         400, 'RATING_INVALID')
        self.assertCoded(self.client.post(f'/api/market/deals/{self.deal}/review', json={'rating': 5}),
                         403, 'NOT_DEAL_PARTY')
        self.assertCoded(self.client.post('/api/market/deals/nope/review', json={'rating': 5}),
                         404, 'DEAL_NOT_FOUND')
        self.as_user('buyer')
        self.assertCoded(self.client.post(f'/api/market/deals/{self.deal}/review', json={'rating': 9}),
                         400, 'RATING_RANGE')
        self.assertCoded(self.client.post(f'/api/market/deals/{self.deal}/review',
                                          json={'rating': 5, 'tags': ['rude']}), 400, 'BAD_TAG')
        self.assertEqual(self.client.post(f'/api/market/deals/{self.deal}/review',
                                          json={'rating': 5}).status_code, 201)
        self.assertCoded(self.client.post(f'/api/market/deals/{self.deal}/review', json={'rating': 5}),
                         409, 'ALREADY_REVIEWED', 'already reviewed')

    def test_wanted_codes(self):
        self.as_user('buyer')
        self.assertCoded(self.client.post('/api/market/wanted', json={'description': 'x'}), 400, 'TITLE_REQUIRED')
        self.assertCoded(self.client.post('/api/market/wanted', json={'title': 'x'}), 400, 'DESCRIPTION_REQUIRED')
        self.assertCoded(self.client.post('/api/market/wanted',
                                          json={'title': 'x', 'description': 'y', 'category': 'nope'}),
                         400, 'INVALID_CATEGORY')
        self.assertCoded(self.client.post('/api/market/wanted',
                                          json={'title': 'x', 'description': 'y', 'category': 'furniture',
                                                'price_min': 9, 'price_max': 1}),
                         400, 'PRICE_RANGE', 'Minimum price')
        r = self.client.post('/api/market/wanted', json={'title': 'Chair', 'description': 'any', 'category': 'furniture'})
        self.assertEqual(r.status_code, 201)
        wid = r.get_json()['item']['id']
        self.assertCoded(self.client.get('/api/market/wanted/nope'), 404, 'WANTED_NOT_FOUND')
        self.assertCoded(self.client.post(f'/api/market/wanted/{wid}/reopen'), 400, 'WANTED_NOT_FULFILLED')
        self.as_user('other')
        self.assertCoded(self.client.put(f'/api/market/wanted/{wid}', json={'title': 'a', 'description': 'b', 'category': 'furniture'}),
                         404, 'WANTED_NOT_FOUND', 'Not yours')
        self.assertCoded(self.client.post(f'/api/market/wanted/{wid}/fulfilled'), 400, 'WANTED_NOT_OPEN')
        self.assertCoded(self.client.delete(f'/api/market/wanted/{wid}'), 404, 'WANTED_NOT_FOUND')


class MeetupCodesTest(_RouteCase):
    ROUTES = ['_send_meetup_card', '_meetup_update_payload', '_push_other_party',
              'propose_meetup', 'respond_meetup', 'cancel_meetup', 'meetup_ics', 'delete_meetup_history']

    def setUp(self):
        super().setUp()
        self.lid = db.create_listing('seller', 'Desk lamp', 'warm light', 12.0, 'furniture', 'dm')

    def test_proposal_codes(self):
        from datetime import datetime, timedelta, timezone
        self.as_user('buyer')
        post = lambda body: self.client.post('/api/market/meetup', json=body)
        self.assertCoded(post({}), 400, 'MEETUP_FIELDS_REQUIRED')
        self.assertCoded(post({'listing_id': 'nope', 'at': '2030-01-01T10:00:00'}), 404, 'LISTING_NOT_FOUND')
        self.assertCoded(post({'listing_id': self.lid, 'at': 'yesterday'}), 400, 'MEETUP_TIME_INVALID')
        self.assertCoded(post({'listing_id': self.lid, 'at': '2001-01-01T10:00:00'}), 400, 'MEETUP_TIME_PAST')
        far = (datetime.now(timezone.utc) + timedelta(days=db.MAX_MEETUP_DAYS + 2)).isoformat()
        body = self.assertCoded(post({'listing_id': self.lid, 'at': far}), 400, 'MEETUP_TOO_FAR')
        self.assertEqual(body['params'], {'days': db.MAX_MEETUP_DAYS})
        self.as_user('seller')
        self.assertCoded(post({'listing_id': self.lid, 'at': '2030-01-01T10:00:00'}), 400, 'MEETUP_BUYER_REQUIRED')
        self.assertCoded(post({'listing_id': self.lid, 'at': '2030-01-01T10:00:00', 'buyer': 'ghost'}),
                         400, 'BUYER_NOT_FOUND')

    def test_respond_cancel_and_ics_codes(self):
        from datetime import datetime, timedelta, timezone
        at = (datetime.now(timezone.utc) + timedelta(days=2)).replace(microsecond=0)
        m = db.create_meetup(self.lid, 'seller', 'buyer', 'buyer', at.replace(tzinfo=None))
        mid = m['id']
        self.as_user('buyer')
        self.assertCoded(self.client.post(f'/api/market/meetup/{mid}/respond', json={'action': 'maybe'}),
                         400, 'MEETUP_ACTION_INVALID')
        self.assertCoded(self.client.post('/api/market/meetup/nope/respond', json={'action': 'accept'}),
                         404, 'MEETUP_NOT_FOUND')
        self.assertCoded(self.client.post(f'/api/market/meetup/{mid}/respond', json={'action': 'accept'}),
                         400, 'MEETUP_SELF_RESPOND')
        self.assertCoded(self.client.get(f'/api/market/meetup/{mid}.ics'), 400, 'MEETUP_NOT_ACCEPTED')
        self.assertCoded(self.client.post('/api/market/meetups/delete', json={'ids': []}), 400, 'MEETUP_IDS_INVALID')
        self.as_user('other')
        self.assertCoded(self.client.post(f'/api/market/meetup/{mid}/respond', json={'action': 'accept'}),
                         403, 'NOT_PARTICIPANT')
        self.assertCoded(self.client.post(f'/api/market/meetup/{mid}/cancel'), 403, 'NOT_PARTICIPANT')
        self.assertCoded(self.client.get(f'/api/market/meetup/{mid}.ics'), 403, 'NOT_PARTICIPANT')
        self.as_user('seller')
        self.assertEqual(self.client.post(f'/api/market/meetup/{mid}/cancel').status_code, 200)
        body = self.assertCoded(self.client.post(f'/api/market/meetup/{mid}/cancel'), 409, 'MEETUP_ALREADY',
                                'already cancelled')
        self.assertEqual(body['params'], {'status': 'cancelled'})
        self.assertCoded(self.client.post(f'/api/market/meetup/{mid}/respond', json={'action': 'accept'}),
                         409, 'MEETUP_NOT_PENDING')


if __name__ == '__main__':
    unittest.main()
