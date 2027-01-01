"""Offer contract against the real DB and AST-lifted Flask routes (no user-store boot)."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from functools import wraps
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Barrier
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from flask import Blueprint, Flask, jsonify, request, session
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker
from sqlalchemy.schema import CreateTable

from Backend.Controller import moderation_db
from Backend.Service.visibility import exclude_for
from Backend.Service.content_filter import check as content_blocked
from Backend.Controller import market_db as db
from tests.test_meetup_lifecycle import Recorder
from tests.test_horizon_listing_edit import _lift


OFFER_HELPERS = ['_err', '_send_meetup_card', '_send_market_card', '_offer_payload', '_notify_offer_update',
                 '_push_other_party', '_close_listing_offers', '_listing_card', '_notify_deal']
OFFER_ROUTES = ['propose_offer', 'respond_offer', 'withdraw_offer', 'my_offers', 'listing_offers']


class OfferLifecycleTest(unittest.TestCase):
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
        for name, role in [('seller', 'user'), ('buyer', 'user'), ('buyer2', 'user'),
                           ('stranger', 'user'), ('boss', 'horizon')]:
            db.db_create_user(name, 'secret-password', role, email='x@example.test', display_name=name.title())
        self.lid = db.create_listing('seller', 'Desk lamp', 'warm light', 12.0, 'furniture', 'dm', negotiable=True)
        self.fixed = db.create_listing('seller', 'Chair', 'oak', 30.0, 'furniture', 'dm')
        self.rec = Recorder()
        modules = patch.dict(sys.modules, {
            'Backend.Controller.socketio_instance': SimpleNamespace(socketio=self.rec.socketio),
            'Backend.Controller.friends_socket': SimpleNamespace(_schedule_push=self.rec._schedule_push),
            'Backend.Controller.online_registry': SimpleNamespace(is_online=self.rec.is_online),
        })
        modules.start()
        self.addCleanup(modules.stop)
        manager = SimpleNamespace(validate_session=lambda token: db.db_get_user(token),
                                  check_permission=lambda me, perm: me == 'boss')
        self.scope = dict(__name__='Backend.Controller.offer_test_routes', __package__='Backend.Controller',
                          wraps=wraps, session=session, request=request, jsonify=jsonify,
                     exclude_for=exclude_for, content_blocked=content_blocked,
                          market_db=db, user_manager=manager, BULK_MAX_IDS=100,
                          _BULK_ACTIONS=('pause', 'unpause', 'delete'),
                          r2_manager=SimpleNamespace(delete_image=lambda key: True),
                          xp_db=SimpleNamespace(award=lambda *a: None),
                          market_bp=Blueprint('test_market', __name__, url_prefix='/api/market'))
        _lift('auth_controller.py', ['login_required', 'login_optional'], self.scope)
        _lift('market_controller.py', ['_exclusion', '_visible'], self.scope)
        _lift('market_controller.py', OFFER_HELPERS + ['_FieldError', '_field_err', '_validate_listing_fields',
              '_redact_reserved_for', '_for_viewer', 'get_listing', 'user_listings', '_delete_one', '_pause_one', '_unpause_one', 'update_listing', 'mark_sold', 'delete_listing',
              'pause_listing_route', 'bulk_listings_route', 'unreserve_listing_route', 'my_listings'] + OFFER_ROUTES,
              self.scope)
        app = Flask(__name__)
        app.secret_key = 'test-only'
        app.register_blueprint(self.scope['market_bp'])
        self.client = app.test_client()

    def as_user(self, username):
        with self.client.session_transaction() as sess:
            sess.clear()
            if username:
                sess['session_token'] = username

    def propose(self, buyer='buyer', amount=10, listing=None, **extra):
        self.as_user(buyer)
        return self.client.post(f'/api/market/listings/{listing or self.lid}/offers',
                                json={'amount': amount, **extra})

    def offer(self, buyer='buyer', amount=10, listing=None):
        resp = self.propose(buyer, amount, listing)
        self.assertEqual(resp.status_code, 201, resp.get_json())
        return resp.get_json()['offer']

    def respond(self, oid, action='accept', who='seller'):
        self.as_user(who)
        return self.client.post(f'/api/market/offers/{oid}/respond', json={'action': action})

    def withdraw(self, oid, who='buyer'):
        self.as_user(who)
        return self.client.post(f'/api/market/offers/{oid}/withdraw', json={})

    def mine(self, who, role='all'):
        self.as_user(who)
        resp = self.client.get(f'/api/market/offers/mine?role={role}')
        self.assertEqual(resp.status_code, 200, resp.get_json())
        return resp.get_json()['offers']

    def assert_code(self, resp, http_status, code, **params):
        data = resp.get_json()
        self.assertEqual(resp.status_code, http_status, data)
        self.assertIs(data['ok'], False)
        self.assertEqual(data['code'], code)
        self.assertIsInstance(data['error'], str)
        if params:
            self.assertEqual(data['params'], params)
        return data

    def cards(self, buyer='buyer'):
        out = []
        for msg in db.get_chat_history('seller', buyer)['messages']:
            if msg['content'].startswith('[sys:offer'):
                kind, _, payload = msg['content'][5:].partition(']')
                out.append((kind, json.loads(payload)))
        return out

    def expire(self, oid):
        with self.sessions() as sess:
            sess.query(db.ListingOffer).filter_by(id=oid).update({
                'expires_at': datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(seconds=1)})
            sess.commit()

    def test_create_ttl_snapshot_card_socket_and_display_name_push(self):
        self.assert_code(self.propose(None), 401, 'LOGIN_REQUIRED')
        resp = self.propose(message='Can pick up today')
        self.assertEqual(resp.status_code, 201, resp.get_json())
        offer = resp.get_json()['offer']
        self.assertEqual((offer['status'], offer['amount'], offer['list_price']), ('pending', 10, 12))
        self.assertEqual(offer['message'], 'Can pick up today')
        created = datetime.fromisoformat(offer['created_at'].replace('Z', '+00:00'))
        expires = datetime.fromisoformat(offer['expires_at'].replace('Z', '+00:00'))
        self.assertEqual(expires - created, timedelta(hours=72))
        self.assertEqual([(k, d['offer_id']) for k, d in self.cards()], [('offer', offer['id'])])
        self.assertEqual([room for _, room, _ in self.rec.emits], ['user_seller', 'user_buyer'])
        recipient, payload = self.rec.pushes[-1]
        self.assertEqual(recipient, 'seller')
        self.assertIn('Buyer', payload['title'])
        self.assertNotIn('buyer', payload['title'])
        self.assertEqual(payload['tag'], f"offer-{offer['id']}")
        self.assertEqual(payload['url'], '/friends?with=buyer')

    def test_create_permissions_and_listing_states(self):
        self.assert_code(self.propose(listing='missing'), 404, 'LISTING_NOT_FOUND')
        self.assert_code(self.propose('seller'), 403, 'OWN_LISTING')
        self.assert_code(self.propose(listing=self.fixed), 403, 'NOT_NEGOTIABLE')
        for state in ('paused', 'sold', 'removed'):
            with self.subTest(state=state):
                with self.sessions() as sess:
                    sess.query(db.Listing).filter_by(id=self.lid).update({'status': state})
                    sess.commit()
                self.assert_code(self.propose(), 400, 'LISTING_UNAVAILABLE')
        db.set_listing_status(self.lid, 'reserved', reserved_for='buyer2')
        self.assertEqual(self.propose().status_code, 201)

    def test_every_offer_route_requires_login(self):
        offer = self.offer()
        self.as_user(None)
        for method, url in [
            ('post', f'/api/market/listings/{self.lid}/offers'),
            ('post', f"/api/market/offers/{offer['id']}/respond"),
            ('post', f"/api/market/offers/{offer['id']}/withdraw"),
            ('get', '/api/market/offers/mine'),
            ('get', f'/api/market/listings/{self.lid}/offers'),
        ]:
            with self.subTest(url=url):
                self.assert_code(getattr(self.client, method)(url), 401, 'LOGIN_REQUIRED')

    def test_respond_rechecks_listing_availability_and_rejects_invalid_action(self):
        offer = self.offer()
        self.assert_code(self.respond(offer['id'], 'counter'), 400, 'INVALID_ACTION')
        self.assert_code(self.respond('missing'), 404, 'OFFER_NOT_FOUND')
        self.assert_code(self.withdraw('missing'), 404, 'OFFER_NOT_FOUND')
        for status in ('paused', 'sold', 'removed'):
            with self.subTest(status=status):
                with self.sessions() as sess:
                    sess.query(db.Listing).filter_by(id=self.lid).update({'status': status})
                    sess.commit()
                self.assert_code(self.respond(offer['id']), 409, 'LISTING_UNAVAILABLE')
                self.assertEqual(db.get_offer(offer['id'])['status'], 'pending')

    def test_amount_bounds_and_precision(self):
        for value in (None, '', 'abc', 0, -1, True, False, float('nan'), float('inf'), -float('inf')):
            with self.subTest(value=value):
                self.assert_code(self.propose(amount=value), 400, 'OFFER_AMOUNT_INVALID')
        self.assert_code(self.propose(amount=10.001), 400, 'OFFER_AMOUNT_PRECISION')
        self.assert_code(self.propose(amount=12), 400, 'OFFER_EQUALS_PRICE')
        self.assert_code(self.propose(amount=24.01), 400, 'OFFER_TOO_HIGH', max=24)
        for value in (0.01, 10.25, 12.01, 24):
            with self.subTest(value=value):
                self.assertEqual(self.propose(amount=value).status_code, 201)

    def test_message_length_and_reoffer_supersedes_only_same_buyer(self):
        self.assert_code(self.propose(message='x' * 201), 400, 'OFFER_MESSAGE_TOO_LONG')
        first = self.offer()
        other = self.offer('buyer2', 9)
        resp = self.propose(amount=11, message='x' * 200)
        self.assertEqual(resp.status_code, 201)
        second = resp.get_json()['offer']
        self.assertEqual(db.get_offer(first['id'])['status'], 'superseded')
        self.assertEqual(db.get_offer(other['id'])['status'], 'pending')
        self.assertEqual([(k, d['status'], d['offer_id']) for k, d in self.cards()][-2:],
                         [('offer_update', 'superseded', first['id']), ('offer', 'pending', second['id'])])

    def test_rate_cap_is_five_per_listing_buyer_per_rolling_day(self):
        for value in (7, 8, 9, 10, 11):
            self.offer(amount=value)
        cards, pushes = len(self.cards()), len(self.rec.pushes)
        self.assert_code(self.propose(amount=6), 429, 'OFFER_RATE_LIMITED')
        self.assertEqual((len(self.cards()), len(self.rec.pushes)), (cards, pushes))
        self.offer('buyer2')
        with self.sessions() as sess:
            sess.query(db.ListingOffer).filter_by(listing_id=self.lid, buyer='buyer').update({
                'created_at': datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(hours=25)})
            sess.commit()
        self.offer(amount=6)

    def test_accept_reserves_without_changing_price_and_closes_all_competitors(self):
        chosen = self.offer()
        other = self.offer('buyer2', 9)
        self.rec.pushes.clear()
        self.rec.emits.clear()
        resp = self.respond(chosen['id'])
        self.assertEqual(resp.status_code, 200, resp.get_json())
        result = resp.get_json()
        self.assertEqual(result['offer']['status'], 'accepted')
        listing = db.get_listing(self.lid)
        self.assertEqual((listing['status'], listing['reserved_for'], listing['price'], listing['agreed_price']),
                         ('reserved', 'buyer', 12, 10))
        self.assertEqual(db.get_offer(other['id'])['status'], 'declined')
        self.assertEqual(db.get_offer(other['id'])['decline_reason'], 'other_accepted')
        self.assertEqual([row['id'] if isinstance(row, dict) else row for row in result['declined']], [other['id']])
        self.assertEqual([(k, d['status']) for k, d in self.cards()][-1:], [('offer_update', 'accepted')])
        self.assertEqual([(k, d['status']) for k, d in self.cards('buyer2')][-1:], [('offer_update', 'declined')])
        self.assertCountEqual([who for who, _ in self.rec.pushes], ['buyer', 'buyer2'])
        self.assertEqual(len(self.rec.emits), 4)
        accepted_push = next(p for who, p in self.rec.pushes if who == 'buyer')
        self.assertIn('Seller', accepted_push['title'])
        self.assertNotIn('seller', accepted_push['title'])
        self.assert_code(self.respond(other['id']), 409, 'OFFER_NOT_PENDING', status='declined')
        self.assert_code(self.respond(chosen['id']), 409, 'OFFER_NOT_PENDING', status='accepted')
        self.assert_code(self.withdraw(chosen['id']), 409, 'OFFER_NOT_PENDING', status='accepted')
        self.as_user('seller')
        sold = self.client.post(f'/api/market/listings/{self.lid}/sold', json={})
        self.assertEqual(sold.status_code, 200, sold.get_json())
        self.assertEqual(sold.get_json()['deal']['buyer'], 'buyer')

    def test_decline_and_withdraw_permissions_and_terminal_states(self):
        first = self.offer()
        self.assert_code(self.respond(first['id'], who='stranger'), 403, 'OFFER_NOT_PARTICIPANT')
        self.assert_code(self.respond(first['id'], who='buyer'), 403, 'OFFER_SELLER_ONLY')
        self.assert_code(self.withdraw(first['id'], who='seller'), 403, 'OFFER_NOT_PARTICIPANT')
        self.assert_code(self.withdraw(first['id'], who='stranger'), 403, 'OFFER_NOT_PARTICIPANT')
        resp = self.respond(first['id'], 'decline')
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(db.get_offer(first['id'])['decline_reason'], 'seller')
        second = self.offer(amount=9)
        self.assertEqual(self.withdraw(second['id']).status_code, 200)
        self.assertEqual(db.get_offer(second['id'])['status'], 'withdrawn')
        self.assert_code(self.respond(second['id']), 409, 'OFFER_NOT_PENDING', status='withdrawn')
        self.assert_code(self.withdraw(second['id']), 409, 'OFFER_NOT_PENDING', status='withdrawn')
        self.assertEqual(self.cards()[-1][1]['status'], 'withdrawn')
        self.assertIn('Buyer', self.rec.pushes[-1][1]['title'])

    def test_expiry_on_respond_withdraw_and_list_read_has_no_notifications(self):
        first = self.offer()
        self.expire(first['id'])
        cards, pushes = len(self.cards()), len(self.rec.pushes)
        self.assert_code(self.respond(first['id']), 409, 'OFFER_EXPIRED')
        self.assertEqual(db.get_offer(first['id'])['status'], 'expired')
        self.assertEqual((len(self.cards()), len(self.rec.pushes)), (cards, pushes))
        second = self.offer(amount=9)
        self.expire(second['id'])
        self.assertEqual(self.mine('buyer')[0]['status'], 'expired')
        third = self.offer(amount=8)
        self.expire(third['id'])
        self.assertIn(self.withdraw(third['id']).get_json()['code'], ('OFFER_EXPIRED', 'OFFER_NOT_PENDING'))
        self.assertEqual(db.get_offer(third['id'])['status'], 'expired')

    def test_listing_edit_snapshots_price_and_fixed_price_cascade_including_horizon(self):
        for editor in ('seller', 'boss'):
            with self.subTest(editor=editor):
                db.update_listing(self.lid, 'seller', negotiable=True)
                offer = self.offer()
                self.as_user(editor)
                self.assertEqual(self.client.put(f'/api/market/listings/{self.lid}', json={'price': 15}).status_code, 200)
                self.assertEqual(db.get_offer(offer['id'])['list_price'], 12 if editor == 'seller' else 15)
                self.assertEqual(db.get_offer(offer['id'])['status'], 'pending')
                self.assertEqual(self.client.put(f'/api/market/listings/{self.lid}', json={'negotiable': False}).status_code, 200)
                row = db.get_offer(offer['id'])
                self.assertEqual((row['status'], row['decline_reason']), ('declined', 'listing_fixed'))
                self.assertEqual(self.cards()[-1][1]['decline_reason'], 'listing_fixed')

    def test_pause_sold_delete_and_bulk_cascade_once_per_pending_offer(self):
        for action in ('pause', 'sold', 'delete', 'bulk_pause', 'bulk_delete'):
            with self.subTest(action=action):
                lid = db.create_listing('seller', action, '', 12, 'furniture', 'dm', negotiable=True)
                first = self.offer(listing=lid)
                other = self.offer('buyer2', listing=lid)
                self.rec.emits.clear()
                self.rec.pushes.clear()
                self.as_user('seller')
                if action.startswith('bulk_'):
                    resp = self.client.post('/api/market/listings/bulk', json={'action': action[5:], 'ids': [lid]})
                elif action == 'delete':
                    resp = self.client.delete(f'/api/market/listings/{lid}')
                else:
                    resp = self.client.post(f'/api/market/listings/{lid}/{action}', json={})
                self.assertEqual(resp.status_code, 200, resp.get_json())
                for offer in (first, other):
                    row = db.get_offer(offer['id'])
                    self.assertEqual((row['status'], row['decline_reason']), ('declined', 'listing_unavailable'))
                self.assertEqual(len(self.rec.emits), 4)
                self.assertCountEqual([who for who, _ in self.rec.pushes], ['buyer', 'buyer2'])

    def test_mine_roles_display_fields_pending_first_seller_only_and_count(self):
        old = self.offer()
        self.withdraw(old['id'])
        pending = self.offer(amount=9)
        self.offer('buyer2')
        rows = self.mine('buyer', 'buyer')
        self.assertEqual([r['id'] for r in rows], [pending['id'], old['id']])
        self.assertEqual(self.mine('buyer', 'seller'), [])
        self.assertEqual(self.mine('stranger'), [])
        for row in rows:
            self.assertEqual((row['listing_title'], row['listing_status'], row['other_display']),
                             ('Desk lamp', 'active', 'Seller'))
            self.assertIn('other_avatar', row)
            self.assertFalse(any('username' in key for key in row), row)
        self.as_user('buyer')
        self.assert_code(self.client.get(f'/api/market/listings/{self.lid}/offers'), 403, 'SELLER_ONLY')
        self.as_user('seller')
        response = self.client.get(f'/api/market/listings/{self.lid}/offers')
        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(response.get_json()['offers']), 3)
        own = self.client.get('/api/market/my').get_json()['listings']
        self.assertEqual(next(r for r in own if r['id'] == self.lid)['pending_offer_count'], 2)
        self.expire(pending['id'])
        own = self.client.get('/api/market/my').get_json()['listings']
        self.assertEqual(next(r for r in own if r['id'] == self.lid)['pending_offer_count'], 1)

    def test_online_seller_gets_socket_without_push_and_deleted_user_never_leaks_handle(self):
        self.rec.online.add('seller')
        self.offer()
        self.assertEqual(len(self.rec.emits), 2)
        self.assertEqual(self.rec.pushes, [])
        self.rec.online.clear()
        with self.sessions() as sess:
            sess.query(db.User).filter_by(username='buyer').update({'display_name': ''})
            sess.commit()
        # A missing display name must use the neutral label, not the login handle.
        self.offer(amount=9)
        self.assertIn('Someone', self.rec.pushes[-1][1]['title'])
        self.assertNotIn('buyer', self.rec.pushes[-1][1]['title'])

    def test_agreed_price_is_private_on_detail_and_profile(self):
        offer = self.offer()
        self.assertEqual(self.respond(offer['id']).status_code, 200)
        for who, expected in [('seller', 10), ('buyer', 10), ('stranger', None), (None, None)]:
            with self.subTest(who=who):
                self.as_user(who)
                response = self.client.get(f'/api/market/listings/{self.lid}?track=0')
                self.assertEqual(response.status_code, 200)
                listing = response.get_json()['listing']
                self.assertEqual(listing['agreed_price'], expected)
                self.assertEqual(listing['reserved_for'], 'buyer' if expected else None)
                if expected:
                    self.assertEqual(listing['reserved_for_display'], 'Buyer')
                else:
                    self.assertNotIn('reserved_for_display', listing)
                response = self.client.get('/api/market/user/seller')
                self.assertEqual(response.status_code, 200)
                listing = next(row for row in response.get_json()['listings'] if row['id'] == self.lid)
                self.assertEqual(listing['agreed_price'], expected)

    def test_offer_cards_do_not_expose_another_reserved_buyer(self):
        db.set_listing_status(self.lid, 'reserved', reserved_for='buyer2')
        self.offer()
        self.assertNotIn('reserved_for', self.cards()[-1][1])

    def test_admin_closure_card_is_authored_by_the_seller(self):
        self.offer()
        self.as_user('boss')
        self.assertEqual(self.client.put(f'/api/market/listings/{self.lid}', json={'negotiable': False}).status_code, 200)
        self.assertEqual(db.get_chat_history('seller', 'buyer')['messages'][-1]['sender'], 'seller')

    def test_push_amount_keeps_all_cents(self):
        db.update_listing(self.lid, 'seller', price=10000)
        offer = self.offer(amount=12345.67)
        self.assertIn('12345.67', self.rec.pushes[-1][1]['title'])
        self.respond(offer['id'])
        self.assertIn('12345.67', self.rec.pushes[-1][1]['body'])

    def test_unreserve_keeps_accepted_history_but_hides_agreed_price(self):
        offer = self.offer()
        self.assertEqual(self.respond(offer['id']).status_code, 200)
        self.as_user('seller')
        resp = self.client.put(f'/api/market/listings/{self.lid}/unreserve')
        self.assertEqual(resp.status_code, 200, resp.get_json())
        self.assertEqual(db.get_listing(self.lid)['status'], 'active')
        self.assertIsNone(db.get_listing(self.lid).get('agreed_price'))
        self.assertEqual(db.get_offer(offer['id'])['status'], 'accepted')


class OfferDatabaseSafetyTest(unittest.TestCase):
    def test_migration_defaults_existing_rows_to_fixed_and_is_idempotent(self):
        engine = create_engine('sqlite:///:memory:')
        self.addCleanup(engine.dispose)
        # Reproduce a pre-release listings table, then run the real boot migration.
        db.Base.metadata.create_all(engine, tables=[table for table in db.Base.metadata.sorted_tables
                                                   if table.name != 'listings'])
        schema = str(CreateTable(db.Listing.__table__).compile(engine))
        schema = '\n'.join(line for line in schema.splitlines() if not line.strip().startswith('negotiable '))
        with engine.begin() as conn:
            conn.execute(text(schema))
            conn.execute(text("INSERT INTO listings (id,seller_username,title,description,price,category,condition,contact,"
                              "delivery_type,pickup_available,delivery_available,status,view_count,click_count,created_at,updated_at) "
                              "VALUES ('legacy','seller','Old lamp','',12,'furniture','new','dm','pickup',1,0,'active',0,0,"
                              "CURRENT_TIMESTAMP,CURRENT_TIMESTAMP)"))
        sessions = sessionmaker(bind=engine)
        with patch.object(db, 'Session', sessions):
            db._migrate_columns()
            db._migrate_columns()
            db.Base.metadata.create_all(engine)
            self.assertIs(db.get_listing('legacy')['negotiable'], False)

    def test_concurrent_accept_has_one_winner_one_declined_loser(self):
        # A file DB is essential: each writer needs its own connection / transaction.
        with TemporaryDirectory() as directory:
            engine = create_engine(f'sqlite:///{Path(directory) / "offers.sqlite"}', connect_args={'timeout': 10})
            try:
                db.Base.metadata.create_all(engine)
                sessions = sessionmaker(bind=engine)
                with patch.object(db, 'Session', sessions):
                    lid = db.create_listing('seller', 'Lamp', '', 12, 'furniture', 'dm', negotiable=True)
                    with sessions() as sess:
                        for buyer, amount in [('buyer', 10), ('buyer2', 9)]:
                            sess.add(db.ListingOffer(listing_id=lid, seller='seller', buyer=buyer, amount=amount,
                                                    list_price=12, status='pending',
                                                    expires_at=datetime.now(timezone.utc).replace(tzinfo=None) + timedelta(hours=72)))
                        sess.commit()
                        ids = [row.id for row in sess.query(db.ListingOffer).all()]
                    barrier = Barrier(2)
                    def accept(oid):
                        barrier.wait(timeout=5)
                        try:
                            return ('ok', db.accept_offer(oid, 'seller'))
                        except db.OfferError as exc:
                            return (exc.code, exc.params)
                    with ThreadPoolExecutor(max_workers=2) as pool:
                        results = list(pool.map(accept, ids))
                    self.assertCountEqual([r[0] for r in results], ['ok', 'OFFER_NOT_PENDING'])
                    rows = [db.get_offer(oid) for oid in ids]
                    self.assertCountEqual([r['status'] for r in rows], ['accepted', 'declined'])
                    winner = next(r for r in rows if r['status'] == 'accepted')
                    loser = next(r for r in rows if r['status'] == 'declined')
                    self.assertEqual(loser['decline_reason'], 'other_accepted')
                    listing = db.get_listing(lid)
                    self.assertEqual((listing['reserved_for'], listing['agreed_price'], listing['price']),
                                     (winner['buyer'], winner['amount'], 12))
            finally:
                engine.dispose()
