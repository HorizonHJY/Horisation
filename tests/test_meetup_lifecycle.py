"""Run: python -m unittest tests.test_meetup_lifecycle -v

Meetup lifecycle: pending -> accepted | declined; pending/accepted -> cancelled
(either party) or superseded (a newer proposal for the same listing + pair).

These tests pin down:

- a second proposal retires the accepted (or still-pending) slot as
  `superseded`, posts one [sys:meetup_update] per retired row and one
  [sys:meetup] for the new time;
- cancel: either participant, pending or accepted only, 409 afterwards, and
  the .ics download stops answering 200;
- the reminder worker only ever sees accepted AND un-notified rows;
- the agenda endpoint returns my rows only, with listing title, other party,
  pending first.

Same harness as test_contact_cards: in-memory DB, route functions lifted out
of the controller source so importing never bootstraps the on-disk user
store, socket / push / online modules replaced by recorders.
"""
import ast
from datetime import datetime, timedelta, timezone
from functools import wraps
import json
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


def _lift(filename, names, scope):
    """exec() the named top-level functions of a controller into `scope`."""
    tree = ast.parse((ROOT / filename).read_text())
    for name in names:
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
        exec(compile(ast.Module(body=[node], type_ignores=[]), filename, 'exec'), scope)


def _utc(hours_ahead):
    return (datetime.now(timezone.utc) + timedelta(hours=hours_ahead)).replace(microsecond=0)


class Recorder:
    def __init__(self):
        self.emits, self.pushes = [], []
        self.online = set()
        self.socketio = SimpleNamespace(emit=lambda event, payload, room=None: self.emits.append((event, room, payload)))

    def _schedule_push(self, username, payload, *, sender=None):
        self.pushes.append((username, payload))

    def is_online(self, username):
        return username in self.online


class MeetupLifecycleTest(unittest.TestCase):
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
        for name in ('seller', 'buyer', 'stranger'):
            db.db_create_user(name, 'secret-password', 'user', email='x@example.test', display_name=name.title())
        self.listing_id = db.create_listing('seller', 'Desk lamp', 'warm light', 12.0, 'furniture', 'dm')
        self.other_listing = db.create_listing('seller', 'Chair', 'oak', 30.0, 'furniture', 'dm')

        self.rec = Recorder()
        fake_socketio = SimpleNamespace(socketio=self.rec.socketio)
        fake_friends_socket = SimpleNamespace(_schedule_push=self.rec._schedule_push)
        fake_online = SimpleNamespace(is_online=self.rec.is_online)
        self.modules = patch.dict(sys.modules, {
            'Backend.Controller.socketio_instance': fake_socketio,
            'Backend.Controller.friends_socket': fake_friends_socket,
            'Backend.Controller.online_registry': fake_online,
        })
        self.modules.start()
        self.addCleanup(self.modules.stop)

        manager = SimpleNamespace(
            validate_session=lambda token: db.db_get_user(token),
            _load_users=lambda: db.db_list_users(),
            _find_user=lambda users, name: next(((i, u) for i, u in enumerate(users) if u['username'] == name), (None, None)),
        )
        scope = dict(__name__='Backend.Controller.meetup_test_routes', __package__='Backend.Controller',
                     wraps=wraps, session=session, request=request, jsonify=jsonify,
                     exclude_for=exclude_for, content_blocked=content_blocked,
                     user_manager=manager, market_db=db,
                     market_bp=Blueprint('test_market', __name__, url_prefix='/api/market'))
        _lift('auth_controller.py', ['login_required'], scope)
        _lift('market_controller.py',
              ['_exclusion', '_err', '_send_meetup_card', '_meetup_update_payload', '_push_other_party', '_ics_escape',
               'propose_meetup', 'respond_meetup', 'cancel_meetup', 'meetup_ics', 'my_meetups', 'delete_meetup_history'], scope)
        app = Flask(__name__)
        app.secret_key = 'test-only'
        app.register_blueprint(scope['market_bp'])
        self.client = app.test_client()

    # ── helpers ──────────────────────────────────────────────────────────────
    def as_user(self, username):
        with self.client.session_transaction() as s:
            s.clear()
            if username:
                s['session_token'] = username

    def propose(self, me, at, listing_id=None, buyer='buyer'):
        self.as_user(me)
        body = {'listing_id': listing_id or self.listing_id, 'at': at.isoformat()}
        if me == 'seller':
            body['buyer'] = buyer
        return self.client.post('/api/market/meetup', json=body)

    def respond(self, me, meetup_id, action):
        self.as_user(me)
        return self.client.post(f'/api/market/meetup/{meetup_id}/respond', json={'action': action})

    def cancel(self, me, meetup_id):
        self.as_user(me)
        return self.client.post(f'/api/market/meetup/{meetup_id}/cancel', json={})

    def ics(self, me, meetup_id):
        self.as_user(me)
        return self.client.get(f'/api/market/meetup/{meetup_id}.ics')

    def mine(self, me):
        self.as_user(me)
        return self.client.get('/api/market/meetups/mine').get_json()['meetups']

    def cards(self):
        """[(kind, status, meetup_id)] for every meetup card in the pair's room, oldest first."""
        out = []
        for m in db.get_chat_history('seller', 'buyer')['messages']:
            c = m['content']
            if not c.startswith('[sys:meetup'):
                continue
            kind, _, rest = c[5:].partition(']')
            d = json.loads(rest)
            out.append((kind, d['status'], d['meetup_id']))
        return out

    def accepted(self, at=None, proposer='buyer'):
        r = self.propose(proposer, at or _utc(2))
        self.assertEqual(r.status_code, 201)
        mid = r.get_json()['meetup']['id']
        responder = 'seller' if proposer == 'buyer' else 'buyer'
        self.assertEqual(self.respond(responder, mid, 'accept').status_code, 200)
        return mid

    # ── history deletion ─────────────────────────────────────────────────────
    def test_history_delete_participants_and_status_rules(self):
        for who in ('seller', 'buyer'):
            for status in db.MEETUP_STATUSES:
                for hours in (-2, 2):
                    with self.subTest(who=who, status=status, hours=hours):
                        row = db.create_meetup(self.listing_id, 'seller', 'buyer', 'buyer',
                                               _utc(hours).replace(tzinfo=None))
                        mid = row['id']
                        db.update_meetup_status(mid, status)
                        self.as_user(who)
                        response = self.client.post('/api/market/meetups/delete', json={'ids': [mid]})
                        self.assertEqual(response.status_code, 200)
                        allowed = hours < 0 or status in ('cancelled', 'superseded', 'declined')
                        self.assertEqual(response.get_json(), {'ok': [mid] if allowed else [],
                                                              'skipped': [] if allowed else [mid]})
                        self.assertEqual(db.get_meetup(mid) is None, allowed)

    def test_history_delete_third_party_and_missing_are_skipped(self):
        mid = db.create_meetup(self.listing_id, 'seller', 'buyer', 'buyer',
                               _utc(-2).replace(tzinfo=None))['id']
        self.as_user('stranger')
        response = self.client.post('/api/market/meetups/delete', json={'ids': [mid, 'missing']})
        self.assertEqual(response.get_json(), {'ok': [], 'skipped': [mid, 'missing']})
        self.assertIsNotNone(db.get_meetup(mid))

    def test_history_delete_mixed_batch_is_deduplicated_and_preserves_chat(self):
        expired = self.accepted()
        self.cancel('seller', expired)
        live = self.propose('buyer', _utc(4)).get_json()['meetup']['id']
        cards = self.cards()
        self.as_user('seller')
        response = self.client.post('/api/market/meetups/delete', json={'ids': [expired, live, expired]})
        self.assertEqual(response.get_json(), {'ok': [expired], 'skipped': [live]})
        self.assertEqual(self.cards(), cards)
        self.assertNotIn(expired, [m['id'] for m in self.mine('buyer')])
        self.assertEqual(db.get_meetup(live)['status'], 'pending')

    def test_history_delete_requires_login_and_valid_ids(self):
        self.as_user(None)
        self.assertEqual(self.client.post('/api/market/meetups/delete', json={'ids': ['x']}).status_code, 401)
        self.as_user('seller')
        for body in (None, [], 'bad', {}, {'ids': []}, {'ids': 'x'}, {'ids': [1]},
                     {'ids': ['']}, {'ids': [' ']}, {'ids': ['x'] * 201}):
            with self.subTest(body=body):
                self.assertEqual(self.client.post('/api/market/meetups/delete', json=body).status_code, 400)

    # ── supersede ────────────────────────────────────────────────────────────
    def test_second_proposal_supersedes_the_accepted_one(self):
        first = self.accepted(_utc(2))
        self.rec.emits.clear()

        r = self.propose('seller', _utc(5))          # the other party reschedules
        self.assertEqual(r.status_code, 201)
        body = r.get_json()
        second = body['meetup']['id']
        self.assertEqual(body['meetup']['status'], 'pending')
        self.assertEqual([o['id'] for o in body['superseded']], [first])

        self.assertEqual(db.get_meetup(first)['status'], 'superseded')
        self.assertEqual(db.get_meetup(second)['status'], 'pending')
        # One update card for the retired slot, then the new proposal, in that order.
        self.assertEqual(self.cards()[-2:], [('meetup_update', 'superseded', first), ('meetup', 'pending', second)])
        # Both cards reached both parties.
        self.assertEqual([room for _, room, _ in self.rec.emits],
                         ['user_seller', 'user_buyer', 'user_seller', 'user_buyer'])
        # The new card names what it replaces; the update names its successor.
        new_card = json.loads(self.rec.emits[-1][2]['content'][len('[sys:meetup]'):])
        self.assertEqual(new_card['replaces'], [first])
        upd = json.loads(self.rec.emits[0][2]['content'][len('[sys:meetup_update]'):])
        self.assertEqual(upd['replaced_by'], second)
        # The buyer was offline, so the push says it is a *new* time.
        self.assertEqual(self.rec.pushes[-1][0], 'buyer')
        self.assertIn('new meetup time', self.rec.pushes[-1][1]['title'])

    def test_second_proposal_also_retires_an_unanswered_pending_one(self):
        first = self.propose('buyer', _utc(2)).get_json()['meetup']['id']
        r = self.propose('buyer', _utc(3))
        self.assertEqual(r.status_code, 201)
        self.assertEqual(db.get_meetup(first)['status'], 'superseded')
        # The stale proposal can no longer be accepted.
        self.assertEqual(self.respond('seller', first, 'accept').status_code, 409)

    def test_supersede_is_scoped_to_listing_and_pair(self):
        first = self.accepted(_utc(2))
        # Same pair, different listing: untouched.
        self.assertEqual(self.propose('buyer', _utc(3), listing_id=self.other_listing).status_code, 201)
        self.assertEqual(db.get_meetup(first)['status'], 'accepted')
        # Same listing, different buyer: untouched.
        self.assertEqual(self.propose('seller', _utc(3), buyer='stranger').status_code, 201)
        self.assertEqual(db.get_meetup(first)['status'], 'accepted')

    def test_accepting_a_newer_pending_retires_the_older_accepted(self):
        # Two proposals both accepted used to be possible via /respond. Now the
        # newer accept retires the older slot and says so in chat.
        old = self.accepted(_utc(2))
        # Force the race: a second pending row created without going through
        # propose (which would already have superseded `old`).
        new = db.create_meetup(self.listing_id, 'seller', 'buyer', 'buyer', _utc(4).replace(tzinfo=None))['id']
        self.assertEqual(self.respond('seller', new, 'accept').status_code, 200)
        self.assertEqual(db.get_meetup(old)['status'], 'superseded')
        self.assertEqual(db.get_meetup(new)['status'], 'accepted')
        self.assertEqual(self.cards()[-2:], [('meetup_update', 'superseded', old), ('meetup_update', 'accepted', new)])

    # ── cancel ───────────────────────────────────────────────────────────────
    def test_either_party_cancels_an_accepted_meetup(self):
        for who in ('seller', 'buyer'):
            mid = self.accepted(_utc(2))
            self.assertEqual(self.ics(who, mid).status_code, 200)
            r = self.cancel(who, mid)
            self.assertEqual(r.status_code, 200, who)
            self.assertEqual(r.get_json()['meetup']['status'], 'cancelled')
            self.assertEqual(self.cards()[-1], ('meetup_update', 'cancelled', mid))
            # The .ics stops working and the reminder worker no longer sees it.
            self.assertEqual(self.ics(who, mid).status_code, 400)
            self.assertEqual(db.get_pending_meetup_reminders(_utc(3).replace(tzinfo=None)), [])
            other = 'buyer' if who == 'seller' else 'seller'
            self.assertEqual(self.rec.pushes[-1][0], other)
            self.assertIn('cancelled the meetup', self.rec.pushes[-1][1]['title'])

    def test_proposer_withdraws_a_pending_proposal(self):
        mid = self.propose('buyer', _utc(2)).get_json()['meetup']['id']
        r = self.cancel('buyer', mid)
        self.assertEqual(r.status_code, 200)
        self.assertEqual(db.get_meetup(mid)['status'], 'cancelled')
        upd = json.loads(self.rec.emits[-1][2]['content'][len('[sys:meetup_update]'):])
        self.assertEqual((upd['status'], upd['was'], upd['responder']), ('cancelled', 'pending', 'buyer'))
        self.assertIn('withdrew', self.rec.pushes[-1][1]['title'])
        # Nothing left to accept.
        self.assertEqual(self.respond('seller', mid, 'accept').status_code, 409)

    def test_cancel_refuses_non_participants_and_dead_rows(self):
        mid = self.accepted(_utc(2))
        self.assertEqual(self.cancel('stranger', mid).status_code, 403)
        self.assertEqual(self.cancel(None, mid).status_code, 401)
        self.assertEqual(self.cancel('seller', 'nope').status_code, 404)
        self.assertEqual(self.cancel('seller', mid).status_code, 200)
        r = self.cancel('buyer', mid)
        self.assertEqual(r.status_code, 409)
        self.assertIn('cancelled', r.get_json()['error'])
        # Superseded rows answer 409 too.
        old = self.accepted(_utc(2))
        self.propose('buyer', _utc(3))
        self.assertEqual(self.cancel('seller', old).status_code, 409)
        # And declined ones.
        d = self.propose('buyer', _utc(6)).get_json()['meetup']['id']
        self.respond('seller', d, 'decline')
        self.assertEqual(self.cancel('buyer', d).status_code, 409)

    # ── worker ───────────────────────────────────────────────────────────────
    def test_worker_only_fires_for_accepted_unnotified_rows(self):
        from Backend.Controller import meetup_worker
        soon = _utc(0).replace(tzinfo=None) + timedelta(minutes=5)
        rows = {}
        for status in ('pending', 'accepted', 'declined', 'cancelled', 'superseded'):
            mid = db.create_meetup(self.listing_id, 'seller', 'buyer', 'buyer', soon)['id']
            db.update_meetup_status(mid, status)
            rows[status] = mid
        already = db.create_meetup(self.listing_id, 'seller', 'buyer', 'buyer', soon)['id']
        db.update_meetup_status(already, 'accepted')
        db.mark_meetup_notified(already, _utc(0).replace(tzinfo=None))
        far = db.create_meetup(self.listing_id, 'seller', 'buyer', 'buyer', _utc(3).replace(tzinfo=None))['id']
        db.update_meetup_status(far, 'accepted')

        due = db.get_pending_meetup_reminders(_utc(0).replace(tzinfo=None))
        self.assertEqual([m['id'] for m in due], [rows['accepted']])

        meetup_worker._run_once()
        fired = {p['meetup_id'] for e, _, p in self.rec.emits if e == 'meetup_reminder'}
        self.assertEqual(fired, {rows['accepted']})
        self.assertIsNotNone(db.get_meetup(rows['accepted'])['notified_at'])
        for status in ('pending', 'declined', 'cancelled', 'superseded'):
            self.assertIsNone(db.get_meetup(rows[status])['notified_at'], status)
        # Idempotent: the second tick fires nothing.
        self.rec.emits.clear()
        meetup_worker._run_once()
        self.assertEqual([e for e, _, _ in self.rec.emits if e == 'meetup_reminder'], [])

    def test_cancel_after_accept_stops_the_reminder(self):
        mid = db.create_meetup(self.listing_id, 'seller', 'buyer', 'buyer',
                               _utc(0).replace(tzinfo=None) + timedelta(minutes=5))['id']
        db.update_meetup_status(mid, 'accepted')
        self.assertEqual(self.cancel('seller', mid).status_code, 200)
        from Backend.Controller import meetup_worker
        meetup_worker._run_once()
        self.assertEqual([e for e, _, _ in self.rec.emits if e == 'meetup_reminder'], [])
        self.assertIsNone(db.get_meetup(mid)['notified_at'])

    # ── agenda ───────────────────────────────────────────────────────────────
    def test_agenda_returns_only_my_meetups_pending_first(self):
        acc  = self.accepted(_utc(10))
        pend = self.propose('buyer', _utc(2), listing_id=self.other_listing).get_json()['meetup']['id']
        canc = self.accepted(_utc(20))     # supersedes `acc` (same listing + pair)
        self.assertEqual(db.get_meetup(acc)['status'], 'superseded')
        self.cancel('buyer', canc)
        # A meetup that is none of my business.
        other = self.propose('seller', _utc(4), buyer='stranger').get_json()['meetup']['id']

        self.as_user(None)
        self.assertEqual(self.client.get('/api/market/meetups/mine').status_code, 401)

        rows = self.mine('buyer')
        ids = [r['id'] for r in rows]
        self.assertNotIn(other, ids)
        self.assertEqual(ids[0], pend, 'pending comes first')
        self.assertEqual(ids[1:], [canc, acc], 'then by time, newest first')
        by_id = {r['id']: r for r in rows}
        self.assertEqual(by_id[pend]['listing_title'], 'Chair')
        self.assertEqual(by_id[pend]['other_user'], 'seller')
        self.assertEqual(by_id[canc]['status'], 'cancelled')
        self.assertEqual(by_id[acc]['status'], 'superseded')
        self.assertNotIn('notified_at', by_id[acc])
        for key in ('id', 'listing_id', 'listing_title', 'seller', 'buyer', 'other_user', 'other_display', 'other_avatar',
                    'proposed_by', 'at', 'status', 'created_at'):
            self.assertIn(key, by_id[pend])

        # The seller sees the stranger's row too, and the other party flips.
        seller_rows = {r['id']: r for r in self.mine('seller')}
        self.assertIn(other, seller_rows)
        self.assertEqual(seller_rows[other]['other_user'], 'stranger')
        self.assertEqual(seller_rows[pend]['other_user'], 'buyer')
        # The stranger sees exactly one.
        self.assertEqual([r['id'] for r in self.mine('stranger')], [other])

    def test_agenda_rows_carry_the_other_party_display_and_avatar(self):
        """Market → 预约时间 → chat opens the room keyed by username, but the
        header must show the real person: display name + avatar come with
        the row, `other_user` stays the bare username (the room key)."""
        db.db_update_user('seller', display_name='Horizon 🌅', avatar_url='/avatars/seller.png')
        db.db_update_user('buyer', display_name='')              # no display name → blank, never the username
        acc = self.accepted(_utc(3))
        other = self.propose('seller', _utc(4), buyer='stranger').get_json()['meetup']['id']

        buyer_rows = {r['id']: r for r in self.mine('buyer')}
        self.assertEqual(buyer_rows[acc]['other_user'], 'seller')
        self.assertEqual(buyer_rows[acc]['other_display'], 'Horizon 🌅')
        self.assertEqual(buyer_rows[acc]['other_avatar'], '/avatars/seller.png')

        seller_rows = {r['id']: r for r in self.mine('seller')}
        self.assertEqual(seller_rows[acc]['other_user'], 'buyer')
        self.assertEqual(seller_rows[acc]['other_display'], '', 'an empty display name must never fall back to the account name')
        self.assertIsNone(seller_rows[acc]['other_avatar'])
        self.assertEqual(seller_rows[other]['other_user'], 'stranger')
        self.assertEqual(seller_rows[other]['other_display'], 'Stranger')
        self.assertIsNone(seller_rows[other]['other_avatar'])

        # Two rows with two different counterparts: one user lookup, not one per row.
        with patch.object(db, 'Session', wraps=self.sessions) as sessions:
            db.get_meetups_for_user('seller')
        self.assertEqual(sessions.call_count, 1, 'the user lookup must share the meetup query session')


if __name__ == '__main__':
    unittest.main()
