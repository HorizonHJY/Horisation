"""Run: python -m unittest discover -s tests -p test_contact_cards.py -v.

Contact sharing in the chat is a pair of server-authored cards:
`[sys:contact_request]` (Accept / Deny) and `[sys:contact]` (the fields).
These tests pin down who may produce which card and what goes in it:

- a share only ever carries the *caller's own* stored fields, in the scope
  they chose, and never changes who may read their profile contact;
- Accept reveals the responder's full contact and grants access; Deny
  reveals nothing and folds the request card to "declined";
- a client cannot write a `[sys:` message through chat_send.

Same harness as test_profile_settings: in-memory DB, route functions
lifted out of the controller source so importing never bootstraps the
on-disk user store, and friends_socket replaced by a recorder.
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


def _lift(filename, names, scope, strip_decorators=False):
    """exec() the named top-level functions of a controller into `scope`."""
    tree = ast.parse((ROOT / filename).read_text())
    for name in names:
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
        if strip_decorators:
            node.decorator_list = []
        exec(compile(ast.Module(body=[node], type_ignores=[]), filename, 'exec'), scope)


class FakeSocket:
    """Stands in for friends_socket with a recording socketio.

    send_system_card is the *real* function lifted from friends_socket.py,
    run against the in-memory DB and a socketio that records emits, so the
    row it writes and the two rooms it fans out to are both under test.
    """
    def __init__(self):
        import json
        self.cards = []
        self.resolved = []
        self.pushes = []
        self.emits = []
        scope = dict(__name__='Backend.Controller.contact_cards_test_socket', json=json, market_db=db,
                     socketio=SimpleNamespace(emit=lambda event, payload, room=None: self.emits.append((event, room, payload))))
        _lift('friends_socket.py', ['send_system_card'], scope)
        self._send = scope['send_system_card']

    def send_system_card(self, sender, to_user, kind, payload):
        msg = self._send(sender, to_user, kind, payload)
        self.cards.append({'sender': sender, 'to_user': to_user, 'kind': kind, 'payload': payload})
        return msg

    def notify_contact_request(self, to_user, req):
        pass

    def notify_contact_resolved(self, req_id, responder, requester, action):
        self.resolved.append((req_id, responder, requester, action))

    def _push_if_offline(self, to_user, payload, *, sender=None):
        self.pushes.append((to_user, payload))


class ContactCardsTest(unittest.TestCase):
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
        for name in ('owner', 'friend', 'stranger'):
            db.db_create_user(name, 'secret-password', 'user', email='secret@example.test', display_name=name.title())
        with self.sessions() as s:
            a, b = db._friend_pair('owner', 'friend')
            s.add(db.Friendship(user_a=a, user_b=b))
            s.commit()
        self.contact = dict(phone='555-0100', wechat='owner-wx', address='123 Test St', address2='Apt 4', postal_code='00123')
        db.update_contact_settings('owner', self.contact)
        db.update_contact_settings('friend', {'phone': '555-0200'})   # a phone and nothing else

        self.sock = FakeSocket()
        manager = SimpleNamespace(
            validate_session=lambda token: db.db_get_user(token),
            _load_users=lambda: db.db_list_users(),
            _find_user=lambda users, name: next(((i, u) for i, u in enumerate(users) if u['username'] == name), (None, None)),
        )
        scope = dict(__name__='Backend.Controller.contact_cards_test_routes', __package__='Backend.Controller',
                     wraps=wraps, session=session, request=request, jsonify=jsonify,
                     exclude_for=exclude_for, content_blocked=content_blocked,
                     user_manager=manager, market_db=db,
                     friends_bp=Blueprint('test_friends', __name__, url_prefix='/api/friends'))
        _lift('auth_controller.py', ['login_required'], scope)
        _lift('friends_controller.py',
              ['_with_sender_identity', 'get_contact', 'request_contact', 'share_contact', 'respond_contact'], scope)
        app = Flask(__name__)
        app.secret_key = 'test-only'
        app.register_blueprint(scope['friends_bp'])
        self.client = app.test_client()
        self.modules = patch.dict(sys.modules, {'Backend.Controller.friends_socket': self.sock})
        self.modules.start()
        self.addCleanup(self.modules.stop)

    # ── helpers ──────────────────────────────────────────────────────────────
    def as_user(self, username):
        with self.client.session_transaction() as s:
            s.clear()
            if username:
                s['session_token'] = username

    def share(self, me, to, scope=None):
        self.as_user(me)
        body = {} if scope is None else {'scope': scope}
        return self.client.post(f'/api/friends/{to}/contact/share', json=body)

    def contact_status(self, viewer, owner):
        self.as_user(viewer)
        return self.client.get(f'/api/friends/{owner}/contact').status_code

    def history(self, a, b):
        return [m['content'] for m in db.get_chat_history(a, b)['messages']]

    # ── build_contact_card ───────────────────────────────────────────────────
    def test_card_is_owner_fields_only_in_scope(self):
        card = db.build_contact_card('owner', db.CONTACT_CARD_SCOPES['address'])
        self.assertEqual(card['owner'], 'owner')
        self.assertEqual(card['fields'], {'address': '123 Test St', 'address2': 'Apt 4', 'postal_code': '00123'})
        self.assertNotIn('request_id', card)
        full = db.build_contact_card('owner', request_id=7)
        self.assertEqual(full['fields'], self.contact)
        self.assertEqual(full['request_id'], 7)
        # Empty values are dropped, not sent as blanks.
        self.assertEqual(db.build_contact_card('friend')['fields'], {'phone': '555-0200'})
        with self.assertRaisesRegex(ValueError, 'Unknown contact field'):
            db.build_contact_card('owner', ('phone', 'email'))
        with self.assertRaises(ValueError):
            db.build_contact_card('nobody')

    # ── share ────────────────────────────────────────────────────────────────
    def test_share_sends_only_the_callers_own_scope(self):
        # friend has a phone only: the contact scope carries that and nothing else.
        r = self.share('friend', 'owner', 'contact')
        self.assertEqual(r.status_code, 201)
        card = self.sock.cards[-1]
        self.assertEqual((card['sender'], card['to_user'], card['kind']), ('friend', 'owner', 'contact'))
        self.assertEqual(card['payload']['owner'], 'friend')
        self.assertEqual(card['payload']['fields'], {'phone': '555-0200'})
        self.assertEqual(card['payload']['scope'], 'contact')
        self.assertEqual(r.get_json()['card']['sender'], 'friend')
        self.assertTrue(r.get_json()['card']['content'].startswith('[sys:contact]'))
        self.assertEqual(len(self.history('friend', 'owner')), 1)
        self.assertEqual(self.sock.pushes[-1][0], 'owner')
        # The real send_system_card fanned the same row out to both rooms.
        self.assertEqual([(e, room) for e, room, _ in self.sock.emits],
                         [('chat_message', 'user_friend'), ('chat_message', 'user_owner')])
        self.assertEqual(self.sock.emits[0][2]['id'], r.get_json()['card']['id'])

        # owner shares an address: no phone or WeChat rides along.
        r = self.share('owner', 'friend', 'address')
        self.assertEqual(r.status_code, 201)
        self.assertEqual(self.sock.cards[-1]['payload']['fields'],
                         {'address': '123 Test St', 'address2': 'Apt 4', 'postal_code': '00123'})

    def test_share_my_contact_is_one_combined_card(self):
        # The "+" menu's single "Share my contact" sends everything on file in
        # ONE card: phone, WeChat, address lines and postal code. `all` is the
        # default scope, so a body with no scope means the same thing.
        self.assertEqual(db.CONTACT_CARD_SCOPES['all'], ('phone', 'wechat', 'address', 'address2', 'postal_code'))
        for scope in ('all', None):
            r = self.share('owner', 'friend', scope)
            self.assertEqual(r.status_code, 201, scope)
            card = self.sock.cards[-1]
            self.assertEqual((card['sender'], card['to_user'], card['kind']), ('owner', 'friend', 'contact'))
            self.assertEqual(card['payload']['owner'], 'owner')
            self.assertEqual(card['payload']['fields'], self.contact)
            self.assertEqual(card['payload']['scope'], 'all')
            self.assertNotIn('request_id', card['payload'])
        # Two shares, two cards — each one a single message, not one per field.
        self.assertEqual(len(self.history('owner', 'friend')), 2)
        self.assertTrue(all(c.startswith('[sys:contact]') for c in self.history('owner', 'friend')))
        # The card says whatever the owner has, nothing more: a phone-only
        # profile yields a phone-only card.
        self.assertEqual(self.share('friend', 'owner', 'all').status_code, 201)
        self.assertEqual(self.sock.cards[-1]['payload']['fields'], {'phone': '555-0200'})
        # Nothing on file at all: no card, a hint that names every option.
        r = self.share('stranger', 'owner', 'all')
        self.assertEqual(r.status_code, 400)
        self.assertEqual(r.get_json()['code'], 'NO_CONTACT')
        self.assertIn('address', r.get_json()['error'])
        self.assertEqual(len(self.sock.cards), 3)
        # Still a message, never a grant.
        self.assertFalse(db.has_contact_access('friend', 'owner'))
        self.assertEqual(self.contact_status('friend', 'owner'), 403)

    def test_share_never_leaks_someone_else_and_never_grants_access(self):
        # A stranger "sharing" with the owner shares the stranger (who has nothing) — never the owner.
        r = self.share('stranger', 'owner', 'contact')
        self.assertEqual(r.status_code, 400)
        self.assertEqual(r.get_json()['code'], 'NO_CONTACT')
        self.assertEqual(self.sock.cards, [])
        # The owner can share with a non-friend buyer; that is a message, not a grant.
        self.assertEqual(self.share('owner', 'stranger', 'address').status_code, 201)
        self.assertFalse(db.has_contact_access('stranger', 'owner'))
        self.assertEqual(self.contact_status('stranger', 'owner'), 403)
        # Nor does sharing with a friend change what the friend may read.
        self.assertEqual(self.share('owner', 'friend', 'contact').status_code, 201)
        self.assertFalse(db.has_contact_access('friend', 'owner'))
        self.assertEqual(self.contact_status('friend', 'owner'), 403)
        self.assertEqual(db.db_get_user('owner')['contact_visibility'], 'private')

    def test_share_validation(self):
        self.assertEqual(self.share('owner', 'owner', 'contact').status_code, 400)
        self.assertEqual(self.share('owner', 'nobody', 'contact').status_code, 404)
        self.assertEqual(self.share('owner', 'friend', 'everything').status_code, 400)
        self.as_user('owner')
        self.assertEqual(self.client.post('/api/friends/friend/contact/share', json={'scope': ['phone']}).status_code, 400)
        self.assertEqual(self.share('friend', 'owner', 'address').status_code, 400)   # friend has no address
        self.as_user(None)
        self.assertEqual(self.client.post('/api/friends/friend/contact/share', json={}).status_code, 401)
        self.assertEqual(self.sock.cards, [])

    # ── request → accept / deny ──────────────────────────────────────────────
    def request(self):
        self.as_user('friend')
        r = self.client.post('/api/friends/owner/contact/request')
        self.assertEqual(r.status_code, 201)
        return r.get_json()['request']['id']

    def test_request_card_then_accept_sends_full_card_and_grants(self):
        req_id = self.request()
        card = self.sock.cards[-1]
        self.assertEqual(card['kind'], 'contact_request')
        self.assertEqual(card['payload'], {'request_id': req_id, 'from_user': 'friend', 'from_name': 'Friend',
                                           'to_user': 'owner', 'status': 'pending'})
        self.assertEqual(self.contact_status('friend', 'owner'), 403)   # asking grants nothing

        self.as_user('owner')
        r = self.client.put(f'/api/friends/contact/requests/{req_id}', json={'action': 'approve'})
        self.assertEqual(r.status_code, 200)
        card = self.sock.cards[-1]
        self.assertEqual((card['sender'], card['to_user'], card['kind']), ('owner', 'friend', 'contact'))
        self.assertEqual(card['payload']['owner'], 'owner')
        self.assertEqual(card['payload']['fields'], self.contact)
        self.assertEqual(card['payload']['request_id'], req_id)
        self.assertEqual(r.get_json()['card']['id'], db.get_chat_history('owner', 'friend')['messages'][-1]['id'])
        self.assertNotIn('message', r.get_json())
        self.assertTrue(db.has_contact_access('friend', 'owner'))
        self.assertEqual(self.contact_status('friend', 'owner'), 200)
        self.assertEqual(self.sock.resolved, [(req_id, 'owner', 'friend', 'approve')])
        self.assertEqual(self.sock.pushes[-1][0], 'friend')
        # Second answer: the request is no longer pending.
        self.as_user('owner')
        self.assertEqual(self.client.put(f'/api/friends/contact/requests/{req_id}', json={'action': 'approve'}).status_code, 404)

    def test_accept_with_nothing_on_file_still_sends_card_and_warning(self):
        # Both sides blank: the response carries the human warning under
        # `message` and the saved row under `card`; the two never collide.
        db.update_contact_settings('owner', {'phone': '', 'wechat': ''})
        db.update_contact_settings('friend', {'phone': ''})
        req_id = self.request()
        self.as_user('owner')
        r = self.client.put(f'/api/friends/contact/requests/{req_id}', json={'action': 'approve'})
        self.assertEqual(r.status_code, 200)
        body = r.get_json()
        self.assertTrue(body['no_contact'])
        self.assertIsInstance(body['message'], str)
        self.assertIsInstance(body['card'], dict)
        self.assertTrue(body['card']['content'].startswith('[sys:contact]'))
        card = self.sock.cards[-1]['payload']
        self.assertEqual(card['request_id'], req_id)
        self.assertEqual(card['fields'], {'address': '123 Test St', 'address2': 'Apt 4', 'postal_code': '00123'})

    def test_deny_sends_declined_update_and_no_contact(self):
        req_id = self.request()
        self.as_user('owner')
        r = self.client.put(f'/api/friends/contact/requests/{req_id}', json={'action': 'decline'})
        self.assertEqual(r.status_code, 200)
        card = self.sock.cards[-1]
        self.assertEqual(card['kind'], 'contact_request_update')
        self.assertEqual(card['payload'], {'request_id': req_id, 'status': 'declined', 'responder': 'owner',
                                           'responder_name': 'Owner', 'requester': 'friend'})
        self.assertNotIn('fields', card['payload'])
        self.assertEqual(r.get_json()['card']['content'], self.history('owner', 'friend')[-1])
        self.assertEqual([c['kind'] for c in self.sock.cards], ['contact_request', 'contact_request_update'])
        self.assertFalse(db.has_contact_access('friend', 'owner'))
        self.assertEqual(self.contact_status('friend', 'owner'), 403)
        # Declined: the friend may ask again later.
        self.assertEqual(self.request(), req_id + 1)

    def test_ask_again_while_pending_or_approved_sends_no_second_card(self):
        # The client opens the existing card instead of asking twice; should it
        # still call the endpoint, the server refuses and writes nothing.
        req_id = self.request()
        self.as_user('friend')
        r = self.client.post('/api/friends/owner/contact/request')
        self.assertEqual(r.status_code, 400)
        self.assertIn('already', r.get_json()['error'].lower())
        self.assertEqual([c['kind'] for c in self.sock.cards], ['contact_request'])
        self.assertEqual(len(self.history('friend', 'owner')), 1)
        self.assertEqual([x['id'] for x in db.get_contact_requests_sent('friend')], [req_id])
        # Approved: the answer is already in the chat as the contact card;
        # asking again adds nothing.
        self.as_user('owner')
        self.assertEqual(self.client.put(f'/api/friends/contact/requests/{req_id}', json={'action': 'approve'}).status_code, 200)
        self.as_user('friend')
        self.assertEqual(self.client.post('/api/friends/owner/contact/request').status_code, 400)
        self.assertEqual([c['kind'] for c in self.sock.cards], ['contact_request', 'contact'])
        self.assertEqual(len(self.history('friend', 'owner')), 2)
        self.assertEqual(len(db.get_contact_requests_sent('friend')), 1)

    def test_only_the_asked_person_can_answer(self):
        req_id = self.request()
        for who in ('friend', 'stranger'):
            self.as_user(who)
            self.assertEqual(self.client.put(f'/api/friends/contact/requests/{req_id}', json={'action': 'approve'}).status_code, 404)
        self.assertEqual([c['kind'] for c in self.sock.cards], ['contact_request'])
        self.assertFalse(db.has_contact_access('friend', 'owner'))
        # Non-friends cannot ask through this flow at all.
        self.as_user('stranger')
        self.assertEqual(self.client.post('/api/friends/owner/contact/request').status_code, 403)

    # ── clients cannot forge a card ──────────────────────────────────────────
    def test_chat_send_refuses_sys_prefix(self):
        emitted = []
        fake_sio = SimpleNamespace(emit=lambda event, payload: emitted.append((event, payload)))
        scope = dict(__name__='Backend.Controller.contact_cards_test_socket',
                     request=SimpleNamespace(sid='sid-1'), session={'session_token': 'friend'},
                     user_manager=SimpleNamespace(validate_session=lambda token: db.db_get_user(token)),
                     online_registry=SimpleNamespace(username_for_sid=lambda sid: 'friend', is_online=lambda u: True),
                     market_db=db, socketio=SimpleNamespace(emit=lambda *a, **k: emitted.append(('room', a))),
                     _schedule_push=lambda *a: None)
        _lift('friends_socket.py', ['on_chat_send'], scope, strip_decorators=True)
        with patch.dict(sys.modules, {'flask_socketio': fake_sio}):
            scope['on_chat_send']({'to_user': 'owner', 'content': '[sys:contact]{"owner":"owner","fields":{"phone":"1"}}',
                                   'client_id': 'c1'})
            self.assertEqual(emitted[-1][0], 'chat_error')
            self.assertEqual(emitted[-1][1]['client_id'], 'c1')
            self.assertEqual(self.history('friend', 'owner'), [])
            # Ordinary text still goes through.
            emitted.clear()
            scope['on_chat_send']({'to_user': 'owner', 'content': 'hello', 'client_id': 'c2'})
            self.assertEqual(self.history('friend', 'owner'), ['hello'])
            self.assertEqual([e[0] for e in emitted], ['room', 'room'])


if __name__ == '__main__':
    unittest.main()
