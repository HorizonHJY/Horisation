"""Run: python -m unittest discover -s tests -p test_profile_settings.py -v.

Uses only an in-memory DB. Load real route functions without the application
bootstrap, which creates default users in the on-disk database on import.
"""
import ast
from functools import wraps
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from flask import Blueprint, Flask, jsonify, request, session
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from Backend.Controller import market_db as db


class ProfileSettingsTest(unittest.TestCase):
    def setUp(self):
        self.engine = create_engine('sqlite:///:memory:')
        db.Base.metadata.create_all(self.engine)
        self.sessions = sessionmaker(bind=self.engine)
        self.patcher = patch.object(db, 'Session', self.sessions)
        self.patcher.start()
        self.addCleanup(self.patcher.stop)
        self.addCleanup(self.engine.dispose)
        for name in ('owner', 'friend', 'otherfriend', 'stranger'):
            db.db_create_user(name, 'secret-password', 'user', email='secret@example.test', display_name=name.title())
        with self.sessions() as s:
            for name in ('friend', 'otherfriend'):
                a, b = db._friend_pair('owner', name)
                s.add(db.Friendship(user_a=a, user_b=b))
            s.commit()
        self.contact = dict(phone='555-0100', wechat='test-id', address='123 Test St', address2='Apt 4', postal_code='00123')
        db.update_contact_settings('owner', self.contact)
        manager = SimpleNamespace(validate_session=lambda token: db.db_get_user(token))
        scope = dict(__name__='Backend.Controller.settings_test_routes', __package__='Backend.Controller',
                     wraps=wraps, session=session, request=request, jsonify=jsonify,
                     user_manager=manager, market_db=db,
                     auth_bp=Blueprint('test_auth', __name__, url_prefix='/api/auth'),
                     friends_bp=Blueprint('test_friends', __name__, url_prefix='/api/friends'))
        root = Path(__file__).resolve().parents[1] / 'Backend' / 'Controller'
        for filename, names in [
            ('auth_controller.py', ['login_required', 'login_optional', 'contact_settings', 'get_user_public']),
            ('friends_controller.py', ['get_contact']),
        ]:
            tree = ast.parse((root / filename).read_text())
            for name in names:
                node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
                exec(compile(ast.Module(body=[node], type_ignores=[]), filename, 'exec'), scope)
        app = Flask(__name__)
        app.secret_key = 'test-only'
        app.register_blueprint(scope['auth_bp'])
        app.register_blueprint(scope['friends_bp'])
        self.client = app.test_client()
        # Unrelated public XP/pet cards are not under test.
        self.modules = patch.dict(sys.modules, {
            'Backend.Controller.xp_db': SimpleNamespace(public_summary=lambda *args: {}),
            'Backend.Controller.pet_db': SimpleNamespace(public_card=lambda *args: None),
            'Backend.Controller.pet_controller': SimpleNamespace(PET_CLOSED_BETA=True),
        })
        self.modules.start()
        self.addCleanup(self.modules.stop)

    def as_user(self, username):
        with self.client.session_transaction() as s:
            s.clear()
            if username:
                s['session_token'] = username

    def public(self, viewer):
        self.as_user(viewer)
        response = self.client.get('/api/auth/users/owner/public')
        self.assertEqual(response.status_code, 200)
        user = response.get_json()['user']
        self.assertNotIn('email', user)
        self.assertNotIn('password', user)
        return user

    def save(self, data):
        self.as_user('owner')
        return self.client.patch('/api/auth/me/settings', json=data)

    def test_owner_private_guest_and_stranger(self):
        self.assertEqual(self.public('owner')['contact'], self.contact)
        for viewer in (None, 'stranger', 'friend'):
            self.assertNotIn('contact', self.public(viewer))

    def test_public_and_clear_allowlist(self):
        self.save({'contact_visibility': 'selected', 'allowed': ['friend']})
        self.assertEqual(self.save({'contact_visibility': 'public'}).get_json()['allowed'], [])
        for viewer in (None, 'stranger', 'friend', 'owner'):
            self.assertEqual(self.public(viewer)['contact'], self.contact)

    def test_selected_dedupe_self_and_revocation(self):
        response = self.save({'contact_visibility': 'selected', 'allowed': ['friend', 'friend', 'owner']})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()['allowed'], ['friend'])
        self.assertEqual(response.get_json()['audience_summary'], 'Friend')
        self.assertEqual(self.public('friend')['contact'], self.contact)
        for viewer in (None, 'stranger', 'otherfriend'):
            self.assertNotIn('contact', self.public(viewer))
        self.save({'contact_visibility': 'private'})
        self.assertNotIn('contact', self.public('friend'))
        self.assertEqual(self.public('owner')['contact'], self.contact)
        self.as_user('owner')
        self.assertEqual(self.client.get('/api/auth/me/settings').get_json()['allowed'], [])

    def test_validation_is_atomic(self):
        for payload in ({'contact_visibility': 'friends'}, {'contact_visibility': None},
                        {'allowed': ['stranger']}, {'allowed': ['missing']},
                        {'allowed': 'friend'}, {'allowed': [1]}, {'phone': None},
                        {'address2': 'x' * 201}, [], None):
            with self.subTest(payload=payload):
                self.assertEqual(self.save(payload).status_code, 400)
        self.assertEqual(self.save({'phone': 'changed', 'allowed': ['stranger']}).status_code, 400)
        self.assertEqual(db.db_get_user('owner')['phone'], self.contact['phone'])

    def test_settings_login_and_roundtrip(self):
        for method in (self.client.get, self.client.patch):
            self.as_user(None)
            self.assertEqual(method('/api/auth/me/settings').status_code, 401)
        self.assertEqual(self.save({'address2': ' Apt 10 '}).get_json()['address2'], 'Apt 10')
        self.assertEqual(self.client.get('/api/auth/me/settings').get_json()['address2'], 'Apt 10')
        self.assertEqual(db.db_get_user('owner')['contact_visibility'], 'private')

    def test_approval_and_friends_endpoint_use_same_gate(self):
        req = db.send_contact_request('friend', 'owner')
        self.assertEqual(db.respond_contact_request(req['id'], 'owner', True), 'friend')
        self.assertEqual(db.get_contact_settings('owner')['contact_visibility'], 'selected')
        self.assertEqual(self.public('friend')['contact'], self.contact)
        self.assertEqual(self.client.get('/api/friends/owner/contact').get_json()['address2'], 'Apt 4')
        db.db_update_user('owner', contact_hidden=True)  # Legacy bit is not authoritative.
        self.assertEqual(self.client.get('/api/friends/owner/contact').status_code, 200)
        self.assertTrue(db.revoke_contact_access(req['id'], 'owner'))
        self.assertNotIn('contact', self.public('friend'))
        self.assertEqual(self.client.get('/api/friends/owner/contact').status_code, 403)
        self.assertIsNotNone(db.send_contact_request('friend', 'owner'))

    def test_privacy_save_invalidates_old_approval(self):
        req = db.send_contact_request('friend', 'owner')
        db.respond_contact_request(req['id'], 'owner', True)
        self.save({'contact_visibility': 'private'})
        self.assertNotIn('contact', self.public('friend'))
        self.assertEqual(self.client.get('/api/friends/owner/contact').status_code, 403)
        self.assertIsNotNone(db.send_contact_request('friend', 'owner'))

    def test_nonfriend_approval_and_unfriend(self):
        req = db.send_contact_request('stranger', 'owner')
        self.assertIsNone(db.respond_contact_request(req['id'], 'owner', True))
        self.save({'contact_visibility': 'selected', 'allowed': ['friend']})
        self.assertTrue(db.remove_friend('owner', 'friend'))
        self.assertNotIn('contact', self.public('friend'))
        self.assertEqual(self.save({'allowed': ['friend']}).status_code, 400)

    def test_legacy_approval_can_request_again_and_public_revoke_is_explicit(self):
        with self.sessions() as s:
            s.add(db.ContactRequest(from_user='friend', to_user='owner', status='approved'))
            s.commit()
        self.assertEqual(db.get_contact_requests_approved('owner'), [])
        req = db.send_contact_request('friend', 'owner')
        self.assertIsNotNone(req)
        db.respond_contact_request(req['id'], 'owner', True)
        self.save({'contact_visibility': 'public'})
        with self.assertRaisesRegex(ValueError, 'Contact is public'):
            db.revoke_contact_access(req['id'], 'owner')
        self.assertEqual(self.public('friend')['contact'], self.contact)

    def test_migration_twice_defaults_existing_users_private(self):
        with self.engine.begin() as connection:
            connection.execute(text('ALTER TABLE user DROP COLUMN contact_visibility'))
            connection.execute(text('ALTER TABLE user DROP COLUMN address2'))
        db._migrate_columns()
        db._migrate_columns()
        db.Base.metadata.create_all(self.engine)
        db.Base.metadata.create_all(self.engine)
        user = db.db_get_user('owner')
        self.assertEqual(user['contact_visibility'], 'private')
        self.assertEqual(user['address2'], '')
        self.assertEqual(user['phone'], self.contact['phone'])


if __name__ == '__main__':
    unittest.main()
