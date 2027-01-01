"""Run: python -m unittest discover -s tests -p test_profile_settings.py -v.

Uses only an in-memory DB. Load real route functions without the application
bootstrap, which creates default users in the on-disk database on import.
"""
import ast
from functools import wraps
from pathlib import Path
import sys
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from flask import Blueprint, Flask, current_app, jsonify, request, session
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from Backend.Controller import moderation_db
from Backend.Service.visibility import exclude_for
from Backend.Service.content_filter import check as content_blocked
from Backend.Controller import market_db as db


class ProfileSettingsTest(unittest.TestCase):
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
                     exclude_for=exclude_for, content_blocked=content_blocked, current_app=current_app,
                     user_manager=manager, market_db=db,
                     auth_bp=Blueprint('test_auth', __name__, url_prefix='/api/auth'),
                     friends_bp=Blueprint('test_friends', __name__, url_prefix='/api/friends'))
        root = Path(__file__).resolve().parents[1] / 'Backend' / 'Controller'
        for filename, names in [
            ('auth_controller.py', ['login_required', 'login_optional', 'contact_settings', 'get_user_public', 'login', 'check_session']),
            ('friends_controller.py', ['get_contact']),
        ]:
            tree = ast.parse((root / filename).read_text())
            for name in names:
                node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
                exec(compile(ast.Module(body=[node], type_ignores=[]), filename, 'exec'), scope)
        self.route_scope = scope
        app = Flask(__name__)
        app.secret_key = 'test-only'
        app.register_blueprint(scope['auth_bp'])
        app.register_blueprint(scope['friends_bp'])
        self.client = app.test_client()
        # Unrelated public XP cards are not under test.
        stubs = {
            'xp_db': SimpleNamespace(public_summary=lambda *args: {}),
            'pet_db': SimpleNamespace(public_card=lambda owner, viewer: {'name': 'Mochi'}),
        }
        self.modules = patch.dict(sys.modules, {f'Backend.Controller.{k}': v for k, v in stubs.items()})
        self.modules.start()
        self.addCleanup(self.modules.stop)
        # `from Backend.Controller import xp_db` reads the package attribute
        # first and only falls back to sys.modules when it is missing. When an
        # earlier test file (test_pet, test_xp) already imported the real
        # module, the attribute exists and the sys.modules stub is bypassed,
        # so patch the attribute as well. create=True handles the fresh case.
        import Backend.Controller as controller_pkg
        for name, stub in stubs.items():
            attr = patch.object(controller_pkg, name, stub, create=True)
            attr.start()
            self.addCleanup(attr.stop)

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

    def test_only_members_who_are_not_blocked_see_the_cat(self):
        self.assertNotIn('pet', self.public(None))
        self.assertEqual(self.public('friend')['pet'], {'name': 'Mochi'})
        moderation_db.block('owner', 'friend')
        self.assertNotIn('pet', self.public('friend'))

    def test_language_defaults_for_orm_and_raw_inserts(self):
        self.assertEqual(db.db_get_user('owner')['lang'], '')
        self.as_user('owner')
        self.assertEqual(self.client.get('/api/auth/me/settings').get_json()['lang'], '')
        with self.engine.begin() as connection:
            connection.execute(text(
                "INSERT INTO user (username, password, role, fx_qualified, bio) "
                "VALUES ('raw-user', 'secret-password', 'user', 0, '')"
            ))
        self.assertEqual(db.db_get_user('raw-user')['lang'], '')

    def test_language_roundtrip_preserves_contacts_and_approvals(self):
        for visibility in ('private', 'selected', 'public'):
            with self.subTest(visibility=visibility):
                self.save({'contact_visibility': visibility, 'allowed': ['friend']})
                # Include a legacy approval under private visibility: changing
                # language must not silently revoke it or rewrite the audience.
                with self.sessions() as s:
                    s.query(db.ContactRequest).delete()
                    s.add(db.ContactRequest(from_user='friend', to_user='owner', status='approved'))
                    s.commit()
                before = db.get_contact_settings('owner')
                for lang in ('zh', 'en'):
                    response = self.save({'lang': lang})
                    self.assertEqual(response.status_code, 200)
                    expected = {**before, 'lang': lang}
                    self.assertEqual(response.get_json(), {'ok': True, **expected})
                    self.assertEqual(self.client.get('/api/auth/me/settings').get_json(),
                                     {'ok': True, **expected})
                    self.assertEqual(db.db_get_user('owner')['lang'], lang)
                    with self.sessions() as s:
                        self.assertEqual(s.query(db.ContactRequest).one().status, 'approved')

    def test_language_validation_is_atomic(self):
        self.save({'lang': 'zh', 'contact_visibility': 'selected', 'allowed': ['friend']})
        before = db.get_contact_settings('owner')
        # '' is now valid (means 'unset'); other invalid values must still be rejected
        for lang in ('fr', 'EN', 'zh-CN', ' en ', None, 1, True, [], {}):
            with self.subTest(lang=lang):
                response = self.save({'lang': lang, 'phone': 'changed', 'contact_visibility': 'private'})
                self.assertEqual(response.status_code, 400)
                self.assertEqual(db.get_contact_settings('owner'), before)
        for payload in ({'lang': 'en', 'phone': None},
                        {'lang': 'en', 'contact_visibility': 'invalid'},
                        {'lang': 'en', 'allowed': ['stranger']}):
            with self.subTest(payload=payload):
                self.assertEqual(self.save(payload).status_code, 400)
                self.assertEqual(db.get_contact_settings('owner'), before)
        # '' is now valid (unset/no-preference)
        self.assertEqual(self.save({'lang': ''}).status_code, 200)
        self.assertEqual(db.db_get_user('owner')['lang'], '')
        self.assertEqual(self.save({'phone': 'changed'}).status_code, 200)
        self.assertEqual(db.db_get_user('owner')['lang'], '')

    def test_language_settings_deny_anonymous_access(self):
        self.as_user(None)
        self.assertEqual(self.client.get('/api/auth/me/settings').status_code, 401)
        self.assertEqual(self.client.patch('/api/auth/me/settings', json={'lang': 'zh'}).status_code, 401)
        self.assertEqual(db.db_get_user('owner')['lang'], '')

    def test_language_login_and_self_serialization(self):
        # Load the real manager without running its module-level default-user
        # bootstrap; all auth and serialization methods still use the test DB.
        root = Path(__file__).resolve().parents[1] / 'Backend' / 'Controller'
        tree = ast.parse((root / 'user_manager.py').read_text())
        tree.body = [node for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom, ast.ClassDef))]
        scope = {'__name__': 'Backend.Controller.language_test_manager', '__package__': 'Backend.Controller'}
        exec(compile(tree, 'user_manager.py', 'exec'), scope)
        with TemporaryDirectory() as data_dir, patch.object(scope['UserManager'], '_ensure_default_users'):
            manager = scope['UserManager'](data_dir=data_dir)
        self.route_scope['user_manager'] = manager
        for lang in ('en', 'zh'):
            db.update_contact_settings('owner', {'lang': lang})
            response = self.client.post('/api/auth/login', json={
                'username': 'owner', 'password': 'secret-password',
            })
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.get_json()['user']['lang'], lang)
            response = self.client.get('/api/auth/check-session')
            self.assertEqual(response.status_code, 200)
            self.assertTrue(response.get_json()['logged_in'])
            self.assertEqual(response.get_json()['user']['lang'], lang)
            self.assertNotIn('password', response.get_json()['user'])
        db.update_contact_settings('owner', {'theme': 'system', 'temp_unit': 'f', 'pet_roam': 'off'})
        for response in (self.client.post('/api/auth/login', json={'username': 'owner', 'password': 'secret-password'}),
                         self.client.get('/api/auth/check-session')):
            self.assertEqual(response.get_json()['user']['theme'], 'system')
            self.assertEqual(response.get_json()['user']['temp_unit'], 'f')
            self.assertEqual(response.get_json()['user']['pet_roam'], 'off')

    def test_language_migration_existing_row_twice(self):
        with self.engine.begin() as connection:
            connection.execute(text('ALTER TABLE user DROP COLUMN lang'))
        db._migrate_columns()
        self.assertEqual(db.db_get_user('owner')['lang'], '')
        self.assertEqual(db.db_get_user('owner')['phone'], self.contact['phone'])
        db.update_contact_settings('owner', {'lang': 'zh'})
        db._migrate_columns()
        self.assertEqual(db.db_get_user('owner')['lang'], 'zh')
        self.assertEqual(db.db_get_user('friend')['lang'], '')
        self.assertEqual(db.db_create_user('new-after-migration', 'secret-password', 'user')['lang'], '')
        with self.engine.connect() as connection:
            columns = connection.execute(text('PRAGMA table_info(user)')).mappings().all()
        lang = next(column for column in columns if column['name'] == 'lang')
        self.assertEqual(lang['notnull'], 1)
        self.assertEqual(lang['dflt_value'], "''")

    def test_display_settings_roundtrip_validation_and_privacy(self):
        self.assertEqual((db.db_get_user('owner')['theme'], db.db_get_user('owner')['temp_unit']), ('', ''))
        with self.engine.begin() as connection:
            connection.execute(text(
                "INSERT INTO user (username, password, role, fx_qualified, bio) "
                "VALUES ('raw-user', 'secret-password', 'user', 0, '')"
            ))
        self.assertEqual((db.db_get_user('raw-user')['theme'], db.db_get_user('raw-user')['temp_unit']), ('', ''))
        before = db.get_contact_settings('owner')
        for key, values in (('theme', ('light', 'dark', 'system', '')), ('temp_unit', ('c', 'f', '')),
                            ('pet_roam', ('on', 'off', ''))):
            for value in values:
                with self.subTest(key=key, value=value):
                    response = self.save({key: value})
                    self.assertEqual(response.status_code, 200)
                    self.assertEqual(response.get_json(), {'ok': True, **before, key: value})
                    self.assertEqual(self.client.get('/api/auth/me/settings').get_json()[key], value)
        self.save({'theme': 'dark', 'temp_unit': 'f'})
        before = db.get_contact_settings('owner')
        for key, value in [('theme', v) for v in ('Dark', 'auto', ' dark', None, 1, True, [], {})] + \
                          [('temp_unit', v) for v in ('k', 'C', 'cf', None, 0, [], {})] + \
                          [('pet_roam', v) for v in ('On', 'yes', None, True, 0)]:
            with self.subTest(key=key, value=value):
                other = 'temp_unit' if key == 'theme' else 'theme'
                response = self.save({key: value, other: '', 'lang': 'zh', 'phone': 'changed'})
                self.assertEqual(response.status_code, 400)
                self.assertEqual(db.get_contact_settings('owner'), before)
        for viewer in (None, 'stranger', 'friend', 'owner'):
            self.assertFalse({'theme', 'temp_unit', 'pet_roam', 'lang'} & set(self.public(viewer)))

    def test_display_settings_migration_keeps_existing_rows(self):
        # The user table as it is on the server today: none of the three.
        with self.engine.begin() as connection:
            connection.execute(text('ALTER TABLE user DROP COLUMN theme'))
            connection.execute(text('ALTER TABLE user DROP COLUMN temp_unit'))
            connection.execute(text('ALTER TABLE user DROP COLUMN pet_roam'))
            before = connection.execute(text('SELECT * FROM user ORDER BY id')).mappings().all()
        for _ in range(2):
            db._migrate_columns()
            with self.engine.connect() as connection:
                after = connection.execute(text('SELECT * FROM user ORDER BY id')).mappings().all()
                columns = {c['name']: c for c in connection.execute(text('PRAGMA table_info(user)')).mappings()}
            self.assertEqual(after, [{**row, 'theme': '', 'temp_unit': '', 'pet_roam': ''} for row in before])
            for name in ('theme', 'temp_unit', 'pet_roam'):
                self.assertEqual((columns[name]['notnull'], columns[name]['dflt_value']), (1, "''"))
        db.update_contact_settings('owner', {'theme': 'dark', 'temp_unit': 'f'})
        db._migrate_columns()
        self.assertEqual(db.db_get_user('owner')['theme'], 'dark')
        self.assertEqual(db.db_get_user('owner')['temp_unit'], 'f')
        self.assertEqual(db.db_get_user('owner')['phone'], self.contact['phone'])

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
